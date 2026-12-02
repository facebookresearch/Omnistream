#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train one cross-tokenizer OPD cycle for a Nemotron-3-Nano-Omni student (update stage).

Inputs: vLLM rollouts (`rl/nemotron/rollouts.py`) and cross-tokenizer teacher
scores (`rl/teacher/score_xtok.py`, per-student-token teacher log-probs). Examples are joined and
validated by the unchanged `examples.load_opd_examples` (fingerprints, per-token advantage
`clamp(teacher - sampler_old, +-advantage_clip)`), and the loss is the unchanged
`losses.opd_objective`: token-level clipped PPO surrogate + `kl_coefficient` x k3 KL to the frozen
SFT reference adapter.

Parallelism: the 31B-total (3B-active) model does not fit one A100 with room for activations, so
each data-parallel rank holds one full bf16 copy split over TWO GPUs (`device_map="auto"`, whole
`NemotronHBlock`s per GPU); torchrun runs 4 ranks per 8-GPU node and the LoRA gradients are
all-reduced manually at each optimizer step (no DDP / ZeRO hooks, so ranks may take different
multimodal paths, skip an OOM example, or hold video vs. audio-only rows without deadlocking).
Each process restricts `CUDA_VISIBLE_DEVICES` to its GPU pair before CUDA initialises
(`OPD_GPUS_PER_RANK`, set by the worker with `OPD_PIN_GPU_PAIRS=1`).

PPO ratio (`opd.ratio_old`): rollouts come from vLLM serving a MERGED bf16 copy of the policy, while
the update teacher-forces with HF on base + unmerged LoRA (different MoE / Mamba kernels). With
`hf_initial` (default) the ratio's old log-probs are HF teacher-forced log-probs of the frozen
cycle-start policy, so the clip only measures this update's policy movement, not kernel mismatch.
In cycle 1 the cycle-start policy IS the SFT reference adapter, so the reference pass provides them
for free; later cycles load the start policy as a third frozen adapter (`initial`). `sampler` uses
the rollout log-probs directly (Gemma behaviour). The advantages always use the sampler log-probs
(teacher minus the log-prob the student actually sampled with). Logged per step:
`hf_sampler_absdiff` (|HF cycle-start - vLLM| per answer token: the sampling/teacher-forcing
mismatch), `ref_old_absdiff`, `new_old_absdiff`, `kl_ref`, `clip_fraction`.

Output: OUTPUT_DIR/adapter: `adapter_model.safetensors` (fp32; same keys as the SFT adapter;
bf16 would round away most of a ~1% update) + the SFT `adapter_config.json`, i.e. the layout
`sft/backbones/nemotron/train_lora.py` writes and `sft/backbones/nemotron/merge_lora.py` / the Nemotron evaluation consume.
Plus training_metrics.jsonl and training_manifest.json.

Usage:
    OPD_PIN_GPU_PAIRS=1 torchrun --nproc-per-node 4 rl/nemotron/train.py --config cfg.yaml \
        --rollout-dir CYCLE/rollouts --teacher-dir CYCLE/teacher --output-dir CYCLE/update --policy-checkpoint __INITIAL__
"""

from __future__ import annotations

import os

if os.environ.get("OPD_PIN_GPU_PAIRS") == "1":
    # Must run before torch initialises CUDA: this rank keeps only its GPU pair.
    _per = int(os.environ.get("OPD_GPUS_PER_RANK", "2"))
    _local = int(os.environ.get("LOCAL_RANK", "0"))
    _visible = os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(str(i) for i in range(8))
    _devices = [d for d in _visible.split(",") if d]
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(_devices[_local * _per : (_local + 1) * _per])

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from rl.examples import load_opd_examples
from rl.losses import opd_objective
from rl.nemotron.student import (
    INITIAL_ADAPTER,
    POLICY_ADAPTER,
    REFERENCE_ADAPTER,
    PromptEncoder,
    completion_log_probs,
    input_device,
    load_student,
    prompt_ids_sha256,
    resolve_student_policy,
    set_active_adapter,
    student_policy_identity,
)
from rl.runtime import InvalidPromptError, atomic_write_json, fingerprint_checkpoint, load_yaml, sha256_file
from rl.teacher.score_xtok import xtok_teacher_identity

logger = logging.getLogger(__name__)
METRIC_KEYS = (
    "loss", "policy_loss", "kl_ref", "clip_fraction", "advantage_mean", "ref_old_absdiff", "new_old_absdiff",
    "hf_sampler_absdiff", "hf_sampler_signed", "answer_tokens",
)
SKIP_KEYS = ("skipped_oom", "skipped_invalid", "skipped_parity")


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from transformers import get_cosine_schedule_with_warmup

    """
    Step 1: distributed setup, data join and per-rank split
    """
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(0)
    os.environ["NEMOTRON_WAV_CACHE"] = os.environ.get("NEMOTRON_WAV_CACHE", "/tmp/nemotron_opd_wav") + f"_rank{rank}"
    config = load_yaml(args.config)
    train_cfg = config["train"]
    opd_cfg = config["opd"]
    ratio_old = str(opd_cfg.get("ratio_old", "hf_initial"))
    if ratio_old not in {"hf_initial", "sampler"}:
        raise ValueError(f"opd.ratio_old must be hf_initial|sampler, got {ratio_old!r}")
    expected_identity = student_policy_identity(config, args.policy_checkpoint)
    expected_teacher = xtok_teacher_identity(config)
    rollout_paths = sorted(p for p in args.rollout_dir.glob("shard-*.jsonl") if not p.name.endswith(".errors.jsonl"))
    teacher_paths = sorted(args.teacher_dir.glob("teacher-*.jsonl"))
    examples, data_stats = load_opd_examples(
        rollout_paths,
        teacher_paths,
        expected_policy_fingerprint=str(expected_identity["fingerprint"]),
        expected_teacher_fingerprint=str(expected_teacher["fingerprint"]),
        advantage_clip=float(opd_cfg.get("advantage_clip", 5.0)),
    )
    if len(examples) < world:
        raise ValueError(f"only {len(examples)} OPD examples for {world} ranks: {data_stats}")
    examples.sort(key=lambda e: (str(e["rollout"]["prompt_id"]), int(e["rollout"]["candidate_id"])))
    random.Random(int(config.get("seed", 1337))).shuffle(examples)
    per_rank = len(examples) // world
    mine = examples[rank::world][:per_rank]
    effective_batch = int(args.effective_batch_size or train_cfg["effective_batch_size"])
    if effective_batch % world:
        raise ValueError("effective_batch_size must be divisible by WORLD_SIZE")
    grad_accum = effective_batch // world
    epochs = int(train_cfg.get("epochs", 1))
    steps_per_epoch = math.ceil(per_rank / grad_accum)
    total_steps = steps_per_epoch * epochs
    max_steps = args.max_steps or train_cfg.get("max_steps")
    if max_steps:
        total_steps = min(total_steps, int(max_steps))
    kl_coefficient = float(train_cfg.get("kl_coefficient", 0.0))
    learning_rate = float(args.learning_rate or train_cfg["learning_rate"])
    policy_dir = resolve_student_policy(config, args.policy_checkpoint)
    sft_dir = Path(config["model"]["sft_checkpoint"])
    policy_is_reference = policy_dir.resolve() == sft_dir.resolve()

    """
    Step 2: model (policy + frozen reference [+ initial] adapters), optimizer, schedule
    """
    torch.manual_seed(int(config.get("seed", 1337)))
    with_reference = kl_coefficient > 0 or (ratio_old == "hf_initial" and policy_is_reference)
    with_initial = ratio_old == "hf_initial" and not policy_is_reference
    model, processor, tnl = load_student(
        config, args.policy_checkpoint, device_map=args.device_map, trainable=True,
        with_reference=with_reference, with_initial=with_initial,
    )
    # Process group only AFTER the model load: with torch.distributed initialised, transformers' loader reads
    # `model.tp_plan` (None for the remote Nemotron classes) and fails in caching_allocator_warmup.
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    language_model = model.get_base_model().language_model
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not params or any(f".{POLICY_ADAPTER}." not in n for n in names):
        raise AssertionError("trainable set must be exactly the policy adapter")
    primary = input_device(model)
    initial = {n: p.detach().float().cpu().clone() for n, p in zip(names, params)}
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    warmup = math.ceil(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Nemotron OPD data %s per_rank=%d world=%d grad_accum=%d steps=%d warmup=%d lr=%g kl=%g ratio_old=%s "
            "trainable=%d devices=%s",
            json.dumps(data_stats), per_rank, world, grad_accum, total_steps, warmup, learning_rate, kl_coefficient,
            ratio_old, sum(p.numel() for p in params), sorted({str(p.device) for p in params}),
        )
    metrics_path = args.output_dir / "training_metrics.jsonl"
    if rank == 0:
        metrics_path.write_text("", encoding="utf-8")
    student = config.get("student", {})
    encoder = PromptEncoder(tnl, processor, int(student.get("max_sequence_length", 16384)))

    def encode(example: dict[str, Any]) -> dict[str, Any]:
        """CPU prompt encoding (prefetched in a worker thread); returns enc or an error string."""

        rollout = example["rollout"]
        try:
            enc = encoder.encode(rollout["prompt"])
        except InvalidPromptError as error:
            return {"error": "invalid", "detail": str(error)}
        ids = enc["input_ids"][0].tolist()
        media = rollout["student_media"]
        if len(ids) != int(media["prompt_tokens"]) or prompt_ids_sha256(ids) != media["prompt_ids_sha256"]:
            return {"error": "parity", "detail": f"HF prompt {len(ids)} tokens vs vLLM {media['prompt_tokens']}"}
        return {"enc": enc}

    def sync_gradients() -> float:
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:
            flat = torch.cat([p.grad.reshape(-1).to(device=primary, dtype=torch.float32) for p in params])
            dist.all_reduce(flat)
            flat /= world
            offset = 0
            for p in params:
                count = p.numel()
                p.grad.copy_(flat[offset : offset + count].view_as(p.grad))
                offset += count
            del flat
        return float(torch.nn.utils.clip_grad_norm_(params, float(train_cfg["max_grad_norm"])))

    def forward_frozen(adapter: str, enc: dict[str, Any], completion: Any) -> Any:
        set_active_adapter(model, adapter)
        language_model.eval()
        try:
            with torch.no_grad():
                return completion_log_probs(model, tnl, enc, completion)
        finally:
            set_active_adapter(model, POLICY_ADAPTER)

    """
    Step 3: training loop (frozen passes under no_grad, policy pass with grad)
    """
    sums = {key: 0.0 for key in METRIC_KEYS}
    skips = {key: 0 for key in SKIP_KEYS}
    seen = 0
    optimizer_step = 0
    micro = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    stop = False
    # One encoder thread: `PromptEncoder` reuses one data object (not thread-safe); lookahead 2 examples.
    prefetch = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    for epoch in range(epochs):
        if stop:
            break
        pending = [prefetch.submit(encode, mine[i]) for i in range(min(2, len(mine)))]
        for index, example in enumerate(mine):
            prepared = pending.pop(0).result()
            if index + 2 < len(mine):
                pending.append(prefetch.submit(encode, mine[index + 2]))
            rollout = example["rollout"]
            if "error" in prepared:
                skips["skipped_" + prepared["error"]] += 1
                logger.warning("rank %d skips %s/%s: %s", rank, rollout["prompt_id"], rollout["candidate_id"], prepared["detail"])
            else:
                enc = prepared["enc"]
                try:
                    completion = torch.tensor([rollout["completion_token_ids"]], device=primary)
                    sampler_old = torch.tensor([rollout["old_token_logprobs"]], dtype=torch.float32)
                    advantages = torch.tensor([example["token_advantages"]], dtype=torch.float32)
                    mask = torch.tensor([example["answer_mask"]], dtype=torch.bool)
                    reference = forward_frozen(REFERENCE_ADAPTER, enc, completion) if with_reference else None
                    out_device = reference.device if reference is not None else None
                    if ratio_old == "hf_initial":
                        start = reference if policy_is_reference else forward_frozen(INITIAL_ADAPTER, enc, completion)
                        out_device = start.device
                    language_model.train()
                    new = completion_log_probs(model, tnl, enc, completion)
                    out_device = new.device
                    sampler_old, advantages, mask = (t.to(out_device) for t in (sampler_old, advantages, mask))
                    old = start if ratio_old == "hf_initial" else sampler_old
                    loss, metrics = opd_objective(
                        new, old, advantages, mask, clip_epsilon=float(train_cfg["clip_epsilon"]),
                        reference_log_probs=reference if kl_coefficient > 0 else None, kl_coefficient=kl_coefficient,
                    )
                    (loss / grad_accum).backward()
                    seen += 1
                    sums["loss"] += float(loss.detach())
                    for key in ("policy_loss", "kl_ref", "clip_fraction", "advantage_mean"):
                        sums[key] += float(metrics[key])
                    if reference is not None:
                        sums["ref_old_absdiff"] += float((reference - old).abs().masked_select(mask).mean())
                    sums["new_old_absdiff"] += float((new.detach() - old).abs().masked_select(mask).mean())
                    if ratio_old == "hf_initial":
                        diff = (start - sampler_old).masked_select(mask)
                        sums["hf_sampler_absdiff"] += float(diff.abs().mean())
                        sums["hf_sampler_signed"] += float(diff.mean())
                    sums["answer_tokens"] += float(mask.sum())
                except torch.OutOfMemoryError:
                    skips["skipped_oom"] += 1
                    logger.warning("rank %d OOM on %s/%s; skipped", rank, rollout["prompt_id"], rollout["candidate_id"])
                    torch.cuda.empty_cache()
            micro += 1
            if micro % grad_accum == 0 or index == len(mine) - 1:
                grad_norm = sync_gradients()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                snapshot = torch.tensor(
                    [*sums.values(), float(seen), *[float(skips[k]) for k in SKIP_KEYS]], dtype=torch.float64, device=primary
                )
                if world > 1:
                    dist.all_reduce(snapshot)
                if rank == 0:
                    denom = max(1.0, float(snapshot[len(METRIC_KEYS)]))
                    record: dict[str, Any] = {"epoch": epoch + 1, "step": optimizer_step, "completions": int(snapshot[len(METRIC_KEYS)])}
                    record.update({k: int(snapshot[len(METRIC_KEYS) + 1 + i]) for i, k in enumerate(SKIP_KEYS)})
                    record.update({key: float(snapshot[i]) / denom for i, key in enumerate(METRIC_KEYS)})
                    record.update(grad_norm=grad_norm, learning_rate=float(scheduler.get_last_lr()[0]), seconds=time.time() - started)
                    logger.info("OPD %s", json.dumps(record))
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                if optimizer_step >= total_steps:
                    stop = True
                    break
    prefetch.shutdown(wait=False, cancel_futures=True)

    """
    Step 4: save the policy adapter (layout of sft/backbones/nemotron/train_lora.py, fp32 tensors) and verify it
    """
    if world > 1:
        dist.barrier()
    manifest: dict[str, Any] = {}
    if rank == 0:
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file, save_file

        adapter_dir = args.output_dir / "adapter"
        partial = args.output_dir / "adapter.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        state = {
            k: v.detach().to("cpu", torch.float32).contiguous()
            for k, v in get_peft_model_state_dict(model, adapter_name=POLICY_ADAPTER).items()
        }
        save_file(state, str(partial / "adapter_model.safetensors"), metadata={"format": "pt"})
        shutil.copy2(sft_dir / "adapter_config.json", partial / "adapter_config.json")
        json.dump(
            {"opd_config": str(args.config.resolve()), "policy_checkpoint": str(policy_dir), "learning_rate": learning_rate,
             "kl_coefficient": kl_coefficient, "ratio_old": ratio_old, "optimizer_steps": optimizer_step,
             "dtype": "float32"},
            open(partial / "train_args.json", "w"), indent=2,
        )
        saved = load_file(str(partial / "adapter_model.safetensors"))
        sft = load_file(str(sft_dir / "adapter_model.safetensors"))
        if set(saved) != set(sft):
            raise AssertionError(f"saved adapter keys differ from the SFT adapter: {sorted(set(saved) ^ set(sft))[:6]}")
        start_weights = load_file(str(policy_dir / "adapter_model.safetensors"))
        max_change = max(float((saved[k] - start_weights[k].float()).abs().max()) for k in saved)
        rel_change = math.sqrt(sum(float((saved[k] - start_weights[k].float()).pow(2).sum()) for k in saved)) / max(
            1e-12, math.sqrt(sum(float(start_weights[k].float().pow(2).sum()) for k in saved))
        )
        live = {n: p.detach().float().cpu() for n, p in zip(names, params)}
        moved = sum(1 for n in names if not torch.equal(live[n], initial[n]))
        shutil.rmtree(adapter_dir, ignore_errors=True)
        os.replace(partial, adapter_dir)
        manifest = {
            "schema": "opd_nemotron_training_manifest_v1",
            "config": str(args.config.resolve()),
            "config_sha256": sha256_file(args.config),
            "learning_rate": learning_rate,
            "kl_coefficient": kl_coefficient,
            "ratio_old": ratio_old,
            "advantage_clip": float(opd_cfg.get("advantage_clip", 5.0)),
            "epochs": epochs,
            "source_policy_identity": expected_identity,
            "teacher_identity": expected_teacher,
            "data": data_stats,
            "optimizer_steps": optimizer_step,
            "examples_per_rank": per_rank,
            "skips_rank0": skips,
            "world_size": world,
            "effective_batch_size": effective_batch,
            "adapter": fingerprint_checkpoint(adapter_dir),
            "adapter_tensor_count": len(saved),
            "adapter_dtype": "float32",
            "adapter_max_abs_change_vs_init": max_change,
            "adapter_relative_l2_change_vs_init": rel_change,
            "trainable_tensors_changed": moved,
            "seconds": time.time() - started,
        }
        atomic_write_json(args.output_dir / "training_manifest.json", manifest)
        logger.info("saved %s: %d tensors, max|change| %.3g, rel L2 %.3g", adapter_dir, len(saved), max_change, rel_change)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy-checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--effective-batch-size", type=int, help="override train.effective_batch_size (smoke)")
    parser.add_argument("--learning-rate", type=float, help="override train.learning_rate (smoke)")
    parser.add_argument("--device-map", default="auto", help="HF device_map over this rank's visible GPUs")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run(build_arg_parser().parse_args())
    if result:
        logger.info("Nemotron OPD result: %s", json.dumps({k: v for k, v in result.items() if "identity" not in k}, default=str))


if __name__ == "__main__":
    main()
