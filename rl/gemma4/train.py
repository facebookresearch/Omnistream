#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train one cross-tokenizer OPD cycle for a Gemma-4 student (update stage).

Inputs: Gemma rollouts (`rl/gemma4/rollouts.py`) and cross-tokenizer teacher
scores (`rl/teacher/score_xtok.py`, per-student-token teacher log-probs). Examples are joined and
validated by the unchanged `examples.load_opd_examples` (fingerprints, per-token advantage
`clamp(teacher - old, +-advantage_clip)`), and the loss is the unchanged
`losses.opd_objective`: token-level clipped PPO surrogate + `kl_coefficient` x k3 KL to the
frozen SFT reference adapter.

Gemma-4-E4B (8B params with per-layer embeddings) fits one A100 per rank, so this is plain data
parallel without DeepSpeed: torchrun, one full model per GPU, LoRA gradients all-reduced
manually at each optimizer step (no DDP hooks, so ranks may take different multimodal paths).
The frozen reference is a second PEFT adapter (`reference`, the SFT adapter) evaluated on the fly
under no_grad, so the KL anchor is exact in every cycle (the Qwen pipeline's precompute is exact
in cycle 1 only). Vision/audio towers stay in eval mode; the language model runs in train mode
with non-reentrant gradient checkpointing; LoRA dropout is disabled (old/new log-probs must match).

Output: OUTPUT_DIR/adapter (PEFT, policy adapter only, same keys/config as the SFT adapter, loadable
by the Gemma eval route `gemma_4_e4b_it_sft`), training_metrics.jsonl, training_manifest.json.

Usage:
    torchrun --nproc-per-node 8 rl/gemma4/train.py --config cfg.yaml --rollout-dir CYCLE/rollouts \
        --teacher-dir CYCLE/teacher --output-dir CYCLE/update --policy-checkpoint __INITIAL__
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from rl.examples import load_opd_examples
from rl.gemma4.student import (
    POLICY_ADAPTER,
    REFERENCE_ADAPTER,
    completion_log_probs,
    encode_student_prompt,
    import_eval_route,
    load_student,
    resolve_student_policy,
    student_policy_identity,
    to_device,
)
from rl.losses import opd_objective
from rl.runtime import atomic_write_json, fingerprint_checkpoint, load_yaml, sha256_file
from rl.teacher.score_xtok import xtok_teacher_identity

logger = logging.getLogger(__name__)
METRIC_KEYS = ("loss", "policy_loss", "kl_ref", "clip_fraction", "advantage_mean", "ref_old_absdiff", "new_old_absdiff")


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from transformers import get_cosine_schedule_with_warmup

    """
    Step 1: distributed setup, data join and per-rank split
    """
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    # Per-rank clip-audio cache: ranks on one node must not race on the same WAV segment files.
    os.environ["EXPLICIT_AUDIO_WAV_CACHE"] = os.environ.get("EXPLICIT_AUDIO_WAV_CACHE", "/tmp/gemma_opd_wav") + f"_rank{rank}"
    if world > 1:
        dist.init_process_group("nccl")
    config = load_yaml(args.config)
    train_cfg = config["train"]
    opd_cfg = config["opd"]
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

    """
    Step 2: model (policy + frozen reference adapter), optimizer, schedule
    """
    torch.manual_seed(int(config.get("seed", 1337)))
    eval_module = import_eval_route(config)
    model, processor = load_student(
        config, args.policy_checkpoint, device=f"cuda:{local_rank}", trainable=True, with_reference=kl_coefficient > 0
    )
    model.config.use_cache = False
    language_model = model.get_base_model().model.language_model
    if bool(train_cfg.get("gradient_checkpointing", True)):
        model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    language_model.train()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not params or any(f".{POLICY_ADAPTER}." not in n for n in names):
        raise AssertionError("trainable set must be exactly the policy adapter")
    initial = {n: p.detach().float().cpu().clone() for n, p in zip(names, params)}
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=float(train_cfg.get("weight_decay", 0.0)))
    warmup = math.ceil(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Gemma OPD data %s per_rank=%d world=%d grad_accum=%d steps=%d warmup=%d lr=%g kl=%g trainable=%d",
            json.dumps(data_stats), per_rank, world, grad_accum, total_steps, warmup, learning_rate, kl_coefficient,
            sum(p.numel() for p in params),
        )
    metrics_path = args.output_dir / "training_metrics.jsonl"
    if rank == 0:
        metrics_path.write_text("", encoding="utf-8")

    def sync_gradients() -> float:
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:
            flat = torch.cat([p.grad.reshape(-1).float() for p in params])
            dist.all_reduce(flat)
            flat /= world
            offset = 0
            for p in params:
                count = p.numel()
                p.grad.copy_(flat[offset : offset + count].view_as(p.grad))
                offset += count
        return float(torch.nn.utils.clip_grad_norm_(params, float(train_cfg["max_grad_norm"])))

    """
    Step 3: training loop (reference pass under no_grad, policy pass with grad)
    """
    sums = {key: 0.0 for key in METRIC_KEYS}
    seen = skipped = 0
    optimizer_step = 0
    micro = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    stop = False
    for epoch in range(epochs):
        if stop:
            break
        for index, example in enumerate(mine):
            rollout = example["rollout"]
            media = rollout["student_media"]
            try:
                inputs, frames = encode_student_prompt(
                    eval_module, processor, rollout["prompt"], num_frames=int(media["num_frames"]), audio_max_s=media["audio_max_s"]
                )
                if frames != int(media["frames_used"]) or int(inputs["input_ids"].shape[1]) != int(media["prompt_tokens"]):
                    raise RuntimeError(f"re-encoded prompt differs from rollout {media} vs frames={frames} len={inputs['input_ids'].shape[1]}")
                inputs = to_device(inputs, f"cuda:{local_rank}")
                completion = torch.tensor([rollout["completion_token_ids"]], device=f"cuda:{local_rank}")
                old = torch.tensor([rollout["old_token_logprobs"]], dtype=torch.float32, device=completion.device)
                advantages = torch.tensor([example["token_advantages"]], dtype=torch.float32, device=completion.device)
                mask = torch.tensor([example["answer_mask"]], dtype=torch.bool, device=completion.device)
                reference = None
                if kl_coefficient > 0:
                    model.set_adapter(REFERENCE_ADAPTER)
                    try:
                        with torch.no_grad():
                            reference = completion_log_probs(model, inputs, completion)
                    finally:
                        model.set_adapter(POLICY_ADAPTER)
                        for n, p in model.named_parameters():
                            if f".{REFERENCE_ADAPTER}." in n:
                                p.requires_grad_(False)
                new = completion_log_probs(model, inputs, completion)
                loss, metrics = opd_objective(
                    new, old, advantages, mask, clip_epsilon=float(train_cfg["clip_epsilon"]),
                    reference_log_probs=reference, kl_coefficient=kl_coefficient,
                )
                (loss / grad_accum).backward()
                seen += 1
                sums["loss"] += float(loss.detach())
                for key in ("policy_loss", "kl_ref", "clip_fraction", "advantage_mean"):
                    sums[key] += float(metrics[key])
                if reference is not None:
                    sums["ref_old_absdiff"] += float((reference - old).abs().masked_select(mask).mean())
                sums["new_old_absdiff"] += float((new.detach() - old).abs().masked_select(mask).mean())
            except torch.OutOfMemoryError:
                skipped += 1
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
                    [*sums.values(), float(seen), float(skipped)], dtype=torch.float64, device=f"cuda:{local_rank}"
                )
                if world > 1:
                    dist.all_reduce(snapshot)
                if rank == 0:
                    denom = max(1.0, float(snapshot[-2]))
                    record = {"epoch": epoch + 1, "step": optimizer_step, "completions": int(snapshot[-2]), "skipped": int(snapshot[-1])}
                    record.update({key: float(snapshot[i]) / denom for i, key in enumerate(METRIC_KEYS)})
                    record.update(grad_norm=grad_norm, learning_rate=float(scheduler.get_last_lr()[0]), seconds=time.time() - started)
                    logger.info("OPD %s", json.dumps(record))
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                if optimizer_step >= total_steps:
                    stop = True
                    break

    """
    Step 4: save the policy adapter (PEFT layout of the SFT adapter) and verify it
    """
    if world > 1:
        dist.barrier()
    manifest: dict[str, Any] = {}
    if rank == 0:
        from peft.utils.save_and_load import load_peft_weights

        adapter_dir = args.output_dir / "adapter"
        model.save_pretrained(str(adapter_dir), selected_adapters=[POLICY_ADAPTER], safe_serialization=True)
        saved = load_peft_weights(str(adapter_dir), device="cpu")
        sft = load_peft_weights(str(config["model"]["sft_checkpoint"]), device="cpu")
        if set(saved) != set(sft):
            raise AssertionError(f"saved adapter keys differ from the SFT adapter: {sorted(set(saved) ^ set(sft))[:6]}")
        start = load_peft_weights(str(resolve_student_policy(config, args.policy_checkpoint)), device="cpu")
        max_change = max(float((saved[k].float() - start[k].float()).abs().max()) for k in saved)
        rel_change = math.sqrt(sum(float((saved[k].float() - start[k].float()).pow(2).sum()) for k in saved)) / max(
            1e-12, math.sqrt(sum(float(start[k].float().pow(2).sum()) for k in saved))
        )
        live = {n: p.detach().float().cpu() for n, p in zip(names, params)}
        moved = sum(1 for n in names if not torch.equal(live[n], initial[n]))
        manifest = {
            "schema": "opd_gemma_training_manifest_v1",
            "config": str(args.config.resolve()),
            "config_sha256": sha256_file(args.config),
            "learning_rate": learning_rate,
            "kl_coefficient": kl_coefficient,
            "advantage_clip": float(opd_cfg.get("advantage_clip", 5.0)),
            "epochs": epochs,
            "source_policy_identity": expected_identity,
            "teacher_identity": expected_teacher,
            "data": data_stats,
            "optimizer_steps": optimizer_step,
            "examples_per_rank": per_rank,
            "skipped_oom_rank0": skipped,
            "world_size": world,
            "effective_batch_size": effective_batch,
            "adapter": fingerprint_checkpoint(adapter_dir),
            "adapter_tensor_count": len(saved),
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
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run(build_arg_parser().parse_args())
    if result:
        logger.info("Gemma OPD result: %s", json.dumps({k: v for k, v in result.items() if "identity" not in k}, default=str))


if __name__ == "__main__":
    main()
