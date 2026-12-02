#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train one on-policy distillation (OPD) cycle from student rollouts and teacher token scores.

Inputs per cycle: student rollouts (`rl/qwen3_omni/rollouts.py`: completion token ids + unwarped
old-policy log-probs) and teacher scores (`rl/teacher/score.py`: teacher log-prob of every student
token + answer mask). The loss is the token-level clipped surrogate of `losses.opd_objective`
with per-token advantage `clamp(log pi_teacher - log pi_old)`; an optional KL to the immutable SFT
reference reuses `qwen3_omni.train_grpo.precompute_reference_log_probs` (exact in cycle 1 only).

Model loading, ZeRO-3 handling, the vision keepalive and adapter saving are imported from
`qwen3_omni/train_grpo.py` / `runtime.py`, so the saved adapter has the student SFT adapter's exact layout.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

from rl.examples import load_opd_examples
from rl.losses import completion_logits_only, selected_token_log_probs, opd_objective
from rl.qwen3_omni.train_grpo import (
    VisionKeepalive,
    _ExampleDataset,
    _forward,
    _single_item_collate,
    precompute_reference_log_probs,
    prepare_model_inputs,
    zero3_init_enabled,
)
from rl.runtime import (
    append_jsonl,
    atomic_write_json,
    fingerprint_checkpoint,
    load_omni_runtime,
    load_yaml,
    policy_identity,
    save_policy_adapter,
    sha256_file,
)
from rl.teacher.score import teacher_identity

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _peft_loads_on_cpu() -> Any:
    """Make PEFT load saved adapter weights to CPU instead of `infer_device()` ("cuda").

    With an unpartitioned load (expert LoRA, ZeRO-3 init off) every rank otherwise materialises the
    2.6 GB SFT adapter on cuda:0, and DeepSpeed's `module.to(device)` of the full 30B thinker then
    runs out of memory on GPU 0 ("Process ... has 2.81 GiB").
    """

    import peft.peft_model as peft_model_module
    import peft.utils.save_and_load as save_and_load

    saved = (peft_model_module.infer_device, save_and_load.infer_device)
    peft_model_module.infer_device = lambda: "cpu"
    save_and_load.infer_device = lambda: "cpu"
    try:
        yield
    finally:
        peft_model_module.infer_device, save_and_load.infer_device = saved


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from accelerate import Accelerator, DeepSpeedPlugin
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    config = load_yaml(args.config)
    config_sha256 = sha256_file(args.config)
    opd_cfg = config["opd"]
    train_cfg = config["train"]
    expected_identity = policy_identity(config, args.policy_checkpoint)
    expected_teacher = teacher_identity(config)
    rollout_paths = sorted(p for p in args.rollout_dir.glob("shard-*.jsonl") if not p.name.endswith(".errors.jsonl"))
    teacher_paths = sorted(args.teacher_dir.glob("teacher-*.jsonl"))
    examples, data_stats = load_opd_examples(
        rollout_paths,
        teacher_paths,
        expected_policy_fingerprint=str(expected_identity["fingerprint"]),
        expected_teacher_fingerprint=str(expected_teacher["fingerprint"]),
        advantage_clip=float(opd_cfg.get("advantage_clip", 5.0)),
    )
    if not examples:
        raise ValueError(f"no OPD training examples: {data_stats}")
    kl_coefficient = float(train_cfg.get("kl_coefficient", 0.0))

    requested_world = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = int(train_cfg["effective_batch_size"])
    if effective_batch % requested_world:
        raise ValueError("effective_batch_size must be divisible by WORLD_SIZE")
    grad_accum = effective_batch // requested_world
    zero_stage = int(config["distributed"].get("zero_stage", 0))
    plugin = None
    if zero_stage:
        plugin = DeepSpeedPlugin(
            zero_stage=zero_stage,
            gradient_accumulation_steps=grad_accum,
            gradient_clipping=float(train_cfg["max_grad_norm"]),
            offload_optimizer_device=str(config["distributed"].get("offload_optimizer_device", "none")),
            offload_param_device=str(config["distributed"].get("offload_param_device", "none")),
            zero3_init_flag=zero3_init_enabled(config),
            zero3_save_16bit_model=False,
            transformer_moe_cls_names="Qwen3OmniMoeThinkerTextDecoderLayer",
        )
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision="bf16" if bool(train_cfg.get("bf16", True)) else "no",
        deepspeed_plugin=plugin,
        step_scheduler_with_optimizer=False,
    )
    torch.manual_seed(int(config.get("seed", 1337)))
    if torch.cuda.is_available():
        torch.cuda.set_device(accelerator.local_process_index)
    with _peft_loads_on_cpu():
        if zero_stage == 3 and not zero3_init_enabled(config):
            from transformers.integrations.deepspeed import unset_hf_deepspeed_config

            unset_hf_deepspeed_config()
            runtime = load_omni_runtime(config, args.policy_checkpoint, for_training=True)
            accelerator.state.deepspeed_plugin.set_deepspeed_weakref()
        else:
            runtime = load_omni_runtime(config, args.policy_checkpoint, for_training=True)
    if runtime.identity["fingerprint"] != expected_identity["fingerprint"]:
        raise AssertionError("policy identity changed during model loading")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in runtime.model.parameters() if parameter.requires_grad],
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    for ref_key, example in enumerate(examples):
        example["_ref_key"] = ref_key
    generator = torch.Generator().manual_seed(int(config.get("seed", 1337)))
    dataloader = DataLoader(
        _ExampleDataset(examples),
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=_single_item_collate,
    )
    steps_per_epoch = max(1, math.ceil(len(examples) / (accelerator.num_processes * grad_accum)))
    epochs = int(train_cfg.get("epochs", 1))
    total_steps = steps_per_epoch * epochs
    max_steps = args.max_steps or train_cfg.get("max_steps")
    if max_steps:
        total_steps = min(total_steps, int(max_steps))
    warmup_steps = math.ceil(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    if accelerator.is_main_process:
        logger.info(
            "OPD data %s optimizer_steps=%d warmup=%d world=%d grad_accum=%d kl_coef=%g",
            json.dumps(data_stats),
            total_steps,
            warmup_steps,
            accelerator.num_processes,
            grad_accum,
            kl_coefficient,
        )
    model, optimizer, dataloader, scheduler = accelerator.prepare(runtime.model, optimizer, dataloader, scheduler)
    unwrapped = accelerator.unwrap_model(model)
    keepalive = None
    if (
        zero_stage == 3
        and accelerator.num_processes > 1
        and any(not example["rollout"]["prompt"].get("videos") for example in examples)
    ):
        thinker = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        keepalive = VisionKeepalive(thinker)
    reference_table = None
    if kl_coefficient > 0.0:
        if runtime.reference_policy_mode != "precomputed":
            raise ValueError("OPD KL-to-reference needs model.reference_precompute: true")
        reference_table = precompute_reference_log_probs(runtime, model, unwrapped, dataloader, config, accelerator, keepalive)

    optimizer.zero_grad()
    optimizer_step = 0
    seen = 0
    sums = {"loss": 0.0, "policy_loss": 0.0, "kl_ref": 0.0, "clip_fraction": 0.0, "advantage_mean": 0.0}
    metrics_path = args.output_dir / "training_metrics.jsonl"
    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("", encoding="utf-8")
    accelerator.wait_for_everyone()
    save_steps = int(train_cfg.get("save_steps", 0) or 0)
    stop = False
    for epoch in range(epochs):
        if stop:
            break
        for example in dataloader:
            dtype = getattr(unwrapped, "dtype", torch.bfloat16)
            inputs, completion_ids, old_log_probs, prompt_length = prepare_model_inputs(
                runtime.processor, example, config, accelerator.device, dtype
            )
            advantages = torch.tensor([example["token_advantages"]], dtype=torch.float32, device=accelerator.device)
            mask = torch.tensor([example["answer_mask"]], dtype=torch.bool, device=accelerator.device)
            with accelerator.accumulate(model):
                with runtime.policy_context(unwrapped), completion_logits_only(unwrapped, prompt_length, completion_ids.shape[1]):
                    logits = _forward(model, inputs, keepalive)
                new_log_probs = selected_token_log_probs(logits, completion_ids)
                reference = None
                if reference_table is not None:
                    reference = reference_table[int(example["_ref_key"])].to(device=new_log_probs.device, dtype=new_log_probs.dtype)
                loss, metrics = opd_objective(
                    new_log_probs,
                    old_log_probs,
                    advantages,
                    mask,
                    clip_epsilon=float(train_cfg["clip_epsilon"]),
                    reference_log_probs=reference,
                    kl_coefficient=kl_coefficient,
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), float(train_cfg["max_grad_norm"]))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    optimizer_step += 1
                seen += 1
                sums["loss"] += float(loss.detach())
                for key in ("policy_loss", "kl_ref", "clip_fraction", "advantage_mean"):
                    sums[key] += float(metrics[key])
            if accelerator.sync_gradients:
                snapshot = torch.tensor([*sums.values(), float(seen)], dtype=torch.float64, device=accelerator.device)
                snapshot = accelerator.reduce(snapshot, reduction="sum")
                if accelerator.is_main_process:
                    denom = max(1.0, float(snapshot[-1].item()))
                    record = {"epoch": epoch + 1, "step": optimizer_step, "completions": int(snapshot[-1].item())}
                    record.update({key: float(snapshot[i].item()) / denom for i, key in enumerate(sums)})
                    record["learning_rate"] = float(scheduler.get_last_lr()[0])
                    logger.info("OPD %s", json.dumps(record))
                    with metrics_path.open("a", encoding="utf-8") as handle:
                        append_jsonl(handle, record)
                if save_steps and optimizer_step % save_steps == 0 and optimizer_step < total_steps:
                    save_policy_adapter(accelerator, model, args.output_dir / "checkpoints" / f"step-{optimizer_step:06d}")
                    model.train()
            if optimizer_step >= total_steps:
                stop = True
                break

    adapter_dir = args.output_dir / "adapter"
    saved = save_policy_adapter(accelerator, model, adapter_dir, verify_reload=args.verify_reload)
    manifest: dict[str, Any] = {}
    if accelerator.is_main_process:
        manifest = {
            "schema": "opd_training_manifest_v1",
            "config": str(args.config.resolve()),
            "config_sha256": config_sha256,
            "learning_rate": float(train_cfg["learning_rate"]),
            "kl_coefficient": kl_coefficient,
            "advantage_clip": float(opd_cfg.get("advantage_clip", 5.0)),
            "epochs": epochs,
            "source_policy_identity": expected_identity,
            "teacher_identity": expected_teacher,
            "data": data_stats,
            "optimizer_steps": optimizer_step,
            "seen_completions_rank0": seen,
            "world_size": accelerator.num_processes,
            "effective_batch_size": effective_batch,
            "adapter": fingerprint_checkpoint(adapter_dir),
            "adapter_tensor_count": len(saved or {}),
        }
        atomic_write_json(args.output_dir / "training_manifest.json", manifest)
    accelerator.wait_for_everyone()
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy-checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--verify-reload", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run(build_arg_parser().parse_args())
    if result:
        logger.info("OPD training result: %s", json.dumps(result, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
