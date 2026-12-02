#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train one multimodal GRPO cycle against an immutable SFT reference policy."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from rl.examples import load_training_examples
from rl.losses import completion_logits_only, grpo_objective, selected_token_log_probs
from rl.rewards.judge import judge_identity
from rl.runtime import (
    atomic_write_json,
    append_jsonl,
    encode_prompt,
    fingerprint_checkpoint,
    load_omni_runtime,
    load_yaml,
    policy_identity,
    rollout_context_identity,
    save_policy_adapter,
    sha256_file,
)

logger = logging.getLogger(__name__)


def completion_token_mask(prompt_length: int, total_length: int, *, device: Any = None) -> Any:
    """Return a [1, total_length] boolean mask selecting generated tokens only."""

    import torch

    if not 0 < prompt_length <= total_length:
        raise ValueError("invalid prompt/total lengths")
    mask = torch.zeros((1, total_length), dtype=torch.bool, device=device)
    mask[:, prompt_length:] = True
    return mask


build_completion_mask = completion_token_mask


def causal_token_log_probs(logits: Any, input_ids: Any) -> Any:
    """Return log p(token[t] | tokens[:t]) for every non-initial token."""

    import torch

    if logits.shape[:2] != input_ids.shape:
        raise ValueError("logits and input_ids sequence shapes differ")
    log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    return log_probs.gather(
        -1, input_ids[:, 1:].to(dtype=torch.long).unsqueeze(-1)
    ).squeeze(-1)


def _validate_done_markers(directory: Path, pattern: str, expected: int) -> None:
    markers = sorted(directory.glob(pattern))
    if len(markers) != expected:
        raise ValueError(
            f"expected {expected} completed stage markers matching {pattern}, found {len(markers)}"
        )
    incomplete = [path for path in markers if not json.loads(path.read_text()).get("complete")]
    if incomplete:
        raise ValueError(f"incomplete stage markers: {incomplete}")


def prepare_model_inputs(
    processor: Any,
    example: Mapping[str, Any],
    config: Mapping[str, Any],
    device: Any,
    model_dtype: Any,
) -> tuple[dict[str, Any], Any, Any, int]:
    """Encode a prompt, append its sampled completion, and build completion-only masks."""

    import torch

    rollout = example["rollout"]
    encoded = encode_prompt(processor, rollout["prompt"], config)
    use_aiv = bool(encoded.pop("use_audio_in_video"))
    # Let each Omni thinker recompute multimodal RoPE positions for the extended sequence.
    encoded.pop("position_ids", None)
    encoded.pop("rope_deltas", None)
    prompt_length = int(encoded["input_ids"].shape[1])
    completion_ids = torch.tensor(
        [rollout["completion_token_ids"]], dtype=encoded["input_ids"].dtype
    )
    input_ids = torch.cat([encoded["input_ids"], completion_ids], dim=1)
    attention_extension = torch.ones(
        (1, completion_ids.shape[1]), dtype=encoded["attention_mask"].dtype
    )
    encoded["input_ids"] = input_ids
    encoded["attention_mask"] = torch.cat(
        [encoded["attention_mask"], attention_extension], dim=1
    )
    max_length = int(config["data"]["max_sequence_length"])
    if input_ids.shape[1] > max_length:
        raise ValueError(
            f"combined length {input_ids.shape[1]} exceeds maximum {max_length}"
        )
    moved: dict[str, Any] = {"use_audio_in_video": use_aiv}
    for key, value in encoded.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif torch.is_floating_point(value):
            moved[key] = value.to(device=device, dtype=model_dtype)
        else:
            moved[key] = value.to(device)
    moved_completion_ids = completion_ids.to(device)
    completion_log_probs = torch.tensor(
        rollout["old_token_logprobs"], dtype=torch.float32, device=device
    )
    old = completion_log_probs.unsqueeze(0)
    return moved, moved_completion_ids, old, prompt_length


class VisionKeepalive:
    """Run a zero-weight dummy vision pass on prompts without images/videos (ZeRO-3 rank symmetry).

    ZeRO-3 gathers each submodule's partitioned parameters with collectives in execution order, so all ranks
    must run the same modules in the same order. Audio-only prompts (the multi-turn pool rows) skip
    the vision tower while video prompts on other ranks run it, which would desynchronise those collectives.
    This hook runs the vision tower on a minimal dummy patch grid right after the audio tower -- the position
    the real video pass takes in `Qwen3OmniMoeThinkerForConditionalGeneration.forward` (embed, audio, image,
    video, decoder) -- and adds `0 * sum(output)` to the audio features, so forward and backward visit the same
    modules on every rank while every logit stays unchanged. It is installed only when the training data
    contains a prompt without videos, so video-only runs are untouched.

    Usage:
        keepalive = VisionKeepalive(thinker)  # thinker = unwrapped PEFT model's base model
        logits = _forward(model, inputs, keepalive)
    """

    def __init__(self, thinker: Any) -> None:
        vision = thinker.config.vision_config
        self.thinker = thinker
        self.patch_dim = (
            int(vision.in_channels) * int(vision.temporal_patch_size) * int(vision.patch_size) ** 2
        )
        self.merge = int(vision.spatial_merge_size)
        self.active = False
        self.dummy_passes = 0
        self.handle = thinker.audio_tower.register_forward_hook(self._after_audio)

    def dummy_vision_zero(self, device: Any) -> Any:
        """Return a zero scalar that depends on a full vision-tower pass over a 1-token dummy grid."""

        import torch

        visual = self.thinker.visual
        pixels = torch.zeros(
            (self.merge * self.merge, self.patch_dim), dtype=visual.dtype, device=device
        )
        grid = torch.tensor([[1, self.merge, self.merge]], dtype=torch.long, device=device)
        output = visual(pixels, grid_thw=grid)
        merged = getattr(output, "pooler_output", None)
        if merged is None:
            merged = output[1] if isinstance(output, (tuple, list)) else output.last_hidden_state
        zero = merged.float().sum() * 0.0
        for feature in getattr(output, "deepstack_features", None) or []:
            zero = zero + feature.float().sum() * 0.0
        self.dummy_passes += 1
        return zero

    def _after_audio(self, _module: Any, _args: Any, output: Any) -> Any:
        if not self.active:
            return output
        self.active = False
        hidden = output.last_hidden_state
        output.last_hidden_state = hidden + self.dummy_vision_zero(hidden.device).to(hidden.dtype)
        return output


def needs_vision_keepalive(inputs: Mapping[str, Any]) -> bool:
    return "pixel_values_videos" not in inputs and "pixel_values" not in inputs


def _forward(model: Any, inputs: Mapping[str, Any], keepalive: VisionKeepalive | None = None) -> Any:
    kwargs = dict(inputs)
    use_aiv = kwargs.pop("use_audio_in_video")
    if keepalive is None or not needs_vision_keepalive(kwargs):
        return model(**kwargs, use_audio_in_video=use_aiv).logits
    if kwargs.get("input_features") is None:
        raise ValueError("vision keepalive anchors on the audio tower; a prompt without video needs audio")
    keepalive.active = True
    try:
        return model(**kwargs, use_audio_in_video=use_aiv).logits
    finally:
        if keepalive.active:
            keepalive.active = False
            raise RuntimeError("vision keepalive hook did not run: the audio tower was skipped")


def verify_preupdate_equivalence(
    runtime: Any,
    wrapped_model: Any,
    unwrapped_model: Any,
    example: Mapping[str, Any],
    config: Mapping[str, Any],
    device: Any,
    keepalive: VisionKeepalive | None = None,
) -> float:
    """Confirm the initial trainable policy produces the immutable SFT logits."""

    import torch

    model_dtype = getattr(unwrapped_model, "dtype", torch.bfloat16)
    inputs, completion_ids, _, prompt_length = prepare_model_inputs(
        runtime.processor, example, config, device, model_dtype
    )
    wrapped_model.eval()
    with (
        torch.no_grad(),
        runtime.policy_context(unwrapped_model),
        completion_logits_only(unwrapped_model, prompt_length, completion_ids.shape[1]),
    ):
        policy = selected_token_log_probs(
            _forward(wrapped_model, inputs, keepalive), completion_ids
        )
    with (
        torch.no_grad(),
        runtime.reference_context(unwrapped_model),
        completion_logits_only(unwrapped_model, prompt_length, completion_ids.shape[1]),
    ):
        reference = selected_token_log_probs(
            _forward(wrapped_model, inputs, keepalive), completion_ids
        )
    difference = (policy - reference).abs().max().item()
    tolerance = float(config["train"].get("preupdate_tolerance", 1e-5))
    if difference > tolerance:
        raise AssertionError(
            f"initial policy/reference mismatch: max_logprob_diff={difference} > {tolerance}"
        )
    wrapped_model.train()
    return float(difference)


def precompute_reference_log_probs(
    runtime: Any,
    wrapped_model: Any,
    unwrapped_model: Any,
    dataloader: Any,
    config: Mapping[str, Any],
    accelerator: Any,
    keepalive: VisionKeepalive | None = None,
) -> dict[int, Any]:
    """Compute frozen reference log-probs once with the untouched policy adapter.

    Used with `model.reference_precompute`: before any optimizer step the policy adapter equals
    the SFT reference, so a no-grad policy pass gives the exact reference log-probs (same forward
    numerics as a second adapter). Every rank walks its own (evenly padded) shard so ZeRO-3
    collectives stay in lockstep, then the per-completion tensors are all-gathered and keyed by
    `example["_ref_key"]`.
    """

    import torch
    from accelerate.utils import gather_object

    local: list[tuple[int, Any]] = []
    wrapped_model.eval()
    for example in dataloader:
        model_dtype = getattr(unwrapped_model, "dtype", torch.bfloat16)
        inputs, completion_ids, _, prompt_length = prepare_model_inputs(
            runtime.processor, example, config, accelerator.device, model_dtype
        )
        with (
            torch.no_grad(),
            runtime.policy_context(unwrapped_model),
            completion_logits_only(unwrapped_model, prompt_length, completion_ids.shape[1]),
        ):
            reference = selected_token_log_probs(
                _forward(wrapped_model, inputs, keepalive), completion_ids
            )
        local.append((int(example["_ref_key"]), reference.detach().float().cpu()))
    wrapped_model.train()
    return {key: value for key, value in gather_object(local)}


class _ExampleDataset:
    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


def _single_item_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) != 1:
        raise ValueError("GRPO media collation expects one completion per device")
    return batch[0]


def zero3_init_enabled(config: Mapping[str, Any]) -> bool:
    """Return whether ZeRO-3 should partition parameters while the model is being loaded.

    Expert LoRA (`train.lora.target_parameters`, PEFT `ParamWrapper` on the fused 3D MoE expert
    weights) must see the full parameter shapes when the adapter is injected; under `zero.Init`
    they are already partitioned placeholders and PEFT fails. The SFT path
    (swift) injects LoRA before DeepSpeed partitions, so expert LoRA defaults to the same: load
    unpartitioned, inject, and let `accelerator.prepare` partition. `distributed.zero3_init`
    overrides the default.
    """
    if int(config["distributed"].get("zero_stage", 0)) != 3:
        return False
    configured = config["distributed"].get("zero3_init")
    if configured is not None:
        return bool(configured)
    return not config["train"]["lora"].get("target_parameters")


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from accelerate import Accelerator, DeepSpeedPlugin
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup

    config = load_yaml(args.config)
    config_sha256 = sha256_file(args.config)
    rollout_dir = args.rollout_dir
    reward_dir = args.reward_dir
    expected_rollout_shards = int(config["distributed"]["rollout_workers"])
    expected_judge_shards = int(config["distributed"]["judge_replicas"])
    _validate_done_markers(rollout_dir, "shard-*.done.json", expected_rollout_shards)
    _validate_done_markers(reward_dir, "judge-*.done.json", expected_judge_shards)

    expected_identity = policy_identity(config, args.policy_checkpoint)
    expected_rollout_context = rollout_context_identity(config, expected_identity)
    expected_judge_identity = judge_identity(config)
    expected_sampling = {
        "candidate_count": int(
            args.expected_candidates
            or os.environ.get("GRPO_CANDIDATES", config["rollout"]["candidates"])
        ),
        "temperature": float(config["rollout"]["temperature"]),
        "top_p": float(config["rollout"]["top_p"]),
        "max_new_tokens": int(config["rollout"]["max_new_tokens"]),
        "seed": int(config.get("seed", 1337)),
    }
    if config["rollout"].get("top_k") is not None:
        expected_sampling["top_k"] = int(config["rollout"]["top_k"])
    rollout_paths = sorted(
        path
        for path in rollout_dir.glob("shard-*.jsonl")
        if not path.name.endswith(".errors.jsonl")
    )
    reward_paths = sorted(reward_dir.glob("judge-*.jsonl"))
    examples, data_stats = load_training_examples(
        rollout_paths,
        reward_paths,
        expected_policy_fingerprint=str(expected_identity["fingerprint"]),
        expected_judge_fingerprint=str(expected_judge_identity["fingerprint"]),
        expected_sampling=expected_sampling,
        expected_rollout_context_fingerprint=str(
            expected_rollout_context["fingerprint"]
        ),
    )
    if not examples:
        raise ValueError(f"no trainable GRPO groups: {data_stats}")

    train_cfg = config["train"]
    micro_batch = int(train_cfg.get("micro_batch_size", 1))
    if micro_batch != 1:
        raise ValueError("multimodal GRPO currently requires micro_batch_size=1")
    requested_world = int(os.environ.get("WORLD_SIZE", "1"))
    effective_batch = int(train_cfg["effective_batch_size"])
    if effective_batch % (requested_world * micro_batch):
        raise ValueError(
            "effective_batch_size must be divisible by WORLD_SIZE * micro_batch_size"
        )
    grad_accum = effective_batch // (requested_world * micro_batch)
    zero_stage = int(config["distributed"].get("zero_stage", 0))
    plugin = None
    if zero_stage:
        plugin = DeepSpeedPlugin(
            zero_stage=zero_stage,
            gradient_accumulation_steps=grad_accum,
            gradient_clipping=float(train_cfg["max_grad_norm"]),
            offload_optimizer_device=str(
                config["distributed"].get("offload_optimizer_device", "none")
            ),
            offload_param_device=str(
                config["distributed"].get("offload_param_device", "none")
            ),
            zero3_init_flag=zero3_init_enabled(config),
            zero3_save_16bit_model=False,
            transformer_moe_cls_names=(
                "Qwen3OmniMoeThinkerTextDecoderLayer"
                if config["model"]["family"] == "qwen3_omni"
                else None
            ),
        )
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision="bf16" if bool(train_cfg.get("bf16", True)) else "no",
        deepspeed_plugin=plugin,
        # total_steps is already expressed in global optimizer steps.  Accelerate's
        # default scheduler wrapper otherwise advances once per process when batches
        # are sharded, shortening the cosine schedule by WORLD_SIZE.
        step_scheduler_with_optimizer=False,
    )
    if accelerator.num_processes != requested_world:
        raise ValueError(
            f"launcher WORLD_SIZE={requested_world}, accelerate={accelerator.num_processes}"
        )
    torch.manual_seed(int(config.get("seed", 1337)))
    if torch.cuda.is_available() and "LOCAL_RANK" in os.environ:
        # Pin each rank to its own GPU before any load; a bare "cuda" device otherwise means
        # cuda:0 on every rank (GPU-0 memory overflow).
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if zero_stage == 3 and not zero3_init_enabled(config):
        # Accelerate registers HfDeepSpeedConfig even with zero3_init_flag=False, and transformers
        # then loads under zero.Init anyway. Drop it for the load + LoRA injection
        # so expert ParamWrappers see full shapes, then restore it before `accelerator.prepare`.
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
    generator = torch.Generator().manual_seed(int(config.get("seed", 1337)))
    for ref_key, example in enumerate(examples):
        example["_ref_key"] = ref_key
    dataloader = DataLoader(
        _ExampleDataset(examples),
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=_single_item_collate,
    )
    optimizer_steps_per_epoch = max(
        1, math.ceil(len(examples) / (accelerator.num_processes * grad_accum))
    )
    epochs = int(train_cfg.get("epochs", 1))
    total_steps = optimizer_steps_per_epoch * epochs
    max_steps = args.max_steps or train_cfg.get("max_steps")
    if max_steps:
        total_steps = min(total_steps, int(max_steps))
    warmup_steps = math.ceil(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))
    if accelerator.is_main_process:
        logger.info(
            "training data completions=%d groups=%d skipped_zero_variance=%d "
            "optimizer_steps=%d warmup_steps=%d world_size=%d grad_accum=%d",
            len(examples),
            int(data_stats["prompt_groups_with_valid_rewards"]),
            int(data_stats["skipped_groups_zero_variance"]),
            total_steps,
            warmup_steps,
            accelerator.num_processes,
            grad_accum,
        )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        runtime.model, optimizer, dataloader, scheduler
    )
    unwrapped = accelerator.unwrap_model(model)
    keepalive: VisionKeepalive | None = None
    if (
        zero_stage == 3
        and accelerator.num_processes > 1
        and config["model"]["family"] == "qwen3_omni"
        and any(not example["rollout"]["prompt"].get("videos") for example in examples)
    ):
        thinker = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
        keepalive = VisionKeepalive(thinker)
        if accelerator.is_main_process:
            logger.info("vision keepalive enabled for prompts without video (ZeRO-3 rank symmetry)")
    preupdate_difference = None
    reference_table: dict[int, Any] | None = None
    if runtime.reference_policy_mode == "precomputed":
        if args.policy_checkpoint and str(args.policy_checkpoint) not in {"", "__INITIAL__"}:
            if Path(args.policy_checkpoint).resolve() != Path(
                config["model"]["sft_checkpoint"]
            ).resolve():
                raise ValueError(
                    "model.reference_precompute is exact only while the policy equals the SFT "
                    f"adapter (cycle 1); got policy {args.policy_checkpoint}"
                )
        reference_table = precompute_reference_log_probs(
            runtime, model, unwrapped, dataloader, config, accelerator, keepalive
        )
        if accelerator.is_main_process:
            logger.info("precomputed reference log-probs for %d completions", len(reference_table))
    # The precomputed reference is the untouched policy itself, so the pre-update check is moot.
    if reference_table is None and (
        args.verify_preupdate or bool(train_cfg.get("verify_preupdate", False))
    ):
        preupdate_difference = verify_preupdate_equivalence(
            runtime,
            model,
            unwrapped,
            examples[0],
            config,
            accelerator.device,
            keepalive,
        )
        if accelerator.is_main_process:
            logger.info("pre-update policy/reference max diff %.8g", preupdate_difference)

    optimizer.zero_grad()
    optimizer_step = 0
    seen_completions = 0
    metric_sums = {"loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "clip_fraction": 0.0}
    logging_steps = int(train_cfg.get("logging_steps", 1))
    save_steps = int(train_cfg.get("save_steps", 0) or 0)
    metrics_path = args.output_dir / "training_metrics.jsonl"
    if accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("", encoding="utf-8")
    accelerator.wait_for_everyone()
    stop = False
    for epoch in range(epochs):
        if stop:
            break
        for example in dataloader:
            model_dtype = getattr(unwrapped, "dtype", torch.bfloat16)
            inputs, completion_ids, old_log_probs, prompt_length = prepare_model_inputs(
                runtime.processor,
                example,
                config,
                accelerator.device,
                model_dtype,
            )
            target_mask = torch.ones_like(completion_ids, dtype=torch.bool)
            advantage = torch.tensor(
                [float(example["advantage"])],
                dtype=torch.float32,
                device=accelerator.device,
            )
            with accelerator.accumulate(model):
                with (
                    runtime.policy_context(unwrapped),
                    completion_logits_only(
                        unwrapped, prompt_length, completion_ids.shape[1]
                    ),
                ):
                    policy_logits = _forward(model, inputs, keepalive)
                new_log_probs = selected_token_log_probs(
                    policy_logits, completion_ids
                )
                if reference_table is not None:
                    reference_log_probs = reference_table[int(example["_ref_key"])].to(
                        device=new_log_probs.device, dtype=new_log_probs.dtype
                    )
                else:
                    with (
                        torch.no_grad(),
                        runtime.reference_context(unwrapped),
                        completion_logits_only(
                            unwrapped, prompt_length, completion_ids.shape[1]
                        ),
                    ):
                        reference_logits = _forward(model, inputs, keepalive)
                        reference_log_probs = selected_token_log_probs(
                            reference_logits, completion_ids
                        )
                loss, metrics = grpo_objective(
                    new_log_probs,
                    old_log_probs,
                    reference_log_probs,
                    target_mask,
                    advantage,
                    clip_epsilon=float(train_cfg["clip_epsilon"]),
                    kl_coefficient=float(train_cfg["kl_coefficient"]),
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), float(train_cfg["max_grad_norm"])
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    optimizer_step += 1
                seen_completions += 1
                metric_sums["loss"] += float(loss.detach())
                for key in ("policy_loss", "kl", "clip_fraction"):
                    metric_sums[key] += float(metrics[key])
            if accelerator.sync_gradients and optimizer_step % logging_steps == 0:
                snapshot = torch.tensor(
                    [
                        metric_sums["loss"],
                        metric_sums["policy_loss"],
                        metric_sums["kl"],
                        metric_sums["clip_fraction"],
                        float(seen_completions),
                    ],
                    dtype=torch.float64,
                    device=accelerator.device,
                )
                snapshot = accelerator.reduce(snapshot, reduction="sum")
                if accelerator.is_main_process:
                    denom = max(1.0, float(snapshot[4].item()))
                    metrics_record = {
                        "epoch": epoch + 1,
                        "step": optimizer_step,
                        "completions": int(snapshot[4].item()),
                        "loss": float(snapshot[0].item()) / denom,
                        "policy_loss": float(snapshot[1].item()) / denom,
                        "kl": float(snapshot[2].item()) / denom,
                        "clip_fraction": float(snapshot[3].item()) / denom,
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                    }
                    logger.info(
                        "epoch=%d step=%d completions=%d loss=%.6f policy=%.6f kl=%.6f clip=%.4f lr=%.3e",
                        metrics_record["epoch"],
                        metrics_record["step"],
                        metrics_record["completions"],
                        metrics_record["loss"],
                        metrics_record["policy_loss"],
                        metrics_record["kl"],
                        metrics_record["clip_fraction"],
                        metrics_record["learning_rate"],
                    )
                    with metrics_path.open("a", encoding="utf-8") as metrics_handle:
                        append_jsonl(metrics_handle, metrics_record)
            if (
                accelerator.sync_gradients
                and save_steps > 0
                and optimizer_step > 0
                and optimizer_step % save_steps == 0
                and optimizer_step < total_steps
            ):
                checkpoint_dir = (
                    args.output_dir / "checkpoints" / f"step-{optimizer_step:06d}"
                )
                checkpoint_state = save_policy_adapter(
                    accelerator,
                    model,
                    checkpoint_dir,
                    verify_reload=False,
                )
                if accelerator.is_main_process:
                    atomic_write_json(
                        checkpoint_dir / "checkpoint_manifest.json",
                        {
                            "schema": "batch_grpo_intermediate_adapter_v1",
                            "optimizer_step": optimizer_step,
                            "total_steps": total_steps,
                            "source_policy_fingerprint": expected_identity["fingerprint"],
                            "adapter_tensor_count": len(checkpoint_state or {}),
                        },
                    )
                    logger.info("saved intermediate adapter %s", checkpoint_dir)
                model.train()
            if optimizer_step >= total_steps:
                stop = True
                break

    aggregate = torch.tensor(
        [
            metric_sums["loss"],
            metric_sums["policy_loss"],
            metric_sums["kl"],
            metric_sums["clip_fraction"],
            float(seen_completions),
        ],
        dtype=torch.float64,
        device=accelerator.device,
    )
    aggregate = accelerator.reduce(aggregate, reduction="sum")
    global_seen = int(aggregate[4].item())
    global_metric_sums = {
        key: float(aggregate[index].item())
        for index, key in enumerate(("loss", "policy_loss", "kl", "clip_fraction"))
    }

    adapter_dir = args.output_dir / "adapter"
    saved_state = save_policy_adapter(
        accelerator,
        model,
        adapter_dir,
        verify_reload=args.verify_reload,
    )
    manifest: dict[str, Any] = {}
    if accelerator.is_main_process:
        denom = max(1, global_seen)
        manifest = {
            "schema": "batch_grpo_training_manifest_v1",
            "config": str(args.config.resolve()),
            "config_sha256": config_sha256,
            "source_policy_identity": expected_identity,
            "source_policy_fingerprint": expected_identity["fingerprint"],
            "judge_fingerprint": data_stats["judge_fingerprint"],
            "data": data_stats,
            "optimizer_steps": optimizer_step,
            "seen_completions": global_seen,
            "epochs": epochs,
            "gradient_accumulation_steps": grad_accum,
            "world_size": accelerator.num_processes,
            "effective_batch_size": effective_batch,
            "preupdate_max_logprob_difference": preupdate_difference,
            "metrics": {
                key: value / denom for key, value in global_metric_sums.items()
            },
            "adapter": fingerprint_checkpoint(adapter_dir),
            "adapter_tensor_count": len(saved_state or {}),
        }
        if keepalive is not None:
            manifest["vision_keepalive_dummy_passes_rank0"] = keepalive.dummy_passes
        atomic_write_json(args.output_dir / "training_manifest.json", manifest)
    accelerator.wait_for_everyone()
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--reward-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy-checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--expected-candidates", type=int)
    parser.add_argument("--verify-preupdate", action="store_true")
    parser.add_argument("--verify-reload", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    result = run(build_arg_parser().parse_args())
    if result:
        logger.info("training result: %s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
