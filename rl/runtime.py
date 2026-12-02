#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared Qwen Omni prompt, media, adapter, and fingerprint utilities.

Heavy ML dependencies are imported lazily.  Dataset construction, schema checks, and
fingerprinting therefore remain usable in the CPU-only environment used by the unit tests.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import yaml

VID_TAG = "<video>"
AUD_TAG = "<audio>"
SILENT_TARGET = "<no need to response>"
POLICY_ADAPTER = "default"
REFERENCE_ADAPTER = "reference"
FINGERPRINT_VERSION = 1
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class InvalidPromptError(ValueError):
    """A source prompt cannot be safely encoded without corrupting media alignment."""


def canonical_json(value: Any) -> str:
    """Serialize a JSON-compatible value deterministically."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load YAML after expanding ordinary environment-variable references."""

    text = os.path.expandvars(Path(path).read_text(encoding="utf-8"))
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def reference_mode(config: Mapping[str, Any]) -> str:
    """Return how the immutable reference policy is represented.

    Existing Qwen3 SFT runs keep two adapter copies.  Thinking-origin Qwen3 and
    Qwen2.5 runs use the frozen base/full-SFT model with the policy adapter
    disabled as the reference.
    """

    model_cfg = config["model"]
    configured = model_cfg.get("reference_mode")
    if configured is None:
        configured = "adapter" if model_cfg["family"] == "qwen3_omni" else "base"
    mode = str(configured)
    if mode not in {"adapter", "base"}:
        raise ValueError(f"unsupported model.reference_mode: {mode!r}")
    if mode == "adapter" and not model_cfg.get("sft_checkpoint"):
        raise ValueError("adapter reference_mode requires model.sft_checkpoint")
    return mode


def thinking_enabled(config: Mapping[str, Any]) -> bool:
    return bool(config.get("model", {}).get("thinking", False))


def split_thinking_completion(text: str) -> dict[str, Any]:
    """Split a Qwen Thinking completion into reasoning and scoreable final text."""

    raw = str(text or "").strip()
    if THINK_OPEN not in raw:
        return {
            "raw_completion": raw,
            "reasoning": "",
            "final_answer": raw,
            "thinking_present": False,
            "thinking_closed": False,
        }
    after_open = raw.split(THINK_OPEN, 1)[1]
    if THINK_CLOSE not in after_open:
        return {
            "raw_completion": raw,
            "reasoning": after_open.strip(),
            "final_answer": "",
            "thinking_present": True,
            "thinking_closed": False,
        }
    reasoning, final_answer = after_open.split(THINK_CLOSE, 1)
    return {
        "raw_completion": raw,
        "reasoning": reasoning.strip(),
        "final_answer": final_answer.strip(),
        "thinking_present": True,
        "thinking_closed": True,
    }


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically replace a small JSON metadata file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def iter_jsonl(paths: str | Path | Sequence[str | Path]) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from one or more JSONL files."""

    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                yield value


def append_jsonl(handle: Any, value: Mapping[str, Any]) -> None:
    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()


def repair_incomplete_jsonl_tail(path: str | Path) -> bool:
    """Drop only an unterminated final record left by a killed append-only writer."""

    target = Path(path)
    if not target.exists() or target.stat().st_size == 0:
        return False
    with target.open("rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return False
        position = handle.tell() - 1
        while position > 0:
            position -= 1
            handle.seek(position)
            if handle.read(1) == b"\n":
                handle.truncate(position + 1)
                return True
        handle.truncate(0)
    return True


def fingerprint_checkpoint(path: str | Path) -> dict[str, Any]:
    """Return a stable, reasonably cheap identity for a model or adapter checkpoint.

    Adapter weights and metadata are content-hashed.  Full-model shards are represented by
    their names and sizes, while their index/config files are content-hashed.  This avoids
    rereading tens of gigabytes for every stage while still detecting replacement, missing, or
    differently sharded checkpoints.  Source checkpoints are assumed immutable by the pipeline.
    """

    checkpoint = Path(path)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if checkpoint.is_file():
        payload = {
            "version": FINGERPRINT_VERSION,
            "kind": "file",
            "path": str(checkpoint.resolve()),
            "size": checkpoint.stat().st_size,
            "sha256": sha256_file(checkpoint),
        }
        return {**payload, "fingerprint": sha256_json(payload)}

    entries: list[dict[str, Any]] = []
    metadata_suffixes = (".json", ".yaml", ".yml", ".txt")
    for item in sorted(p for p in checkpoint.rglob("*") if p.is_file()):
        relative = item.relative_to(checkpoint).as_posix()
        stat = item.stat()
        entry: dict[str, Any] = {"name": relative, "size": stat.st_size}
        if (
            item.name.startswith("adapter_model")
            or item.name == "adapter_config.json"
            or item.name.endswith(".index.json")
            or item.suffix.lower() in metadata_suffixes
        ):
            entry["sha256"] = sha256_file(item)
        entries.append(entry)
    if not entries:
        raise ValueError(f"checkpoint directory is empty: {checkpoint}")
    payload = {
        "version": FINGERPRINT_VERSION,
        "kind": "directory",
        "path": str(checkpoint.resolve()),
        "entries": entries,
    }
    return {**payload, "fingerprint": sha256_json(payload)}


def reference_precompute(config: Mapping[str, Any]) -> bool:
    """Return True when an adapter reference is precomputed instead of loaded as a 2nd adapter.

    PEFT 0.19 allows only one adapter per model with `target_parameters` (fused MoE expert LoRA),
    so an expert-LoRA SFT checkpoint cannot be loaded twice (policy + frozen reference) on one
    model. With `model.reference_precompute: true` only the policy adapter is loaded
    and the update computes the reference log-probs with a no-grad pass before the first optimizer
    step, which is exact while the policy still equals the SFT adapter (cycle 1 only).
    """

    return reference_mode(config) == "adapter" and bool(
        config["model"].get("reference_precompute", False)
    )


def resolve_policy_checkpoint(
    config: Mapping[str, Any], policy_checkpoint: str | Path | None
) -> Path | None:
    """Resolve the policy checkpoint for a cycle.

    Adapter-reference Qwen3 begins from its immutable SFT adapter.  Base-reference
    Qwen3 Thinking and Qwen2.5 begin with a newly attached, output-preserving LoRA.
    """

    if policy_checkpoint and str(policy_checkpoint) not in {"", "__INITIAL__"}:
        return Path(policy_checkpoint)
    model_cfg = config["model"]
    if model_cfg["family"] == "qwen3_omni" and reference_mode(config) == "adapter":
        return Path(model_cfg["sft_checkpoint"])
    return None


def policy_identity(
    config: Mapping[str, Any], policy_checkpoint: str | Path | None = None
) -> dict[str, Any]:
    """Fingerprint every immutable input that determines rollout-policy logits."""

    model_cfg = config["model"]
    family = str(model_cfg["family"])
    mode = reference_mode(config)
    base_path = Path(model_cfg["base_path"])
    resolved_policy = resolve_policy_checkpoint(config, policy_checkpoint)
    base_fingerprint = fingerprint_checkpoint(base_path)
    if mode == "adapter":
        reference_fingerprint = fingerprint_checkpoint(Path(model_cfg["sft_checkpoint"]))
    else:
        reference_fingerprint = base_fingerprint
    identity: dict[str, Any] = {
        "schema": "grpo_policy_identity_v1",
        "family": family,
        "base": base_fingerprint,
        "reference": reference_fingerprint,
        "lora": copy.deepcopy(config["train"]["lora"]),
    }
    if "reference_mode" in model_cfg:
        identity["reference_mode"] = mode
    if thinking_enabled(config):
        identity["thinking"] = True
    if resolved_policy is None:
        identity["policy"] = {
            "kind": "zero_initialized_rl_lora",
            "seed": int(config.get("seed", 1337)),
        }
    else:
        identity["policy"] = fingerprint_checkpoint(resolved_policy)
    identity["fingerprint"] = sha256_json(identity)
    return identity


def rollout_context_identity(
    config: Mapping[str, Any], policy: Mapping[str, Any]
) -> dict[str, Any]:
    """Identify policy plus prompt/media encoding settings used for old log-probabilities."""

    identity = {
        "schema": "grpo_rollout_context_v1",
        "policy_fingerprint": policy["fingerprint"],
        "model_family": config["model"]["family"],
        "attn_implementation": config["model"].get("attn_implementation", "sdpa"),
        "media": copy.deepcopy(config.get("media", {})),
        "max_sequence_length": int(config["data"]["max_sequence_length"]),
        "package_versions": {
            package: _package_version(package)
            for package in ("torch", "transformers", "peft", "qwen-omni-utils")
        },
    }
    if thinking_enabled(config):
        identity["thinking"] = {
            "enabled": True,
            "instruction": str(config["model"].get("thinking_instruction") or ""),
            "require_closed": bool(
                config.get("rollout", {}).get("require_closed_thinking", True)
            ),
        }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def _package_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def split_media_tags(content: str) -> list[str]:
    """Split text into ordered media tags and plain-text runs."""

    return [part for part in re.split(f"({VID_TAG}|{AUD_TAG})", content) if part]


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    raise ValueError("the GRPO input requires string message content")


def _resolve_media_path(raw: Any, media_root: Path) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"invalid media path: {raw!r}")
    path = Path(raw)
    if not path.is_absolute():
        path = media_root / path
    return str(path.resolve())


def normalize_and_validate_media(
    sample: Mapping[str, Any],
    media_root: str | Path,
    *,
    require_exists: bool = True,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Resolve media paths and verify exact tag/list order and cardinality."""

    normalized = copy.deepcopy(dict(sample))
    root = Path(media_root)
    videos = [_resolve_media_path(path, root) for path in sample.get("videos") or []]
    audios = [_resolve_media_path(path, root) for path in sample.get("audios") or []]
    video_index = 0
    audio_index = 0
    ordered: list[tuple[str, str]] = []
    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        if message.get("role") != "user":
            _message_text(message)
            continue
        for part in split_media_tags(_message_text(message)):
            if part == VID_TAG:
                if video_index >= len(videos):
                    raise ValueError("media tags exceed videos list")
                ordered.append(("video", videos[video_index]))
                video_index += 1
            elif part == AUD_TAG:
                if audio_index >= len(audios):
                    raise ValueError("media tags exceed audios list")
                ordered.append(("audio", audios[audio_index]))
                audio_index += 1
    if video_index != len(videos):
        raise ValueError(
            f"videos list has {len(videos) - video_index} unreferenced path(s)"
        )
    if audio_index != len(audios):
        raise ValueError(
            f"audios list has {len(audios) - audio_index} unreferenced path(s)"
        )
    if require_exists:
        missing = [path for _, path in ordered if not Path(path).is_file()]
        if missing:
            raise ValueError(f"missing media path(s): {missing[:3]}")
    normalized["videos"] = videos
    normalized["audios"] = audios
    return normalized, ordered


def video_identity_keys(sample: Mapping[str, Any]) -> set[str]:
    """Return all identities that must stay on one side of a video-disjoint split."""

    keys = {f"path:{Path(path).resolve()}" for path in sample.get("videos") or []}
    if sample.get("video_uid"):
        keys.add(f"uid:{sample['video_uid']}")
    if not keys:
        keys.add(f"row:{sha256_json(sample)}")
    return keys


def prompt_messages(sample: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    """Return the rollout-visible prefix and the held-out final assistant target."""

    messages = sample.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    if messages[-1].get("role") != "assistant":
        raise ValueError("the final message must be the assistant target")
    target = _message_text(messages[-1]).strip()
    if not target:
        raise ValueError("the final assistant target is empty")
    prefix = copy.deepcopy(messages[:-1])
    if not prefix or prefix[-1].get("role") != "user":
        raise ValueError("the assistant target must follow a user turn")
    return prefix, target


def _video_block(path: str, config: Mapping[str, Any]) -> dict[str, Any]:
    media = config.get("media", {})
    return {
        "type": "video",
        "video": path,
        "fps": float(media.get("fps", 2.0)),
        "max_frames": int(media.get("max_frames", 45)),
        "max_pixels": int(media.get("video_max_pixels", 100352)),
        "min_pixels": int(media.get("video_min_pixels", 25088)),
    }


def structured_conversation(
    prompt: Mapping[str, Any], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Convert a hidden-target prompt to Qwen structured content in exact media order."""

    videos = list(prompt.get("videos") or [])
    audios = list(prompt.get("audios") or [])
    video_index = 0
    audio_index = 0
    conversation: list[dict[str, Any]] = []
    for message in prompt["messages"]:
        role = str(message["role"])
        content = _message_text(message)
        if role != "user":
            conversation.append(
                {"role": role, "content": [{"type": "text", "text": content}]}
            )
            continue
        blocks: list[dict[str, Any]] = []
        for part in split_media_tags(content):
            if part == VID_TAG:
                if video_index >= len(videos):
                    raise ValueError("media tags exceed videos list")
                blocks.append(_video_block(videos[video_index], config))
                video_index += 1
            elif part == AUD_TAG:
                if audio_index >= len(audios):
                    raise ValueError("media tags exceed audios list")
                blocks.append({"type": "audio", "audio": audios[audio_index]})
                audio_index += 1
            elif part:
                blocks.append({"type": "text", "text": part})
        if not blocks:
            blocks = [{"type": "text", "text": ""}]
        conversation.append({"role": role, "content": blocks})
    if video_index != len(videos) or audio_index != len(audios):
        raise ValueError("unreferenced media path after structured conversion")
    if any(message["role"] == "assistant" for message in conversation[-1:]):
        raise ValueError("rollout prompt unexpectedly ends with an assistant target")
    return conversation


def generation_conversation(
    prompt: Mapping[str, Any], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Build the rollout conversation and append a fixed Thinking instruction."""

    conversation = structured_conversation(prompt, config)
    if not thinking_enabled(config):
        return conversation
    instruction = str(config["model"].get("thinking_instruction") or "").strip()
    if instruction:
        for message in reversed(conversation):
            if message.get("role") == "user":
                message["content"].append(
                    {"type": "text", "text": f"\n\n{instruction}"}
                )
                break
    return conversation


def chat_template_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": False,
    }
    if thinking_enabled(config):
        kwargs["enable_thinking"] = True
    return kwargs


def encode_prompt(
    processor: Any, prompt: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Encode one multimodal prompt without exposing its held-out reference."""

    from qwen_omni_utils import process_mm_info

    try:
        conversation = generation_conversation(prompt, config)
        use_aiv = bool(config.get("media", {}).get("use_audio_in_video", True))
        text = processor.apply_chat_template(
            conversation, **chat_template_kwargs(config)
        )
        audios, images, videos = process_mm_info(
            conversation, use_audio_in_video=use_aiv
        )
        inputs = processor(
            text=[text],
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_aiv,
        )
    except InvalidPromptError:
        raise
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        raise InvalidPromptError(
            f"multimodal prompt encoding failed ({type(error).__name__}): {error}"
        ) from error
    max_length = int(config["data"]["max_sequence_length"])
    max_new_tokens = int(config["rollout"]["max_new_tokens"])
    prompt_length = int(inputs["input_ids"].shape[1])
    if prompt_length + max_new_tokens > max_length:
        raise InvalidPromptError(
            f"prompt length {prompt_length} + max_new_tokens {max_new_tokens} "
            f"exceeds max_sequence_length {max_length}"
        )
    inputs["use_audio_in_video"] = use_aiv
    return inputs


def expand_inputs_for_candidates(
    inputs: Mapping[str, Any], candidate_count: int
) -> dict[str, Any]:
    """Tile one encoded prompt into `candidate_count` identical generation rows.

    Do NOT use `generate(num_return_sequences=n)` for Qwen Omni thinkers: HF's generic
    `_expand_inputs_for_generation` applies `repeat_interleave(n, dim=0)` to every tensor kwarg.
    That is right for per-sequence tensors (`input_ids`, `attention_mask`) but corrupts the
    flattened media tensors -- `pixel_values_videos` is `(num_patches, patch_dim)` for the whole
    prompt and `video_grid_thw` is `(num_videos, 3)`, so interleaving duplicates every patch n
    times and candidate k's video becomes a mosaic of patches from the k-th 1/n of the clip (the
    model then describes "abstract, glitch-like patterns"). Multiple audios in `input_features`
    get mis-assigned the same way. Tiling each tensor as a whole keeps every row's media intact
    and in the original order, which is exactly what Qwen's batched rope/scatter code expects.
    """

    import torch

    if candidate_count < 1:
        raise ValueError("candidate_count must be >= 1")
    batch = int(inputs["input_ids"].shape[0])
    if batch != 1:
        raise ValueError(f"expected one encoded prompt, got batch size {batch}")
    expanded: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value) and value.dim() > 0:
            expanded[key] = value.repeat(candidate_count, *([1] * (value.dim() - 1)))
        else:
            expanded[key] = value
    return expanded


def resolve_stop_token_ids(processor: Any) -> list[int]:
    tokenizer = processor.tokenizer
    result: list[int] = []
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        result.append(im_end)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and eos >= 0 and eos not in result:
        result.append(eos)
    return result


def _patch_peft_transformers_v5_conversion() -> None:
    """Apply the repository's Qwen3 thinker-fixed PEFT 0.19 workaround."""

    import peft.peft_model as peft_model_module
    import peft.utils.save_and_load as peft_save_and_load
    import peft.utils.transformers_weight_conversion as peft_weight_conversion

    peft_save_and_load.is_transformers_ge_v5 = False
    peft_model_module.set_peft_model_state_dict.__globals__["is_transformers_ge_v5"] = (
        False
    )
    peft_weight_conversion.convert_peft_adapter_state_dict_for_transformers = (
        lambda model, peft_config, adapter_state_dict, adapter_name: adapter_state_dict
    )
    # PEFT 0.19 calls `_maybe_shard_state_dict_for_tp` whenever torch.distributed is initialised and
    # reads `base_layer.weight` on every LoRA layer, which crashes for fused-expert ParamWrappers
    # (`Qwen3OmniMoeThinkerTextExperts` has no `.weight`). We never use HF tensor
    # parallelism (ZeRO-3 shards differently), so skip the TP pass unless a module carries a TP plan.
    original_tp = getattr(peft_save_and_load, "_original_maybe_shard_state_dict_for_tp", None)
    if original_tp is None:
        original_tp = peft_save_and_load._maybe_shard_state_dict_for_tp
        peft_save_and_load._original_maybe_shard_state_dict_for_tp = original_tp

    def _shard_only_with_tp_plan(model: Any, state_dict: Any, adapter_name: str) -> None:
        if any(getattr(module, "_hf_tp_plan", None) is not None for module in model.modules()):
            original_tp(model, state_dict, adapter_name)

    peft_save_and_load._maybe_shard_state_dict_for_tp = _shard_only_with_tp_plan


def make_lora_config(config: Mapping[str, Any]) -> Any:
    from peft import LoraConfig

    lora = config["train"]["lora"]
    # Optional `target_parameters` (PEFT >= 0.17 ParamWrapper) adds LoRA on fused nn.Parameter
    # weights such as the Qwen3-Omni MoE `experts.gate_up_proj` / `experts.down_proj`, which are
    # not nn.Linear modules and so can never match `target_modules`. Omitted -> unchanged config.
    extra: dict[str, Any] = {}
    if lora.get("target_parameters"):
        extra["target_parameters"] = list(lora["target_parameters"])
    return LoraConfig(
        task_type="CAUSAL_LM",
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora.get("dropout", 0.0)),
        target_modules=list(lora["target_modules"]),
        bias="none",
        **extra,
    )


def _adapter_load_device(trainable: bool) -> dict[str, str]:
    """Load adapter safetensors on CPU for the update job (base model is on CPU until prepare).

    PEFT defaults `torch_device` to `infer_device()` == "cuda", i.e. cuda:0 on every rank before any
    `set_device`. With a 646M-param expert adapter that put ~2.8 GiB from each of 8 ranks on GPU 0,
    and DeepSpeed's `module.to(device)` of the unsharded model then OOMed rank 0.
    Rollouts keep PEFT's default (base model is already dispatched across GPUs there).
    """

    return {"torch_device": "cpu"} if trainable else {}


def attach_qwen3_adapters(
    base_model: Any,
    reference_adapter: str | Path,
    policy_adapter: str | Path,
    *,
    trainable: bool,
) -> Any:
    """Load frozen/reference and trainable/policy copies into one Qwen3 base."""

    from peft import PeftModel

    _patch_peft_transformers_v5_conversion()
    model = PeftModel.from_pretrained(
        base_model,
        str(reference_adapter),
        adapter_name=REFERENCE_ADAPTER,
        is_trainable=False,
        **_adapter_load_device(trainable),
    )
    model.load_adapter(
        str(policy_adapter),
        adapter_name=POLICY_ADAPTER,
        is_trainable=trainable,
        **_adapter_load_device(trainable),
    )
    model.set_adapter(POLICY_ADAPTER)
    return model


def attach_base_reference_policy(
    base_model: Any,
    lora_config: Any,
    policy_adapter: str | Path | None,
    *,
    trainable: bool,
) -> Any:
    """Attach/reload a policy LoRA while the adapter-disabled base is reference."""

    from peft import PeftModel, get_peft_model

    _patch_peft_transformers_v5_conversion()
    if policy_adapter is not None:
        model = PeftModel.from_pretrained(
            base_model,
            str(policy_adapter),
            adapter_name=POLICY_ADAPTER,
            is_trainable=trainable,
            **_adapter_load_device(trainable),
        )
    else:
        model = get_peft_model(
            base_model,
            lora_config,
            adapter_name=POLICY_ADAPTER,
            autocast_adapter_dtype=False,
        )
        if not trainable:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
    model.set_adapter(POLICY_ADAPTER)
    return model


def attach_qwen3_base_policy(
    thinking_model: Any,
    lora_config: Any,
    policy_adapter: str | Path | None,
    *,
    trainable: bool,
) -> Any:
    """Attach an RL LoRA to Qwen3 Thinking with the frozen base as reference."""

    return attach_base_reference_policy(
        thinking_model, lora_config, policy_adapter, trainable=trainable
    )


def attach_qwen25_policy(
    full_sft_model: Any,
    lora_config: Any,
    policy_adapter: str | Path | None,
    *,
    trainable: bool,
) -> Any:
    """Attach or reload the RL LoRA above the frozen Qwen2.5 full SFT model."""

    return attach_base_reference_policy(
        full_sft_model, lora_config, policy_adapter, trainable=trainable
    )


def configure_grpo_adapters(model: Any, config: Mapping[str, Any]) -> None:
    """Validate the requested LoRA shape and force dropout off for policy/reference."""

    import torch

    requested = config["train"]["lora"]
    requested_targets = set(requested["target_modules"])
    for adapter_name, adapter_config in model.peft_config.items():
        if int(adapter_config.r) != int(requested["rank"]):
            raise ValueError(
                f"adapter {adapter_name} rank {adapter_config.r} != configured {requested['rank']}"
            )
        if int(adapter_config.lora_alpha) != int(requested["alpha"]):
            raise ValueError(
                f"adapter {adapter_name} alpha {adapter_config.lora_alpha} != configured {requested['alpha']}"
            )
        configured_targets = adapter_config.target_modules or []
        actual_targets = (
            {configured_targets}
            if isinstance(configured_targets, str)
            else set(configured_targets)
        )
        if actual_targets != requested_targets:
            raise ValueError(
                f"adapter {adapter_name} targets {sorted(actual_targets)} != configured "
                f"{sorted(requested_targets)}"
            )
        requested_params = set(requested.get("target_parameters") or [])
        actual_params = set(getattr(adapter_config, "target_parameters", None) or [])
        if actual_params != requested_params:
            raise ValueError(
                f"adapter {adapter_name} target_parameters {sorted(actual_params)} != configured "
                f"{sorted(requested_params)}"
            )
        adapter_config.lora_dropout = float(requested.get("dropout", 0.0))
    probability = float(requested.get("dropout", 0.0))
    for module in model.modules():
        dropouts = getattr(module, "lora_dropout", None)
        if dropouts is None:
            continue
        for adapter_name in list(model.peft_config):
            if adapter_name in dropouts:
                dropouts[adapter_name] = (
                    torch.nn.Identity()
                    if probability == 0.0
                    else torch.nn.Dropout(probability)
                )


class OmniPolicyRuntime:
    """One policy model with an in-place immutable SFT reference view."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        family: str,
        identity: Mapping[str, Any],
        reference_policy_mode: str | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.family = family
        self.identity = dict(identity)
        self.reference_policy_mode = reference_policy_mode or (
            "adapter" if family == "qwen3_omni" else "base"
        )

    @contextlib.contextmanager
    def policy_context(self, model: Any | None = None) -> Iterator[None]:
        target = model or self.model
        target.set_adapter(POLICY_ADAPTER)
        try:
            yield
        finally:
            target.set_adapter(POLICY_ADAPTER)

    @contextlib.contextmanager
    def reference_context(self, model: Any | None = None) -> Iterator[None]:
        target = model or self.model
        if self.reference_policy_mode == "precomputed":
            raise RuntimeError(
                "reference adapter is not loaded (model.reference_precompute); use the "
                "precomputed reference log-probs"
            )
        if self.reference_policy_mode == "adapter":
            target.set_adapter(REFERENCE_ADAPTER)
            # PEFT's set_adapter() marks the selected adapter trainable even when it was loaded
            # with is_trainable=False.  The reference is never allowed to acquire gradients.
            for name, parameter in target.named_parameters():
                if f".{REFERENCE_ADAPTER}." in name:
                    parameter.requires_grad_(False)
            try:
                yield
            finally:
                target.set_adapter(POLICY_ADAPTER)
        else:
            with target.disable_adapter():
                yield

    def generate_group(
        self,
        prompt: Mapping[str, Any],
        config: Mapping[str, Any],
        *,
        candidate_count: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        """Sample a prompt group and retain exact old-policy token log-probabilities."""

        import torch

        inputs = encode_prompt(self.processor, prompt, config)
        model_device = getattr(self.model, "device", next(self.model.parameters()).device)
        model_dtype = getattr(self.model, "dtype", None)
        moved: dict[str, Any] = {}
        use_aiv = bool(inputs.pop("use_audio_in_video"))
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                moved[key] = value
            elif torch.is_floating_point(value) and model_dtype is not None:
                moved[key] = value.to(device=model_device, dtype=model_dtype)
            else:
                moved[key] = value.to(model_device)
        # Expand to one row per candidate ourselves; `num_return_sequences` scrambles video patches
        # (see `expand_inputs_for_candidates`).
        moved = expand_inputs_for_candidates(moved, candidate_count)
        prompt_length = int(moved["input_ids"].shape[1])
        rollout = config["rollout"]
        stop_ids = resolve_stop_token_ids(self.processor)
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.processor.tokenizer.eos_token_id
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.model.eval()
        generation_kwargs: dict[str, Any] = {
            "do_sample": True,
            "temperature": float(rollout["temperature"]),
            "top_p": float(rollout["top_p"]),
            "max_new_tokens": int(rollout["max_new_tokens"]),
            "num_return_sequences": 1,
            "return_dict_in_generate": True,
            "output_logits": True,
            "use_audio_in_video": use_aiv,
            "eos_token_id": stop_ids,
            "pad_token_id": pad_token_id,
        }
        if rollout.get("top_k") is not None:
            generation_kwargs["top_k"] = int(rollout["top_k"])
        with self.policy_context(), torch.no_grad():
            generated = self.model.generate(
                **moved,
                **generation_kwargs,
            )
            # `scores` have temperature/top-p warpers applied and are not the old policy's raw
            # token probabilities. `logits` are the unwarped model outputs required by PPO/GRPO.
            step_logits = torch.stack(generated.logits, dim=1).float()
            sampled_ids = generated.sequences[
                :, prompt_length : prompt_length + step_logits.shape[1]
            ]
            transition = torch.log_softmax(step_logits, dim=-1).gather(
                -1, sampled_ids.unsqueeze(-1)
            ).squeeze(-1)

        results: list[dict[str, Any]] = []
        stop_set = set(stop_ids)
        for candidate_id in range(candidate_count):
            raw_ids = generated.sequences[candidate_id, prompt_length:].tolist()
            raw_scores = transition[candidate_id].float().cpu().tolist()
            keep = min(len(raw_ids), len(raw_scores))
            token_ids: list[int] = []
            log_probs: list[float] = []
            for token_id, log_prob in zip(raw_ids[:keep], raw_scores[:keep]):
                token_ids.append(int(token_id))
                log_probs.append(float(log_prob))
                if int(token_id) in stop_set:
                    break
            text = self.processor.tokenizer.decode(
                token_ids, skip_special_tokens=True
            ).strip()
            result = {
                "candidate_id": candidate_id,
                "completion_text": text,
                "completion_token_ids": token_ids,
                "old_token_logprobs": log_probs,
            }
            if thinking_enabled(config):
                parsed = split_thinking_completion(text)
                result.update(
                    {
                        "completion_reasoning": parsed["reasoning"],
                        "completion_final_answer": parsed["final_answer"],
                        "thinking_present": parsed["thinking_present"],
                        "thinking_closed": parsed["thinking_closed"],
                    }
                )
            results.append(result)
        return results


def load_omni_runtime(
    config: Mapping[str, Any],
    policy_checkpoint: str | Path | None = None,
    *,
    for_training: bool,
) -> OmniPolicyRuntime:
    """Load the configured Qwen thinker and its policy/reference adapter views."""

    import torch

    model_cfg = config["model"]
    family = str(model_cfg["family"])
    mode = reference_mode(config)
    dtype = torch.bfloat16 if bool(config["train"].get("bf16", True)) else torch.float32
    common: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": model_cfg.get("attn_implementation", "sdpa"),
        "low_cpu_mem_usage": True,
    }
    if not for_training:
        common["device_map"] = model_cfg.get("rollout_device_map", "auto")

    if family == "qwen3_omni":
        from transformers import (
            Qwen3OmniMoeProcessor,
            Qwen3OmniMoeThinkerForConditionalGeneration,
        )

        Qwen3OmniMoeThinkerForConditionalGeneration._no_split_modules = [
            "Qwen3OmniMoeThinkerTextDecoderLayer",
            "Qwen3OmniMoeAudioEncoderLayer",
            "Qwen3OmniMoeVisionBlock",
            "Qwen3OmniMoeAudioEncoder",
            "Qwen3OmniMoeVisionEncoder",
        ]
        processor = Qwen3OmniMoeProcessor.from_pretrained(model_cfg["base_path"])
        base = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
            model_cfg["base_path"], **common
        )
        resolved_policy = resolve_policy_checkpoint(config, policy_checkpoint)
        if mode == "adapter" and reference_precompute(config):
            assert resolved_policy is not None
            model = attach_base_reference_policy(
                base, None, resolved_policy, trainable=for_training
            )
        elif mode == "adapter":
            assert resolved_policy is not None
            model = attach_qwen3_adapters(
                base,
                model_cfg["sft_checkpoint"],
                resolved_policy,
                trainable=for_training,
            )
        else:
            torch.manual_seed(int(config.get("seed", 1337)))
            model = attach_qwen3_base_policy(
                base,
                make_lora_config(config),
                resolved_policy,
                trainable=for_training,
            )
        configure_grpo_adapters(model, config)
    elif family == "qwen2_5_omni":
        if mode != "base":
            raise ValueError("Qwen2.5 GRPO supports only model.reference_mode=base")
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        if Path(model_cfg["base_path"]).resolve() != Path(
            model_cfg["sft_checkpoint"]
        ).resolve():
            raise ValueError(
                "Qwen2.5 GRPO requires base_path and sft_checkpoint to name the same full SFT checkpoint"
            )
        processor = Qwen2_5OmniProcessor.from_pretrained(model_cfg["sft_checkpoint"])
        base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_cfg["sft_checkpoint"], **common
        )
        resolved_policy = resolve_policy_checkpoint(config, policy_checkpoint)
        torch.manual_seed(int(config.get("seed", 1337)))
        model = attach_qwen25_policy(
            base,
            make_lora_config(config),
            resolved_policy,
            trainable=for_training,
        )
        configure_grpo_adapters(model, config)
    else:
        raise ValueError(f"unsupported model family: {family}")

    if for_training:
        model.config.use_cache = False
        if bool(config["train"].get("gradient_checkpointing", True)):
            # ZeRO-3 temporarily replaces unavailable parameters with empty tensors.
            # PyTorch's non-reentrant checkpoint implementation records those parameter
            # tensors and then rejects their sharded metadata during recomputation.
            # Reentrant checkpointing is compatible with ZeRO-3's gather/release hooks.
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": True}
            )
            # The base model is frozen during LoRA training.  Reentrant checkpointing
            # therefore needs the embedding output to require gradients so adapter
            # gradients are retained through checkpointed transformer blocks.
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
    identity = policy_identity(config, policy_checkpoint)
    return OmniPolicyRuntime(
        model,
        processor,
        family,
        identity,
        reference_policy_mode="precomputed" if reference_precompute(config) else mode,
    )


def _is_policy_parameter(name: str, parameter: Any) -> bool:
    return bool(parameter.requires_grad) and (
        f".{POLICY_ADAPTER}." in name or name.endswith(f".{POLICY_ADAPTER}")
    )


def save_policy_adapter(
    accelerator: Any,
    model: Any,
    output_dir: str | Path,
    *,
    verify_reload: bool = False,
) -> dict[str, Any] | None:
    """Gather only ZeRO-sharded trainable LoRA tensors and save the policy adapter."""

    import torch
    from peft.utils import get_peft_model_state_dict

    unwrapped = accelerator.unwrap_model(model)
    unwrapped.set_adapter(POLICY_ADAPTER)
    raw_state: dict[str, Any] = {}
    policy_parameters = [
        (name, parameter)
        for name, parameter in unwrapped.named_parameters()
        if _is_policy_parameter(name, parameter)
    ]
    if policy_parameters and any(hasattr(parameter, "ds_id") for _, parameter in policy_parameters):
        import deepspeed

        with deepspeed.zero.GatheredParameters(
            [parameter for _, parameter in policy_parameters], modifier_rank=0
        ):
            if accelerator.is_main_process:
                raw_state = {
                    name: parameter.detach().to("cpu").clone()
                    for name, parameter in policy_parameters
                }
    elif accelerator.is_main_process:
        raw_state = {
            name: parameter.detach().to("cpu").clone()
            for name, parameter in policy_parameters
        }

    saved_state: dict[str, Any] | None = None
    destination = Path(output_dir)
    if accelerator.is_main_process:
        destination.mkdir(parents=True, exist_ok=True)
        saved_state = get_peft_model_state_dict(
            unwrapped,
            state_dict=raw_state,
            adapter_name=POLICY_ADAPTER,
        )
        if not saved_state:
            raise RuntimeError("no trainable policy adapter tensors were gathered")
        unwrapped.save_pretrained(
            str(destination),
            # save_pretrained performs its own adapter-name filtering.  It needs the original
            # PEFT parameter names (including ".default."), not the already-normalized keys.
            state_dict=raw_state,
            selected_adapters=[POLICY_ADAPTER],
            safe_serialization=True,
        )
        if verify_reload:
            verify_saved_adapter_state(destination, saved_state)
    accelerator.wait_for_everyone()
    return saved_state


def verify_saved_adapter_state(
    adapter_dir: str | Path, expected_state: Mapping[str, Any]
) -> None:
    """Reload serialized adapter tensors from disk and compare them exactly."""

    import torch
    from peft.utils.save_and_load import load_peft_weights

    loaded = load_peft_weights(str(adapter_dir), device="cpu")
    if set(loaded) != set(expected_state):
        raise AssertionError(
            f"adapter reload keys differ: loaded={sorted(loaded)} expected={sorted(expected_state)}"
        )
    for key, expected in expected_state.items():
        if not torch.equal(loaded[key].cpu(), expected.cpu()):
            raise AssertionError(f"adapter reload changed tensor {key}")


def record_fingerprint(record: Mapping[str, Any]) -> str:
    """Fingerprint one immutable JSONL stage record."""

    return sha256_json(record)
