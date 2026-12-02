# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Gemma-4 student runtime for cross-tokenizer on-policy distillation (OPD).

Student = Gemma-4-E4B-it + a plain-Linear PEFT LoRA (the Gemma VSFT adapter in cycle 1); teacher =
Qwen3-Omni-30B-A3B-Thinking (`rl/teacher/score_xtok.py`).

Every student input goes through the Gemma EVAL route so rollouts, the update's teacher-forced
log-probs and the benchmark evals see identical tokens: `eval.harness.build_inference_conversation`
(on the prompt plus a dummy final assistant turn, so only that dummy is dropped), then
`expand_explicit_audio` (clip audio extracted to <= 30 s WAV blocks), `clamp_num_frames` and the
processor's own chat template. The frame budget (`student.max_frames`, 45 = task-eval
FPS_MAX_FRAMES and the SFT trainer's) and any OOM fallback (halved frames, then an audio tail cap,
same rule as the eval) are recorded per rollout in `student_media` and replayed by the update.

Candidates are sampled one at a time (batch 1): no tiling of media tensors, so the Qwen
`num_return_sequences` patch-scrambling failure mode cannot occur. Old log-probs are the unwarped
generate logits (Gemma final-logit softcapping included); a teacher-forced forward reproduces them
to ~0.005 nats mean.

Usage (library): see `rl/gemma4/rollouts.py` (rollout stage) and `rl/gemma4/train.py` (update stage).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import logging
from pathlib import Path
from typing import Any, Mapping

from rl.runtime import InvalidPromptError, _package_version, fingerprint_checkpoint, policy_identity, sha256_json

logger = logging.getLogger(__name__)
POLICY_ADAPTER = "default"
REFERENCE_ADAPTER = "reference"
# Gemma-4 thought-channel delimiters; the eval prompt never opens one, but mask it if sampled.
CHANNEL_OPEN = "<|channel>"
CHANNEL_CLOSE = "<channel|>"


def import_eval_route(config: Mapping[str, Any]) -> Any:
    """Import the evaluation harness (`eval/harness.py`) and apply its decord video backend patch.

    Imported lazily (not at module level) so the teacher stage, which only needs the tokenizer helpers of this
    module, does not load the harness. `config` is accepted for the callers' signature.
    """

    del config
    module = importlib.import_module("eval.harness")
    module._ensure_decord_video_backend()
    return module


def resolve_student_policy(config: Mapping[str, Any], policy_checkpoint: str | Path | None) -> Path:
    """Return the policy adapter dir: the explicit checkpoint, else the SFT adapter (cycle 1)."""

    if policy_checkpoint and str(policy_checkpoint) not in {"", "__INITIAL__"}:
        return Path(policy_checkpoint)
    return Path(config["model"]["sft_checkpoint"])


def student_policy_identity(config: Mapping[str, Any], policy_checkpoint: str | Path | None) -> dict[str, Any]:
    """Fingerprint base + reference adapter + policy adapter (same schema as the Qwen OPD)."""

    if str(config["model"]["family"]) != "gemma4":
        raise ValueError("rl.gemma4.student needs model.family: gemma4")
    return policy_identity(config, resolve_student_policy(config, policy_checkpoint))


def student_context_identity(config: Mapping[str, Any], policy: Mapping[str, Any], eval_module: Any) -> dict[str, Any]:
    """Identify policy + every setting that changes the student's prompt encoding or old log-probs."""

    identity = {
        "schema": "gemma_opd_rollout_context_v1",
        "policy_fingerprint": policy["fingerprint"],
        "model_family": "gemma4",
        "attn_implementation": config["model"].get("attn_implementation", "sdpa"),
        "student": copy.deepcopy(dict(config.get("student", {}))),
        "eval_module_sha256": hashlib.sha256(Path(eval_module.__file__).read_bytes()).hexdigest(),
        "audio_block_max_s": float(eval_module.AUDIO_BLOCK_MAX_S),
        "explicit_audio_max_s": float(eval_module.EXPLICIT_AUDIO_MAX_S),
        "package_versions": {p: _package_version(p) for p in ("torch", "transformers", "peft", "decord")},
    }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def student_conversation(eval_module: Any, prompt: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Eval-route structured conversation for a hidden-target rollout prompt (ends on a user turn)."""

    if prompt["messages"][-1]["role"] == "assistant":
        raise InvalidPromptError("rollout prompt ends with an assistant turn")
    sample = dict(prompt)
    sample["messages"] = list(prompt["messages"]) + [{"role": "assistant", "content": "__dropped__"}]
    return eval_module.build_inference_conversation(sample)


def encode_student_prompt(
    eval_module: Any, processor: Any, prompt: Mapping[str, Any], *, num_frames: int, audio_max_s: float | None
) -> tuple[dict[str, Any], int]:
    """Encode one prompt exactly like `generate_explicit_audio_conversation`; return inputs, frames."""

    try:
        conversation = eval_module.expand_explicit_audio(student_conversation(eval_module, prompt), audio_max_s=audio_max_s)
        frames = eval_module.clamp_num_frames(processor, conversation, int(num_frames))
        inputs = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        )
    except InvalidPromptError:
        raise
    except (AssertionError, OSError, RuntimeError, ValueError, StopIteration) as error:
        raise InvalidPromptError(f"gemma prompt encoding failed ({type(error).__name__}): {error}") from error
    return dict(inputs), int(frames)


def to_device(inputs: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """Move tensors to `device` without dtype casts (the eval route does the same)."""

    return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in inputs.items()}


def extend_with_completion(inputs: Mapping[str, Any], completion_ids: Any) -> dict[str, Any]:
    """Append completion ids; extend every per-token (1, P) tensor (attention 1, type ids 0 = text)."""

    import torch

    prompt_length = int(inputs["input_ids"].shape[1])
    completion = completion_ids.to(device=inputs["input_ids"].device, dtype=inputs["input_ids"].dtype)
    extended: dict[str, Any] = {}
    for key, value in inputs.items():
        if key == "input_ids":
            extended[key] = torch.cat([value, completion], dim=1)
        elif torch.is_tensor(value) and value.dim() == 2 and value.shape == (1, prompt_length):
            fill = torch.ones if key == "attention_mask" else torch.zeros
            extended[key] = torch.cat([value, fill((1, completion.shape[1]), dtype=value.dtype, device=value.device)], 1)
        else:
            extended[key] = value
    return extended


def completion_log_probs(model: Any, inputs: Mapping[str, Any], completion_ids: Any) -> Any:
    """Teacher-forced log-probs (1, n) of `completion_ids` after the encoded prompt."""

    import torch

    n = int(completion_ids.shape[1])
    full = extend_with_completion(inputs, completion_ids)
    logits = model(**full, logits_to_keep=n + 1, use_cache=False).logits[:, :-1].float()
    target = completion_ids.to(device=logits.device, dtype=torch.long)
    return torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


def _check_lora(model: Any, config: Mapping[str, Any]) -> None:
    requested = config["train"]["lora"]
    for name, adapter_config in model.peft_config.items():
        if int(adapter_config.r) != int(requested["rank"]) or int(adapter_config.lora_alpha) != int(requested["alpha"]):
            raise ValueError(f"adapter {name} r/alpha {adapter_config.r}/{adapter_config.lora_alpha} != config")
        targets = adapter_config.target_modules
        wanted = requested["target_modules"]
        if (targets if isinstance(targets, str) else sorted(targets)) != (wanted if isinstance(wanted, str) else sorted(wanted)):
            raise ValueError(f"adapter {name} target_modules {targets!r} != config {wanted!r}")
        adapter_config.lora_dropout = float(requested.get("dropout", 0.0))


def _disable_lora_dropout(model: Any) -> None:
    import torch

    for module in model.modules():
        dropouts = getattr(module, "lora_dropout", None)
        if isinstance(dropouts, torch.nn.ModuleDict):
            for key in list(dropouts.keys()):
                dropouts[key] = torch.nn.Identity()


def load_student(
    config: Mapping[str, Any],
    policy_checkpoint: str | Path | None,
    *,
    device: str,
    trainable: bool,
    with_reference: bool,
) -> tuple[Any, Any]:
    """Load Gemma-4 + policy adapter (`default`), optionally + frozen SFT `reference` adapter."""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    model_cfg = config["model"]
    processor = AutoProcessor.from_pretrained(model_cfg["base_path"])
    if getattr(processor, "chat_template", None) is None:
        raise ValueError("Gemma processor has no chat template; use the -it checkpoint")
    processor.video_processor.do_sample_frames = True
    base = AutoModelForMultimodalLM.from_pretrained(
        model_cfg["base_path"],
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
    )
    policy = resolve_student_policy(config, policy_checkpoint)
    if with_reference:
        model = PeftModel.from_pretrained(
            base, str(model_cfg["sft_checkpoint"]), adapter_name=REFERENCE_ADAPTER, is_trainable=False
        )
        model.load_adapter(str(policy), adapter_name=POLICY_ADAPTER, is_trainable=trainable)
    else:
        model = PeftModel.from_pretrained(base, str(policy), adapter_name=POLICY_ADAPTER, is_trainable=trainable)
    model.set_adapter(POLICY_ADAPTER)
    _check_lora(model, config)
    _disable_lora_dropout(model)
    n_lora = sum(1 for name, _ in model.named_parameters() if f".{POLICY_ADAPTER}." in name and "lora" in name)
    if n_lora == 0:
        raise ValueError(f"no LoRA tensors after loading {policy}")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and f".{POLICY_ADAPTER}." not in name:
            raise AssertionError(f"non-policy parameter is trainable: {name}")
    logger.info("loaded Gemma student policy=%s (%d lora tensors) reference=%s", policy, n_lora, with_reference)
    model.eval()
    return model, processor


def answer_mask_and_text_tokens(token_ids: list[int], tokenizer: Any, stop_ids: set[int]) -> tuple[list[bool], list[int], bool]:
    """Return (answer mask, indices of text tokens to align, stopped).

    The final stop token (if any) is in the mask but not a text token (it is paired with the
    teacher's end-of-turn). Thought-channel spans and any other special token are masked out.
    """

    special = set(int(i) for i in tokenizer.all_special_ids)
    open_id = tokenizer.convert_tokens_to_ids(CHANNEL_OPEN)
    close_id = tokenizer.convert_tokens_to_ids(CHANNEL_CLOSE)
    n = len(token_ids)
    stopped = n > 0 and int(token_ids[-1]) in stop_ids
    body_end = n - 1 if stopped else n
    start = 0
    if close_id in token_ids[:body_end]:
        start = max(i for i in range(body_end) if token_ids[i] == close_id) + 1
    elif open_id in token_ids[:body_end]:
        return [False] * n, [], stopped
    mask = [False] * n
    text_tokens: list[int] = []
    for index in range(start, body_end):
        if int(token_ids[index]) in special:
            continue
        mask[index] = True
        text_tokens.append(index)
    if stopped:
        mask[n - 1] = True
    return mask, text_tokens, stopped


def generate_group(
    model: Any,
    processor: Any,
    eval_module: Any,
    prompt: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    candidate_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample `candidate_count` completions (batch 1 each) with unwarped old-policy log-probs.

    OOM fallback mirrors the eval: halve frames down to `student.min_frames`, then keep only the
    last 240 s (halving, floor 30 s) of audio; the final setting applies to all candidates and is
    returned as `student_media`.
    """

    import torch

    student = config.get("student", {})
    rollout = config["rollout"]
    want = int(student.get("max_frames", 45))
    min_frames = int(student.get("min_frames", 8))
    audio_cap: float | None = None
    stop_ids = model.generation_config.eos_token_id
    stop_ids = [int(stop_ids)] if isinstance(stop_ids, int) else [int(i) for i in stop_ids]
    max_length = int(student.get("max_sequence_length", 16384))
    while True:
        inputs, frames = encode_student_prompt(eval_module, processor, prompt, num_frames=want, audio_max_s=audio_cap)
        prompt_length = int(inputs["input_ids"].shape[1])
        if prompt_length + int(rollout["max_new_tokens"]) > max_length:
            raise InvalidPromptError(f"prompt length {prompt_length} exceeds student max_sequence_length {max_length}")
        moved = to_device(inputs, model.device)
        try:
            results = []
            for candidate in range(candidate_count):
                torch.manual_seed(seed + candidate)
                torch.cuda.manual_seed_all(seed + candidate)
                kwargs: dict[str, Any] = {
                    "do_sample": True,
                    "temperature": float(rollout["temperature"]),
                    "top_p": float(rollout["top_p"]),
                    "top_k": int(rollout.get("top_k") or 0),
                    "max_new_tokens": int(rollout["max_new_tokens"]),
                    "output_logits": True,
                    "return_dict_in_generate": True,
                    "eos_token_id": stop_ids,
                    "pad_token_id": processor.tokenizer.pad_token_id or 0,
                }
                with torch.no_grad():
                    generated = model.generate(**moved, **kwargs)
                step_logits = torch.stack(generated.logits, dim=1).float()
                sampled = generated.sequences[:, prompt_length : prompt_length + step_logits.shape[1]]
                transition = torch.log_softmax(step_logits, dim=-1).gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                ids: list[int] = []
                log_probs: list[float] = []
                for token, value in zip(sampled[0].tolist(), transition[0].tolist()):
                    ids.append(int(token))
                    log_probs.append(float(value))
                    if int(token) in stop_ids:
                        break
                del generated, step_logits, transition
                results.append(
                    {
                        "candidate_id": candidate,
                        "completion_text": processor.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                        "completion_token_ids": ids,
                        "old_token_logprobs": log_probs,
                    }
                )
            media = {"num_frames": want, "frames_used": frames, "audio_max_s": audio_cap, "prompt_tokens": prompt_length}
            return results, media
        except torch.OutOfMemoryError:
            moved = inputs = None
            torch.cuda.empty_cache()
            if frames > min_frames:
                want = max(min_frames, frames // 2)
                logger.warning("gemma rollout OOM at %d frames; retrying with %d", frames, want)
                continue
            audio_cap = 240.0 if audio_cap is None else audio_cap / 2
            if audio_cap < 30.0:
                raise InvalidPromptError("OOM even at the minimum frame and audio budget")
            logger.warning("gemma rollout OOM at %d frames; keeping last %gs of audio", frames, audio_cap)


def student_tokenizer_fingerprint(config: Mapping[str, Any]) -> str:
    """Content hash of the student tokenizer/chat-template files (part of the xtok teacher identity)."""

    base = Path(config["model"]["base_path"])
    files = [base / name for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    return sha256_json({p.name: fingerprint_checkpoint(p)["sha256"] for p in files if p.exists()})
