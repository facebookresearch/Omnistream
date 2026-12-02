# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-3-Nano-Omni student runtime for cross-tokenizer on-policy distillation (OPD).

Student = Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 in INSTRUCT mode
(`enable_thinking=false`, the template pre-fills `<think></think>`) + a plain-Linear PEFT LoRA in the
layout `sft/backbones/nemotron/train_lora.py` writes (attention q/k/v/o, every routed expert's
up/down, the shared expert, Mamba-2 in/out projections; r16 / alpha 32). Teacher =
Qwen3-Omni-30B-A3B-Thinking via `rl/teacher/score_xtok.py` (same as for the Gemma student).

Design (vs `rl/gemma4/student.py`, which samples with HF generate on one GPU):

* Rollouts are sampled by vLLM from a MERGED copy of the policy (`sft/backbones/nemotron/merge_lora.py`), i.e. the
  exact serving stack and request the Nemotron evaluation uses (`eval.models.nemotron.build_request`:
  eval conversation builder, Qwen frame-count rule, native audio-in-video, string content format),
  only with pure sampling (T=1, top_p=1, no top-k) and `logprobs` + `return_token_ids`. Old log-probs
  are vLLM's raw sampling log-probs of the sampled tokens. See `rl/nemotron/rollouts.py`.
* The update teacher-forces the same tokens with HF + PEFT (`rl/nemotron/train.py`). Prompts are
  encoded by the SFT trainer's own data class (`sft.backbones.nemotron.train_lora.NemotronSFTData`, plus
  `sft/backbones/nemotron/explicit_audio.py` for spoken multi-turn rows), which was built and probed to
  be token-identical to vLLM's render of the eval request; every rollout stores the sha256 of vLLM's
  prompt token ids and the update checks it.
* Model loading reuses `sft.backbones.nemotron.train_lora.build_model` (attention settings, RADIO `summary_idxs`
  fix, Mamba-2 Triton path, remote-code compat patch, reentrant gradient checkpointing) and loads the
  policy weights into its `default` LoRA, the frozen SFT adapter as `reference` (exact KL anchor) and,
  when the policy is not the SFT adapter, the frozen cycle-start policy as `initial` (HF old log-probs
  for the PPO ratio, see `rl/nemotron/train.py`).
* Logits are computed for the completion positions only (`logits_to_keep`), never the full sequence.

Usage (library): see `rl/nemotron/rollouts.py`, `rl/nemotron/train.py`, `rl/teacher/score_xtok.py`.
CLI helper for the slurm workers:
    python -m rl.nemotron.student resolve-policy --config CFG --policy P
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from rl.runtime import (
    InvalidPromptError,
    _package_version,
    fingerprint_checkpoint,
    load_yaml,
    policy_identity,
    sha256_json,
)

logger = logging.getLogger(__name__)
FAMILY = "nemotron_omni"
POLICY_ADAPTER = "default"
REFERENCE_ADAPTER = "reference"
INITIAL_ADAPTER = "initial"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
END_OF_TURN = "<|im_end|>"
# Media budget the Nemotron evaluation exports (configs/eval/defaults.yaml) and the SFT trainer uses.
EVAL_MEDIA_ENV = {"FPS": "2", "FPS_MAX_FRAMES": "45", "VIDEO_MAX_PIXELS": "100352", "VIDEO_MIN_PIXELS": "25088"}


# =========================================================================================
# Identity / tokenizer helpers (no torch; also used by the teacher stage)
# =========================================================================================


def resolve_student_policy(config: Mapping[str, Any], policy_checkpoint: str | Path | None) -> Path:
    """Return the policy adapter dir: the explicit checkpoint, else the SFT adapter (cycle 1)."""

    if policy_checkpoint and str(policy_checkpoint) not in {"", "__INITIAL__"}:
        return Path(policy_checkpoint)
    return Path(config["model"]["sft_checkpoint"])


def student_policy_identity(config: Mapping[str, Any], policy_checkpoint: str | Path | None) -> dict[str, Any]:
    """Fingerprint base + reference adapter + policy adapter (same schema as the Qwen/Gemma OPD)."""

    if str(config["model"]["family"]) != FAMILY:
        raise ValueError(f"rl.nemotron.student needs model.family: {FAMILY}")
    return policy_identity(config, resolve_student_policy(config, policy_checkpoint))


def load_student_tokenizer(config: Mapping[str, Any]) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config["model"]["base_path"], trust_remote_code=True)


def special_token_ids(tokenizer: Any) -> set[int]:
    """Ids of every special token (named specials plus added tokens flagged special)."""

    ids = {int(i) for i in tokenizer.all_special_ids}
    for index, token in getattr(tokenizer, "added_tokens_decoder", {}).items():
        if getattr(token, "special", False):
            ids.add(int(index))
    return ids


def answer_mask_and_text_tokens(token_ids: Sequence[int], tokenizer: Any, stop_ids: set[int]) -> tuple[list[bool], list[int], bool]:
    """Return (answer mask, indices of text tokens to align, stopped) for an instruct completion.

    The instruct prompt already ends with `<think></think>`, so a completion is the answer itself.
    If the model nevertheless emits `</think>`, everything up to and including the last one is
    masked (the eval keeps only the text after it); an opened but unclosed `<think>` leaves no
    answer. Special tokens are masked. The final stop token (`<|im_end|>`) is in the mask but not a
    text token (it is paired with the teacher's own `<|im_end|>`).
    """

    ids = [int(t) for t in token_ids]
    special = special_token_ids(tokenizer)
    open_id = int(tokenizer.convert_tokens_to_ids(THINK_OPEN))
    close_id = int(tokenizer.convert_tokens_to_ids(THINK_CLOSE))
    n = len(ids)
    stopped = n > 0 and ids[-1] in stop_ids
    body_end = n - 1 if stopped else n
    start = 0
    if close_id in ids[:body_end]:
        start = max(i for i in range(body_end) if ids[i] == close_id) + 1
    elif open_id in ids[:body_end]:
        return [False] * n, [], stopped
    mask = [False] * n
    text_tokens: list[int] = []
    for index in range(start, body_end):
        if ids[index] in special or ids[index] in (open_id, close_id):
            continue
        mask[index] = True
        text_tokens.append(index)
    if stopped:
        mask[n - 1] = True
    return mask, text_tokens, stopped


def student_tokenizer_fingerprint(config: Mapping[str, Any]) -> str:
    """Content hash of the student tokenizer/chat-template files (part of the xtok teacher identity)."""

    base = Path(config["model"]["base_path"])
    files = [base / name for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]
    return sha256_json({p.name: fingerprint_checkpoint(p)["sha256"] for p in files if p.exists()})


def prompt_ids_sha256(token_ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(t) for t in token_ids]).encode("utf-8")).hexdigest()


# =========================================================================================
# Eval-route prompt construction (shared by rollouts and the update)
# =========================================================================================


def import_trainer(config: Mapping[str, Any]) -> Any:
    """Import the Nemotron SFT trainer (`sft/backbones/nemotron/train_lora.py`) with its explicit-audio extension.

    The evaluation media budget is exported first (the harness reads it at import time) and checked against the
    config's `student.fps` / `student.max_frames`.
    """

    student = config.get("student", {})
    for key, value in EVAL_MEDIA_ENV.items():
        if os.environ.get(key, value) != value:
            raise RuntimeError(f"{key}={os.environ[key]} differs from the Nemotron evaluation ({value})")
        os.environ.setdefault(key, value)
    tnl = importlib.import_module("sft.backbones.nemotron.train_lora")
    if not getattr(tnl, "_opd_explicit_audio_installed", False):
        importlib.import_module("sft.backbones.nemotron.explicit_audio").install(tnl)
        tnl._opd_explicit_audio_installed = True
    want = (float(student.get("fps", 2.0)), int(student.get("max_frames", 45)))
    have = (float(tnl.eval_omni_task.DEFAULT_FPS), int(tnl.eval_omni_task.DEFAULT_MAX_FRAMES))
    if want != have:
        raise RuntimeError(f"eval.harness media budget {have} != config student fps/max_frames {want}")
    return tnl


def rollout_row(prompt: Mapping[str, Any]) -> dict[str, Any]:
    """Prompt row + an empty final assistant turn (the eval builder drops exactly that turn).

    `build_inference_conversation` drops the LAST assistant turn as the held-out reference; a rollout
    prompt ends on a user turn, so without the dummy it would drop real dialogue history.
    """

    if not prompt.get("messages") or prompt["messages"][-1]["role"] != "user":
        raise InvalidPromptError("rollout prompt must end with a user turn")
    if len(prompt.get("videos") or []) > 1:
        raise InvalidPromptError("more than one video (the trainer encodes one video per row)")
    row = dict(prompt)
    row["messages"] = list(prompt["messages"]) + [{"role": "assistant", "content": ""}]
    return row


def build_eval_messages(tnl: Any, prompt: Mapping[str, Any], wav_cache: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """OpenAI chat messages + media info exactly as `eval.models.nemotron.generate_nemotron_turn` builds them."""

    try:
        conversation = tnl.eval_omni_task.build_inference_conversation(rollout_row(prompt))
        return tnl.nb.build_request(
            None, conversation, True, default_fps=tnl.eval_omni_task.DEFAULT_FPS,
            default_max_frames=tnl.eval_omni_task.DEFAULT_MAX_FRAMES, aiv_mode="native", wav_cache=wav_cache,
        )
    except InvalidPromptError:
        raise
    except (StopIteration, ValueError, OSError, KeyError) as error:
        raise InvalidPromptError(f"nemotron request build failed ({type(error).__name__}): {error}") from error


def sampling_body(config: Mapping[str, Any], messages: list[dict[str, Any]], info: Mapping[str, Any], *, candidates: int, seed: int) -> dict[str, Any]:
    """Chat-completions body: the evaluation's instruct request with OPD sampling + token log-probs."""

    rollout = config["rollout"]
    top_k = int(rollout.get("top_k") or 0)
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": int(rollout["max_new_tokens"]),
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": float(rollout["temperature"]),
        "top_p": float(rollout["top_p"]),
        "top_k": top_k if top_k > 0 else -1,
        "repetition_penalty": 1.0,
        "n": int(candidates),
        "seed": int(seed),
        "logprobs": True,
        "top_logprobs": 0,
        "return_token_ids": True,
    }
    frames = [v["frames"] for v in info["videos"] if v["frames"]]
    if info["videos"]:
        body["media_io_kwargs"] = {"video": {"fps": -1, **({"num_frames": int(min(frames))} if frames else {})}}
    if info["aiv"] == "native":
        body["mm_processor_kwargs"] = {"use_audio_in_video": True}
    return body


class PromptEncoder:
    """Prompt-only HF inputs through the SFT trainer's data class (eval/vLLM-identical tokens).

    Native audio-in-video rows get vLLM's audio layout: the trainer lets the HF processor size the
    clip's audio block, which for some clip lengths is one `<so_embedding>` shorter than vLLM's
    `ParakeetExtractor.audio_token_count` (e.g. 1,440,768 samples -> HF 1126 vs vLLM 1127). The block is
    resized to vLLM's count, the mel features come from vLLM's extractor and `completion_log_probs` fills
    the block with the encoder's valid frames
    (`_process_audio_input` layout), so the prompt ids hash-match vLLM's.

    Example:
        encoder = PromptEncoder(tnl, processor, max_length=16384)
        enc = encoder.encode(prompt)   # input_ids (1, P), pixel_values_videos / sound_features / sound_mask
    """

    def __init__(self, tnl: Any, processor: Any, max_length: int) -> None:
        self.data = tnl.NemotronSFTData([], processor, max_length)
        tokenizer = processor.tokenizer
        self.end_id = int(tokenizer.convert_tokens_to_ids(END_OF_TURN))
        self.audio_start_id = int(tokenizer.convert_tokens_to_ids("<so_start>"))
        self.audio_end_id = int(tokenizer.convert_tokens_to_ids("<so_end>"))
        self.audio_ctx_id = int(tokenizer.convert_tokens_to_ids("<so_embedding>"))

    def encode(self, prompt: Mapping[str, Any]) -> dict[str, Any]:
        """Encode `prompt` + empty target; the trailing `<|im_end|>` target token is dropped."""

        row = rollout_row(prompt)
        self.data.rows = [row]
        try:
            item = self.data[0]
        except (AssertionError, OSError, RuntimeError, ValueError, StopIteration) as error:
            raise InvalidPromptError(f"nemotron prompt encoding failed ({type(error).__name__}): {error}") from error
        if item is None:
            raise InvalidPromptError("trainer dropped the prompt (too long or missing audio track)")
        ids = item["input_ids"]
        if int(ids[-1]) != self.end_id:
            raise RuntimeError("encoded prompt does not end with the empty target's <|im_end|>")
        enc = {"input_ids": ids[:-1].unsqueeze(0)}
        for key in ("pixel_values_videos", "sound_features", "sound_mask"):
            if item.get(key) is not None:
                enc[key] = item[key]
        if enc.get("pixel_values_videos") is not None and enc.get("sound_features") is not None:
            enc = self._vllm_audio_layout(enc, str(self.data.prompt_and_media(row)["video"]["path"]))
        return enc

    def _vllm_audio_layout(self, enc: dict[str, Any], clip: str) -> dict[str, Any]:
        import torch

        nea = sys.modules["sft.backbones.nemotron.explicit_audio"]  # imported by `import_trainer`
        extractor = self.data._vllm_audio()[0]
        wave = nea.load_wav_like_vllm(clip)
        n_audio = int(extractor.audio_token_count(len(wave)))
        ids = enc["input_ids"][0].tolist()
        if ids.count(self.audio_start_id) != 1:
            raise InvalidPromptError(f"expected one audio block, found {ids.count(self.audio_start_id)}")
        start = ids.index(self.audio_start_id)
        stop = start + 1
        while stop < len(ids) and ids[stop] == self.audio_ctx_id:
            stop += 1
        if stop >= len(ids) or ids[stop] != self.audio_end_id:
            raise RuntimeError("audio block is not <so_start> <so_embedding>* <so_end>")
        ids = ids[: start + 1] + [self.audio_ctx_id] * n_audio + ids[stop:]
        with torch._dynamo.config.patch(disable=True):
            feats = extractor([wave])
        enc["input_ids"] = torch.tensor([ids], dtype=enc["input_ids"].dtype)
        enc["sound_features"] = feats["input_audio_features"]
        enc["sound_mask"] = feats["feature_attention_mask"]
        enc["vllm_audio_tokens"] = n_audio
        enc["vllm_audio_offset"] = start + 1
        return enc


# =========================================================================================
# HF student (update stage)
# =========================================================================================


def _check_adapter_config(path: Path, config: Mapping[str, Any], tnl: Any) -> None:
    adapter = json.loads((path / "adapter_config.json").read_text())
    lora = config["train"]["lora"]
    want_targets = tnl.lora_regex(list(lora["targets"]))
    if int(adapter["r"]) != int(lora["rank"]) or int(adapter["lora_alpha"]) != int(lora["alpha"]):
        raise ValueError(f"{path}: r/alpha {adapter['r']}/{adapter['lora_alpha']} != config {lora['rank']}/{lora['alpha']}")
    if adapter["target_modules"] != want_targets:
        raise ValueError(f"{path}: target_modules {adapter['target_modules']!r} != {want_targets!r}")
    if adapter.get("use_dora") or adapter.get("use_rslora") or adapter.get("modules_to_save"):
        raise ValueError(f"{path}: unsupported adapter options")


def _load_adapter_weights(model: Any, path: Path, adapter_name: str) -> int:
    """Load `path`'s adapter tensors into the existing adapter `adapter_name`; return the count."""

    import torch
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(str(path / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, weights, adapter_name=adapter_name)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise ValueError(f"{path}: {len(unexpected)} unexpected adapter keys, e.g. {unexpected[:3]}")
    # Every adapter tensor must have landed: compare against the live parameters of this adapter.
    live = {n: p for n, p in model.named_parameters() if f".{adapter_name}." in n and "lora_" in n}
    if len(live) != len(weights):
        raise ValueError(f"{path}: {len(weights)} tensors in file vs {len(live)} live {adapter_name} LoRA tensors")
    sample = next(iter(weights))
    live_name = sample.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight").replace(
        ".lora_B.weight", f".lora_B.{adapter_name}.weight"
    )
    if not torch.equal(live[live_name].detach().cpu().to(weights[sample].dtype), weights[sample]):
        raise AssertionError(f"{path}: adapter tensor {sample} did not load")
    return len(weights)


def load_student(
    config: Mapping[str, Any],
    policy_checkpoint: str | Path | None,
    *,
    device_map: Any,
    trainable: bool,
    with_reference: bool,
    with_initial: bool = False,
) -> tuple[Any, Any, Any]:
    """Load Nemotron-Omni + policy LoRA (`default`) [+ frozen SFT `reference`] [+ frozen `initial`].

    Returns (peft_model, processor, tnl). Adapters are plain PEFT LoRA in fp32 (PEFT's autocast);
    only `default` is trainable (when `trainable`).
    """

    from transformers import AutoProcessor

    tnl = import_trainer(config)
    model_cfg = config["model"]
    lora = config["train"]["lora"]
    policy = resolve_student_policy(config, policy_checkpoint)
    sft = Path(model_cfg["sft_checkpoint"])
    for path in {policy, sft}:
        _check_adapter_config(path, config, tnl)
    args = SimpleNamespace(
        model=str(model_cfg["base_path"]), lora_rank=int(lora["rank"]), lora_alpha=int(lora["alpha"]),
        targets=",".join(lora["targets"]),
    )
    model, info = tnl.build_model(args, device_map=device_map)
    tnl.check_loaded_weights(model, str(model_cfg["base_path"]))
    counts = {POLICY_ADAPTER: _load_adapter_weights(model, policy, POLICY_ADAPTER)}
    extra = []
    if with_reference:
        extra.append((REFERENCE_ADAPTER, sft))
    if with_initial:
        extra.append((INITIAL_ADAPTER, policy))
    for name, path in extra:
        model.add_adapter(name, copy.deepcopy(model.peft_config[POLICY_ADAPTER]))
        counts[name] = _load_adapter_weights(model, path, name)
    model.set_adapter(POLICY_ADAPTER)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(bool(trainable and f".{POLICY_ADAPTER}." in name and "lora_" in name))
    processor = AutoProcessor.from_pretrained(str(model_cfg["base_path"]), trust_remote_code=True)
    logger.info("loaded Nemotron student policy=%s adapters=%s build=%s", policy, counts, info)
    model.eval()
    return model, processor, tnl


def set_active_adapter(model: Any, name: str) -> None:
    """Activate adapter `name` without changing which parameters are trainable.

    PEFT's `set_adapter` marks the activated adapter trainable; only `default` may be.
    """

    model.set_adapter(name)
    for param_name, parameter in model.named_parameters():
        if "lora_" in param_name and f".{POLICY_ADAPTER}." not in param_name:
            parameter.requires_grad_(False)


def input_device(model: Any) -> Any:
    return model.get_base_model().language_model.get_input_embeddings().weight.device


def completion_log_probs(model: Any, tnl: Any, enc: Mapping[str, Any], completion_ids: Any) -> Any:
    """Teacher-forced log-probs (1, n) of `completion_ids` after the encoded prompt.

    Same embedding path as `sft.backbones.nemotron.train_lora.SFTWrapper` (frozen towers scattered into the
    placeholder rows under no_grad); logits only for the n completion positions.
    """

    import torch

    base = model.get_base_model()
    lm = base.language_model
    embed = lm.get_input_embeddings()
    device = embed.weight.device
    completion = completion_ids.to(device=device, dtype=torch.long)
    ids = torch.cat([enc["input_ids"].to(device=device, dtype=torch.long), completion], dim=1)
    n = int(completion.shape[1])
    with torch.no_grad():
        flat = embed(ids).reshape(ids.shape[1], -1)
        if enc.get("vllm_audio_tokens") is None:
            flat = tnl.scatter_media(
                base, flat, ids.reshape(-1), enc.get("pixel_values_videos"), enc.get("sound_features"), enc.get("sound_mask")
            )
        else:
            # Video via the trainer path; the clip's audio block as vLLM's `_process_audio_input` fills it.
            flat = tnl.scatter_media(base, flat, ids.reshape(-1), enc["pixel_values_videos"], None, None)
            mask = enc["sound_mask"].to(flat.device)
            sound = base.extract_sound_feature(enc["sound_features"].to(device=flat.device, dtype=torch.bfloat16), mask)
            valid = base.sound_encoder.encoder._get_subsampling_output_length(mask.sum(dim=1)).tolist()
            frames = torch.cat([sound[c, : int(v)] for c, v in enumerate(valid)], dim=0).reshape(-1, flat.shape[-1])
            if frames.shape[0] != int(enc["vllm_audio_tokens"]):
                raise RuntimeError(f"{frames.shape[0]} audio encoder frames vs {enc['vllm_audio_tokens']} audio tokens")
            offset = int(enc["vllm_audio_offset"])
            if not bool((ids[0, offset : offset + frames.shape[0]] == base.sound_context_token_id).all()):
                raise RuntimeError("vLLM audio block positions do not hold <so_embedding>")
            flat[offset : offset + frames.shape[0]] = frames.to(device=flat.device, dtype=flat.dtype)
    embeds = flat.reshape(1, ids.shape[1], -1).to(embed.weight.dtype).detach()
    if torch.is_grad_enabled():
        embeds.requires_grad_(True)  # reentrant gradient checkpointing needs an input that requires grad
    logits = lm(inputs_embeds=embeds, logits_to_keep=n + 1, use_cache=False).logits[:, :-1].float()
    target = completion.to(logits.device)
    return torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)


def student_context_identity(config: Mapping[str, Any], policy: Mapping[str, Any], tnl: Any, served: Mapping[str, Any]) -> dict[str, Any]:
    """Identify policy, served weights and every setting that changes prompts or old log-probs."""

    files = {
        "nemotron_backend": tnl.nb.__file__,
        "eval_omni_task": tnl.eval_omni_task.__file__,
        "train_nemotron_lora": tnl.__file__,
    }
    identity = {
        "schema": "nemotron_opd_rollout_context_v1",
        "policy_fingerprint": policy["fingerprint"],
        "model_family": FAMILY,
        "served_weights": dict(served),
        "student": copy.deepcopy(dict(config.get("student", {}))),
        "code_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in files.items()},
        "media_env": {k: os.environ.get(k) for k in (*EVAL_MEDIA_ENV, "USE_AUDIO_IN_VIDEO")},
        "package_versions": {p: _package_version(p) for p in ("vllm", "torch", "transformers")},
    }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def main() -> None:
    parser = argparse.ArgumentParser(description="helpers for the Nemotron OPD slurm workers")
    sub = parser.add_subparsers(dest="cmd", required=True)
    resolve = sub.add_parser("resolve-policy", help="print the resolved policy adapter dir")
    resolve.add_argument("--config", required=True)
    resolve.add_argument("--policy", default="__INITIAL__")
    merged = sub.add_parser("initial-merged", help="print student.initial_merged_dir ('' if unset)")
    merged.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.cmd == "resolve-policy":
        print(resolve_student_policy(config, args.policy))
    else:
        print(config.get("student", {}).get("initial_merged_dir", "") or "")


if __name__ == "__main__":
    main()
