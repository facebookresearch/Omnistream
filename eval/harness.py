#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared evaluation harness: model registry, conversation builder, media handling and the Grader A client.

Both evaluation protocols import this one module:

* the offline campaign protocol (`eval/generate/campaign.py`): QIVD, OmniStream-Bench single-turn and
  multi-turn, AudioMC;
* the streaming protocol (`eval/generate/streaming.py`): EgoConv and OmniMMI.

Contents:

1. `build_model_registry()` maps a registry name to a `ModelSpec` with `load(spec) -> (model, processor)`
   and `generate(model, processor, sample) -> answer`. Each backbone of the paper has a pretrained entry
   and an `*_sft` entry that receives the LoRA adapter passed as `adapter_dir`:
   * `qwen3_omni_30b_instruct` / `qwen3_omni_30b_sft`: Qwen3-Omni-30B-A3B-Instruct thinker (text out),
     audio fused into the video track (`use_audio_in_video`);
   * `gemma_4_e4b_it` / `gemma_4_e4b_it_sft`: Gemma-4-E4B-it, audio passed as explicit content blocks;
   * `nemotron3_nano_omni_vllm`: Nemotron-3-Nano-Omni-30B-A3B served by the job's vLLM servers (this
     process is an HTTP client; a fine-tuned LoRA is merged into the served weights beforehand).
2. `build_inference_conversation()` turns a manifest row (`messages` with `<video>` / `<audio>` tags plus
   `videos` / `audios`) into structured content blocks. The last assistant turn is the held-out reference;
   earlier assistant turns stay as dialogue history. Video blocks carry the per-clip budgets.
3. The explicit-audio path for models without an audio-in-video input (`expand_explicit_audio`,
   `generate_explicit_audio_conversation`).
4. `Judge`, the client of Grader A (`eval.grader.grade_answer`), and `_extract_answer_for_judge`.

Media budgets are read from the environment at import time and attached to every video block, because
`qwen_omni_utils` reads them from the content element, not from the environment: `FPS` (default 2),
`FPS_MAX_FRAMES` (64), `VIDEO_MAX_PIXELS` (100352 = 448x224), `VIDEO_MIN_PIXELS` (25088 = 224x112) and
`USE_AUDIO_IN_VIDEO` (false). The campaign protocol exports FPS=2, FPS_MAX_FRAMES=45, VIDEO_MAX_PIXELS=100352,
VIDEO_MIN_PIXELS=25088 and USE_AUDIO_IN_VIDEO=true (configs/eval/defaults.yaml); the streaming protocol keeps
the defaults and takes per-benchmark budgets from the manifest's `media_config`.

Protocol switch: the two protocols run the same code with one explicit exception,
`generate_explicit_audio_conversation(..., exact_frame_sampling=...)`, which the campaign protocol enables and
the streaming protocol disables (see `eval/models/backends.py`).

Model directories: `QWEN3_OMNI_DIR`, `GEMMA4_IT_DIR` and `NEMOTRON_OMNI_DIR` (default
`${OMNISTREAM_STORAGE}/models/<model name>`). `python -m eval.run` exports the backbone's variable before any
worker starts; `QWEN3_OMNI_DIR` and `NEMOTRON_OMNI_DIR` are read at import time, `GEMMA4_IT_DIR` when the registry is
built.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from eval.grader import grade_answer as _answer_grade_one
from omnistream.paths import setting

logger: logging.Logger = logging.getLogger(__name__)


def _ensure_torchvision_read_video() -> None:
    """Shim `torchvision.io.read_video` (removed in new torchvision) with a decord single-thread reader.

    qwen_omni_utils falls back to `torchvision.io.read_video` when the decord path errors (its
    multi-threaded ffmpeg decoder races under high shard concurrency); without this shim that fallback
    raises AttributeError and yields an empty prediction. Video-only is sufficient (audio is read via
    librosa/audioread elsewhere).
    """
    try:
        import torchvision.io as _tvio

        if hasattr(_tvio, "read_video"):
            return
        import decord
        import torch as _t
    except Exception:
        return

    def _read_video(
        filename, start_pts=0.0, end_pts=None, pts_unit="sec", output_format="THWC", **_
    ):
        vr = decord.VideoReader(filename, num_threads=1)
        fps = float(vr.get_avg_fps()) or 30.0
        n = len(vr)
        s = int((start_pts or 0.0) * fps) if pts_unit == "sec" else int(start_pts or 0)
        e = (
            int(end_pts * fps)
            if (end_pts is not None and pts_unit == "sec")
            else (n - 1)
        )
        s = max(0, min(s, n - 1))
        e = max(s, min(e, n - 1))
        vid = _t.from_numpy(vr.get_batch(list(range(s, e + 1))).asnumpy())  # THWC uint8
        if output_format.upper() == "TCHW":
            vid = vid.permute(0, 3, 1, 2)
        return vid, _t.empty((2, 0)), {"video_fps": fps, "audio_fps": 0}

    _tvio.read_video = _read_video


_ensure_torchvision_read_video()

_ANSWER_MARK = re.compile(r"answer\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def split_qwen_thinking_output(text: str) -> tuple[str, str, bool]:
    """Return `(reasoning, final_answer, closed)` for a completion that may carry a `<think>` trace.

    A trace that opens `<think>` but never closes is treated as truncated and therefore has no scoreable
    final answer. Plain output without think tags is returned unchanged as `('', text.strip(), True)`.
    """
    raw = str(text or "").strip()
    if _THINK_OPEN not in raw:
        if _THINK_CLOSE in raw:
            # The chat template can prefill the opening tag in the prompt, so the completion
            # carries only the closing one.
            reasoning, answer = raw.rsplit(_THINK_CLOSE, 1)
            return reasoning.strip(), answer.strip(), True
        return "", raw, True
    after_open = raw.split(_THINK_OPEN, 1)[1]
    if _THINK_CLOSE not in after_open:
        return after_open.strip(), "", False
    # Split on the LAST close: a trace can reopen reasoning after its first </think> and only then
    # give the answer; splitting on the first close would leak "...</think> Three" into the answer.
    reasoning, answer = after_open.rsplit(_THINK_CLOSE, 1)
    return reasoning.strip(), answer.replace(_THINK_OPEN, "").strip(), True


def _extract_answer_for_judge(pred: str) -> str:
    """Strip any visible reasoning, then return the text after 'ANSWER:' if present, else the answer.

    The QIVD manifest uses a repeat-then-answer prompt ("HEARD: <question>" / "ANSWER: <answer>"); only
    the answer is graded.
    """
    if not pred:
        return ""
    _reasoning, answer, closed = split_qwen_thinking_output(pred)
    if not closed:
        return ""
    m = _ANSWER_MARK.search(answer)
    return m.group(1).strip() if m else answer.strip()


# =========================================================================================
# Defaults (model dirs + media budgets), overridable via the environment.
# =========================================================================================

# Qwen3-Omni-30B-A3B-Instruct (MoE, ~3B active).
QWEN3_OMNI_DIR = os.environ.get("QWEN3_OMNI_DIR") or (
    f"{setting('OMNISTREAM_STORAGE')}/models/Qwen3-Omni-30B-A3B-Instruct"
)

# Per-clip video budgets. `qwen_omni_utils` ignores env vars, so these are set as element keys on each
# video content block (they match the training video settings in configs/backbones/*.yaml).
DEFAULT_FPS = float(os.environ.get("FPS", "2"))
DEFAULT_VIDEO_MAX_PIXELS = int(os.environ.get("VIDEO_MAX_PIXELS", "100352"))  # 448*224
DEFAULT_VIDEO_MIN_PIXELS = int(os.environ.get("VIDEO_MIN_PIXELS", "25088"))  # 224*112
DEFAULT_MAX_FRAMES = int(
    os.environ.get("FPS_MAX_FRAMES", "64")
)  # cap decoded frames per clip

# Whether to fuse the video's own audio track with the frames (M-RoPE interleaving). Must match at
# tokenization AND at generate (the model's get_rope_index uses the same flag).
DEFAULT_USE_AUDIO_IN_VIDEO = os.environ.get("USE_AUDIO_IN_VIDEO", "false").lower() in (
    "1",
    "true",
    "yes",
)

# Generation length cap for the answer (text out, greedy decoding).
DEFAULT_MAX_NEW_TOKENS = 256

# Media placeholder tags in manifest `messages`.
VID_TAG = "<video>"
AUD_TAG = "<audio>"

# Grader A (`eval.grader.grade_answer`, imported above as `_answer_grade_one`) is the single answer grader
# for QIVD and OmniStream-Bench single-turn: it always passes the question, decides declines and yes/no
# polarity deterministically, and treats added grounded detail as correct.


# =========================================================================================
# Media path rewriting (relocated manifests)
# =========================================================================================


def parse_media_path_maps(raw_maps: Iterable[str]) -> list[tuple[str, str]]:
    """Parse ordered `FROM=TO` media path prefix rewrites."""
    maps: list[tuple[str, str]] = []
    for raw in raw_maps:
        source, separator, destination = raw.partition("=")
        if not separator or not source:
            raise ValueError(f"bad --media_path_map {raw!r}; expected FROM=TO")
        maps.append((source.rstrip("/"), destination.rstrip("/")))
    return maps


def rewrite_media_path(path: str, maps: Iterable[tuple[str, str]]) -> str:
    """Apply the first matching media path prefix rewrite."""
    for source, destination in maps:
        if path == source or path.startswith(source + "/"):
            return destination + path[len(source) :]
    return path


def rewrite_sample_media(
    sample: dict[str, Any], maps: Iterable[tuple[str, str]]
) -> dict[str, Any]:
    """Return a sample with rewritten video and audio paths."""
    rewritten = dict(sample)
    rewritten["videos"] = [
        rewrite_media_path(str(path), maps) for path in sample.get("videos") or []
    ]
    rewritten["audios"] = [
        rewrite_media_path(str(path), maps) for path in sample.get("audios") or []
    ]
    rewritten["audio_paths"] = [
        rewrite_media_path(str(path), maps) for path in sample.get("audio_paths") or []
    ]
    if sample.get("video_path"):
        rewritten["video_path"] = rewrite_media_path(str(sample["video_path"]), maps)
    if sample.get("audio_path"):
        rewritten["audio_path"] = rewrite_media_path(str(sample["audio_path"]), maps)
    if sample.get("turns"):
        rewritten_turns = []
        for turn in sample["turns"]:
            rewritten_turn = dict(turn)
            for key in ("video_path", "prepared_video", "audio_path"):
                if turn.get(key):
                    rewritten_turn[key] = rewrite_media_path(str(turn[key]), maps)
            rewritten_turns.append(rewritten_turn)
        rewritten["turns"] = rewritten_turns
    return rewritten


# =========================================================================================
# Model registry
# =========================================================================================


@dataclass
class ModelSpec:
    """Registry entry describing one runnable omni model.

    `load` and `generate` share a uniform interface so the evaluation loops are model-agnostic.

    Example:
        spec = build_model_registry()["qwen3_omni_30b_instruct"]
        model, processor = spec.load(spec)                       # heavy: needs a GPU
        answer = spec.generate(model, processor, eval_sample)    # text-out answer string
    """

    # Registry key / human-readable name.
    name: str

    # Base model directory passed to `from_pretrained` (the served checkpoint for Nemotron).
    model_path: str

    # `load(spec) -> (model, processor)`.
    load: Callable[["ModelSpec"], tuple[Any, Any]] | None = None

    # `generate(model, processor, sample) -> answer_text`.
    generate: Callable[[Any, Any, dict], str] | None = None

    # PEFT LoRA adapter dir (fine-tuned model). Only the `*_sft` entries receive one.
    adapter_dir: str | None = None

    # Note for entries that cannot run.
    todo: str = ""

    # Extra loader knobs (e.g. Gemma frame budget); copied onto the loaded model as
    # `model._explicit_audio_extra`.
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_stub(self) -> bool:
        return self.load is None or self.generate is None


# ---- Qwen3-Omni (thinker, text-out) shared load + generate --------------------------------


def resolve_stop_token_ids(processor: Any) -> list[int]:
    """Return the generation stop-token id list: `<|im_end|>` plus the tokenizer EOS (deduped).

    Qwen3-Omni-Instruct's `generation_config.json` has NO `eos_token_id`, so an unqualified
    `model.generate` never halts at the `<|im_end|>` turn terminator — it degenerates into repeated
    "\\nuser\\n..." up to `max_new_tokens`. Passing these ids as `eos_token_id` fixes that.
    """
    tok = processor.tokenizer
    ids: list[int] = []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        ids.append(im_end)
    if getattr(tok, "eos_token_id", None) is not None and tok.eos_token_id not in ids:
        ids.append(tok.eos_token_id)
    return ids


def _load_peft_adapter(model: Any, adapter_dir: str) -> Any:
    """Load a PEFT LoRA adapter while bypassing two PEFT 0.19.1 / transformers-v5 incompatibilities.

    1. Qwen3-Omni adapter keys already match the injected LoRA modules (after
       `sft/adapters/strip_thinker_prefix.py`). PEFT 0.19.1's transformers-v5 architecture conversion
       crashes on Qwen3's registered `WeightConverter` signature (`distributed_operation` kwarg), so that
       conversion is disabled for this load path instead of rewriting already-correct keys.
    2. PEFT always enters its tensor-parallel state-dict helper when torch.distributed is initialized, and
       that helper imports a class removed in transformers v5 before checking whether any targeted LoRA
       layer is sharded. When no LoRA base layer has a TP plan and device mesh (the q/k/v/o and expert
       adapters here are replicated), the state dict is loaded unchanged; otherwise PEFT's own sharding
       runs. Without torch.distributed (the evaluation workers) the helper is never entered.
    """
    import peft.peft_model as peft_model_module
    import peft.utils.save_and_load as peft_save_and_load
    import peft.utils.transformers_weight_conversion as peft_weight_conversion
    from peft import PeftModel
    from peft.tuners.lora.layer import LoraLayer

    peft_save_and_load.is_transformers_ge_v5 = False
    peft_model_module.set_peft_model_state_dict.__globals__["is_transformers_ge_v5"] = (
        False
    )
    peft_weight_conversion.convert_peft_adapter_state_dict_for_transformers = (
        lambda model, peft_config, adapter_state_dict, adapter_name: adapter_state_dict
    )

    original_tp_sharder = peft_save_and_load._maybe_shard_state_dict_for_tp

    def shard_adapter_if_needed(
        peft_model: Any, state_dict: dict[str, Any], adapter_name: str
    ) -> Any:
        sharded_lora_layers = []
        for name, module in peft_model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            base_layer = module.get_base_layer()
            if (
                getattr(base_layer, "_hf_tp_plan", None) is not None
                and getattr(base_layer, "_hf_device_mesh", None) is not None
            ):
                sharded_lora_layers.append(name)
        if not sharded_lora_layers:
            logger.info(
                "PEFT adapter targets only replicated layers; loading its state dict "
                "unchanged on this TP rank"
            )
            return None
        logger.info(
            "PEFT adapter targets %d tensor-parallel layers; using PEFT TP sharding",
            len(sharded_lora_layers),
        )
        return original_tp_sharder(peft_model, state_dict, adapter_name)

    peft_save_and_load._maybe_shard_state_dict_for_tp = shard_adapter_if_needed
    logger.info("Loading PEFT LoRA adapter from %s", adapter_dir)
    try:
        adapted = PeftModel.from_pretrained(model, adapter_dir)
    finally:
        peft_save_and_load._maybe_shard_state_dict_for_tp = original_tp_sharder
    lora_parameters = [
        name for name, _ in adapted.named_parameters() if "lora" in name.lower()
    ]
    if not lora_parameters:
        raise ValueError(f"no LoRA parameters after loading {adapter_dir}")
    logger.info(
        "loaded PEFT adapter with %d LoRA parameter tensors from %s",
        len(lora_parameters),
        adapter_dir,
    )
    return adapted


def generate_qwen_conversation(
    model: Any,
    processor: Any,
    conversation: list[dict[str, Any]],
    use_aiv: bool,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> str:
    """Run one greedy text-out generation for a Qwen-Omni thinker and return the decoded answer.

    Steps:
      1. Render the structured conversation with `add_generation_prompt=True`.
      2. Extract media via `qwen_omni_utils.process_mm_info` (same `use_audio_in_video` as tokenization)
         and call the processor -> input_ids + media feature tensors, moved to the model device.
      3. Greedy `model.generate(**inputs, max_new_tokens=..., do_sample=False, use_audio_in_video=...)`
         with explicit stop tokens; slice off the prompt and decode the completion.
    """
    import torch
    from qwen_omni_utils import process_mm_info

    _ensure_torchvision_read_video()
    text = processor.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_aiv)
    inputs = processor(
        text=[text],
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_aiv,
    )
    # Move to device; cast FLOATING media tensors (audio `input_features`, video `pixel_values_videos`)
    # to the model dtype. Qwen3-Omni's audio tower conv is strict about dtype (bf16 weights vs float32
    # processor output). Integer tensors (input_ids, *_grid_thw, attention masks) keep their dtype.
    model_dtype = getattr(model, "dtype", None)
    moved: dict[str, Any] = {}
    for key, value in inputs.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif torch.is_floating_point(value) and model_dtype is not None:
            moved[key] = value.to(device=model.device, dtype=model_dtype)
        else:
            moved[key] = value.to(model.device)
    prompt_len = moved["input_ids"].shape[1]
    # Explicit stop tokens: Qwen3-Omni-Instruct has no eos in its generation_config (see
    # `resolve_stop_token_ids`); without this it never halts at `<|im_end|>` and degenerates.
    eos_ids = resolve_stop_token_ids(processor)
    with torch.no_grad():
        out_ids = model.generate(
            **moved,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_audio_in_video=use_aiv,
            eos_token_id=eos_ids,
        )
    return processor.tokenizer.decode(
        out_ids[0][prompt_len:], skip_special_tokens=True
    ).strip()


def _qwen_generate(model: Any, processor: Any, sample: dict) -> str:
    """Answer one manifest row with a Qwen-Omni thinker (system + user; the reference is held out)."""
    use_aiv = bool(sample.get("_use_audio_in_video", DEFAULT_USE_AUDIO_IN_VIDEO))
    return generate_qwen_conversation(
        model, processor, build_inference_conversation(sample), use_aiv
    )


def _qwen3_load(spec: ModelSpec) -> tuple[Any, Any]:
    """Load the Qwen3-Omni MoE THINKER (text-out only) + processor, optionally wrapping a LoRA adapter.

    Qwen3-Omni is a 30B-A3B MoE thinker+talker+code2wav stack. Loading
    `Qwen3OmniMoeThinkerForConditionalGeneration` directly never materializes the talker / code2wav
    weights. `HF_HUB_OFFLINE=1` should be set by the caller.
    """
    import torch  # local import: heavy, GPU-only path
    from transformers import (
        Qwen3OmniMoeProcessor,
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    processor = Qwen3OmniMoeProcessor.from_pretrained(spec.model_path)
    # `device_map="auto"` sharding gotcha: the top-level thinker wrapper's `_no_split_modules` only
    # lists the audio/vision ENCODERS, NOT the text `Qwen3OmniMoeThinkerTextDecoderLayer`. accelerate is
    # therefore free to split a single MoE decoder layer across GPUs, which makes the fused MoE
    # `grouped_mm` kernel crash with "Expected all tensors to be on the same device (mat2 on cuda:0,
    # ... on cuda:1)". `_no_split_modules` is widened to keep each MoE decoder layer (and each media
    # encoder layer) whole on one device before load. A single 80GB A100 holds the ~64GB thinker weights
    # but not the activations of long multi-round inputs, hence the multi-GPU shards.
    Qwen3OmniMoeThinkerForConditionalGeneration._no_split_modules = [
        "Qwen3OmniMoeThinkerTextDecoderLayer",
        "Qwen3OmniMoeAudioEncoderLayer",
        "Qwen3OmniMoeVisionBlock",
        "Qwen3OmniMoeAudioEncoder",
        "Qwen3OmniMoeVisionEncoder",
    ]
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        spec.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",  # sdpa, not flash attention, for A100 parity with training
    )
    if spec.adapter_dir:
        model = _load_peft_adapter(model, spec.adapter_dir)
    model.eval()
    model._explicit_audio_extra = dict(spec.extra or {})
    return model, processor


def _make_qwen3_spec(
    name: str, model_path: str, adapter_dir: str | None = None
) -> ModelSpec:
    """Build a runnable Qwen3-Omni-Instruct thinker registry entry (base or LoRA-adapted)."""
    return ModelSpec(
        name=name,
        model_path=model_path,
        load=_qwen3_load,
        generate=_qwen_generate,
        adapter_dir=adapter_dir,
    )


# ---- Models with no `use_audio_in_video`: audio must be its own content block ------------
#
# Qwen fuses a clip's audio into the video track inside the processor (`use_audio_in_video=True`).
# Gemma-4 has no such flag -- its conformer audio tower takes a standalone audio input -- so the
# clip is handed over twice: once as video, once as an ffmpeg-extracted wav.


def _ensure_decord_video_backend() -> None:
    """Force the HF video processor onto decord.

    The evaluation environment has no torchcodec and `torchvision.io.read_video` is gone, so the default
    fetch path raises. decord also reports the real fps, which keeps the mm:ss frame timestamps correct
    instead of silently falling back to 24.
    """
    import transformers.video_processing_utils as _vpu
    from transformers.video_utils import load_video as _load_video

    if getattr(_vpu.BaseVideoProcessor, "_decord_patched", False):
        return

    def _fetch(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(
                zip(
                    *[
                        self.fetch_videos(x, sample_indices_fn=sample_indices_fn)
                        for x in video_url_or_urls
                    ]
                )
            )
        fn = sample_indices_fn
        if fn is not None:
            # HF's sampler can emit index == total_num_frames (off-by-one on some clips:
            # "Out of bound indices: [185]"); clip to the last decodable frame. Gemma path only.
            def fn(metadata, _inner=sample_indices_fn, **kwargs):
                import numpy as _np

                idx = _np.asarray(_inner(metadata, **kwargs))
                total = int(getattr(metadata, "total_num_frames", 0) or 0)
                return _np.clip(idx, 0, total - 1) if total > 0 else idx

        return _load_video(video_url_or_urls, backend="decord", sample_indices_fn=fn)

    _vpu.BaseVideoProcessor.fetch_videos = _fetch
    _vpu.BaseVideoProcessor._decord_patched = True


# Gemma-4's processor caps audio at `audio_seq_length` (750) x `audio_ms_per_token` (40 ms) = 30 s
# and keeps the FIRST 30 s, silently discarding the rest (verified: a 90 s wav yields 2999 feature
# frames and exactly 750 soft tokens, and a tone placed in the last 30 s produces features identical
# to pure silence). The spoken question sits at the END of every clip, so a single audio block on a
# 90 s clip throws the question away. Splitting the audio into <=30 s blocks sidesteps the cap: each
# block is encoded independently, so a 93 s clip goes from 750 to 2329 audio tokens.
AUDIO_BLOCK_MAX_S = float(os.environ.get("AUDIO_BLOCK_MAX_S", "30"))
# Long streaming clips can contain tens of thousands of audio tokens after splitting. Keep the most
# recent window when configured; zero (default) keeps the full audio.
EXPLICIT_AUDIO_MAX_S = float(os.environ.get("EXPLICIT_AUDIO_MAX_S", "0"))
if AUDIO_BLOCK_MAX_S <= 0:
    raise ValueError("AUDIO_BLOCK_MAX_S must be positive")
if EXPLICIT_AUDIO_MAX_S < 0:
    raise ValueError("EXPLICIT_AUDIO_MAX_S must be non-negative")


def _audio_duration_s(path: str) -> float:
    import wave

    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def _audio_cache_stem(path: str) -> str:
    """Return a collision-resistant cache stem for one source audio file.

    Cached tails and segments are keyed by the source's resolved path, size and mtime, so two sources
    with the same basename (AudioMC stores every turn as `<conversation>/user_turn_NN.wav`) never share
    a cache entry and a re-written source is never served from a stale cache.
    """
    resolved = os.path.realpath(path)
    try:
        stat = os.stat(resolved)
        identity = f"{resolved}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        identity = resolved
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(path))[0]
    return f"{stem}__{digest}"


def _tail_wav(wav: str, cache_dir: str, max_s: float) -> str:
    """Return a cached WAV containing at most the most recent `max_s` seconds."""
    import subprocess

    duration_s = _audio_duration_s(wav)
    if max_s <= 0 or duration_s <= max_s + 0.5 or duration_s <= 0:
        return wav
    stem = _audio_cache_stem(wav)
    window = f"{max_s:g}".replace(".", "p")
    tail = os.path.join(cache_dir, f"{stem}__tail{window}s.wav")
    if not (os.path.exists(tail) and os.path.getsize(tail) > 1000):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{duration_s - max_s:.3f}",
                "-t",
                f"{max_s:.3f}",
                "-i",
                wav,
                "-ac",
                "1",
                "-ar",
                "16000",
                tail,
            ],
            check=False,
        )
    if not (os.path.exists(tail) and os.path.getsize(tail) > 1000):
        raise RuntimeError(f"failed to extract the final {max_s:g}s from {wav}")
    return tail


def _split_wav(wav: str, cache_dir: str, max_s: float) -> list[str]:
    """Cut `wav` into consecutive <=`max_s` pieces (cached). Returns [wav] when it already fits."""
    import math
    import subprocess

    dur = _audio_duration_s(wav)
    if dur <= max_s + 0.5 or dur <= 0:
        return [wav]
    stem = _audio_cache_stem(wav)
    out = []
    for i in range(math.ceil(dur / max_s)):
        seg = os.path.join(cache_dir, f"{stem}__seg{i:02d}.wav")
        if not (os.path.exists(seg) and os.path.getsize(seg) > 1000):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{i * max_s:.3f}",
                    "-t",
                    f"{max_s:.3f}",
                    "-i",
                    wav,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    seg,
                ],
                check=False,
            )
        if os.path.exists(seg) and os.path.getsize(seg) > 1000:
            out.append(seg)
    return out or [wav]


def _extract_wav(mp4: str, cache_dir: str) -> str | None:
    """Return a cached mono 16k wav for `mp4`, or None if it has no decodable audio.

    librosa cannot read the audio stream out of an mp4 container, so the audio block has to point at
    a real wav file rather than at the clip.
    """
    import subprocess

    os.makedirs(cache_dir, exist_ok=True)
    wav = os.path.join(cache_dir, os.path.splitext(os.path.basename(mp4))[0] + ".wav")
    if not (os.path.exists(wav) and os.path.getsize(wav) > 0):
        import shutil
        # ffprobe is not installed on every compute node; without it, fall through to ffmpeg,
        # which simply produces no output for silent clips (handled below).
        if shutil.which("ffprobe"):
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                 "stream=index", "-of", "csv=p=0", mp4],
                capture_output=True, text=True, check=False,
            )
            if probe.returncode == 0 and not probe.stdout.strip():
                return None  # no audio stream in this clip (silent video): not an error
        tmp = f"{wav}.tmp{os.getpid()}.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                mp4,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-vn",
                tmp,
            ],
            check=False,
        )
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            os.replace(tmp, wav)
        elif os.path.exists(tmp):
            os.remove(tmp)
    return wav if (os.path.exists(wav) and os.path.getsize(wav) > 0) else None


def _frame_count(path: str) -> int:
    """Number of decodable frames in a clip (decord), or a large number if it cannot be read."""
    try:
        import decord

        return len(decord.VideoReader(path, num_threads=1))
    except Exception:
        return 10**9


def _explicit_audio_load(spec: ModelSpec) -> tuple[Any, Any]:
    """Load a model whose audio is a separate content block (Gemma-4)."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    _ensure_decord_video_backend()
    extra = spec.extra or {}
    processor = AutoProcessor.from_pretrained(spec.model_path)
    # The instruction-tuned release ships its own canonical chat template (system/developer turns,
    # correct turn closure). Refuse a checkpoint without one rather than inventing a template.
    if getattr(processor, "chat_template", None) is None:
        raise ValueError(
            f"{spec.model_path} ships no chat template. Use the -it checkpoint, or supply one "
            "explicitly -- silently inventing a template changes what the model was aligned to."
        )
    # One video block per sample on these evaluation sets, so the equal-frame-count constraint of
    # multi-video requests does not apply: use the same frame budget as Qwen.
    processor.video_processor.do_sample_frames = True
    processor.video_processor.num_frames = int(
        extra.get("num_frames") or DEFAULT_MAX_FRAMES
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        spec.model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        # Default (eager) attention OOMs on long omnimmi items; sdpa is exact.
        attn_implementation=os.environ.get("EXPLICIT_AUDIO_ATTN", "sdpa"),
    )
    if spec.adapter_dir:
        # Gemma's LoRA is injected on the same root the eval loads, so unlike the Qwen3 adapters
        # (whose keys carry an extra `thinker.` level) these load without remapping. Check the
        # count anyway -- a silently unloaded adapter reports as the base model.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec.adapter_dir)
        n_lora = sum(1 for n, _ in model.named_parameters() if "lora" in n.lower())
        if n_lora == 0:
            raise ValueError(f"no LoRA parameters after loading {spec.adapter_dir}")
        logger.info(
            "loaded LoRA adapter (%d lora tensors) from %s", n_lora, spec.adapter_dir
        )
    model.eval()
    model._explicit_audio_extra = dict(extra)
    return model, processor


def expand_explicit_audio(
    conversation: list[dict], wav_cache: str | None = None, audio_max_s: float | None = None
) -> list[dict]:
    """Normalize video-extracted and direct WAV audio into bounded audio blocks.

    Every `{type: video}` block becomes (video block, audio blocks cut from that clip's wav); every
    `{type: audio}` block becomes audio blocks. Audio is optionally cut to its most recent `audio_max_s`
    seconds (`EXPLICIT_AUDIO_MAX_S` when None; 0 keeps everything) and split into <= `AUDIO_BLOCK_MAX_S`
    pieces. TRAINING AND INFERENCE MUST BOTH CALL THIS so a model is never trained on one input shape
    and evaluated on another.
    """
    cache = wav_cache or os.environ.get("EXPLICIT_AUDIO_WAV_CACHE") or os.path.join(
        os.environ.get("OMNISTREAM_WORKSPACE") or "/tmp", "cache", "wav_cache_explicit"
    )
    os.makedirs(cache, exist_ok=True)
    out: list[dict] = []
    for msg in conversation:
        blocks: list[dict] = []
        for b in msg["content"]:
            if b.get("type") == "video":
                clip = b["video"]
                blocks.append({"type": "video", "path": clip})
                if b.get("has_audio", True):
                    wav = _extract_wav(clip, cache)
                    if wav is not None:
                        wav = _tail_wav(wav, cache, EXPLICIT_AUDIO_MAX_S if audio_max_s is None else audio_max_s)
                        for seg in _split_wav(wav, cache, AUDIO_BLOCK_MAX_S):
                            blocks.append({"type": "audio", "path": seg})
            elif b.get("type") == "audio":
                wav = _tail_wav(str(b["audio"]), cache, EXPLICIT_AUDIO_MAX_S if audio_max_s is None else audio_max_s)
                for seg in _split_wav(wav, cache, AUDIO_BLOCK_MAX_S):
                    blocks.append({"type": "audio", "path": seg})
            else:
                blocks.append(b)
        out.append({"role": msg["role"], "content": blocks})
    return out


def clamp_num_frames(processor: Any, conv: list[dict], want: int) -> int:
    """Set `num_frames` to what the shortest clip can actually give.

    `num_frames` is a hard request, not a cap: asking for more frames than the clip holds raises
    `Video can't be sampled`. A 30 s clip at 2 fps only has 60, so without this every short-window
    run produces nothing at all.
    """
    avail = min(
        (
            _frame_count(b["path"])
            for m in conv
            for b in m["content"]
            if b.get("type") == "video"
        ),
        default=want,
    )
    n = max(1, min(want, avail))
    processor.video_processor.num_frames = n
    return n


def _exact_frame_sampling(processor: Any) -> None:
    """Make the video processor return exactly `num_frames` frames per clip.

    transformers' default `sample_frames` uses `torch.arange(0, total, total / num_frames)`, whose float
    step sometimes yields num_frames + 1 indices (e.g. 14 for a request of 13, depending on clip length).
    Gemma-4 stacks all videos of a request into one tensor, so one such clip raises `stack expects each
    tensor to be equal size`. Truncating the indices to the requested count fixes it before tokenization
    (token and feature counts stay consistent) and is identical for base and fine-tuned models. No-op
    when the count is already exact. The patch stays on the processor once applied.
    """
    vp = getattr(processor, "video_processor", None)
    if vp is None or getattr(vp, "_exact_frames_patched", False) or not hasattr(vp, "sample_frames"):
        return
    orig = vp.sample_frames

    def _sf(metadata, num_frames=None, fps=None, **kwargs):
        idx = orig(metadata, num_frames=num_frames, fps=fps, **kwargs)
        n = num_frames if num_frames is not None else getattr(vp, "num_frames", None)
        if n is not None and fps is None and len(idx) > int(n):
            idx = idx[: int(n)]
        return idx

    vp.sample_frames = _sf
    vp._exact_frames_patched = True


def generate_explicit_audio_conversation(
    model: Any,
    processor: Any,
    conversation: list[dict[str, Any]],
    *,
    exact_frame_sampling: bool = True,
) -> str:
    """Generate from a structured conversation using explicit audio blocks.

    Args:
        model: Loaded explicit-audio model (Gemma-4).
        processor: Its processor.
        conversation: Structured conversation with video / audio / text blocks.
        exact_frame_sampling: Truncate the video processor's sampled frame indices to the requested
            count (`_exact_frame_sampling`). The campaign protocol (QIVD, OmniStream-Bench, AudioMC)
            enables it; the streaming protocol (EgoConv, OmniMMI) disables it and keeps the processor's
            own sampling, which can return one extra frame for some clip lengths.

    Returns:
        The decoded answer. Long items that run out of GPU memory are retried with half the frames
        (floor `EXPLICIT_AUDIO_MIN_FRAMES`, 8), then with the audio limited to its most recent 240 s,
        halved down to `EXPLICIT_AUDIO_MIN_TAIL_S` (30 s).
    """
    import torch

    conv = expand_explicit_audio(conversation)
    if exact_frame_sampling:
        _exact_frame_sampling(processor)

    want = int(
        (getattr(model, "_explicit_audio_extra", {}) or {}).get("num_frames")
        or DEFAULT_MAX_FRAMES
    )
    eos = model.generation_config.eos_token_id
    # Long items can OOM even with sdpa; retry the same item with half the frames
    # (floor EXPLICIT_AUDIO_MIN_FRAMES). Same rule for base and SFT, so the instrument is shared.
    min_frames = int(os.environ.get("EXPLICIT_AUDIO_MIN_FRAMES", "8"))
    audio_cap: float | None = None
    while True:
        n_frames = clamp_num_frames(processor, conv, want)
        try:
            inputs = processor.apply_chat_template(
                conv,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {
                key: (value.to(model.device) if hasattr(value, "to") else value)
                for key, value in inputs.items()
            }
            plen = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
                    do_sample=False,
                    eos_token_id=eos,
                )
            return processor.tokenizer.decode(out[0][plen:], skip_special_tokens=True).strip()
        except torch.OutOfMemoryError:
            inputs = out = None
            torch.cuda.empty_cache()
            if n_frames > min_frames:
                want = max(min_frames, n_frames // 2)
                logging.getLogger(__name__).warning(
                    "explicit-audio OOM at %d frames; retrying with %d", n_frames, want
                )
                continue
            # Frames at the floor: the audio tower is the remaining cost (minutes-long clips give
            # many 30 s blocks). Keep only the most recent audio, which holds the spoken question.
            audio_cap = 240.0 if audio_cap is None else audio_cap / 2
            if audio_cap < float(os.environ.get("EXPLICIT_AUDIO_MIN_TAIL_S", "30")):
                raise
            logging.getLogger(__name__).warning(
                "explicit-audio OOM at %d frames; keeping last %gs of audio", n_frames, audio_cap
            )
            conv = expand_explicit_audio(conversation, audio_max_s=audio_cap)


def _explicit_audio_generate(model: Any, processor: Any, sample: dict) -> str:
    """Answer one sample using the shared explicit-audio conversation path."""
    return generate_explicit_audio_conversation(
        model,
        processor,
        build_inference_conversation(sample),
    )


def _make_explicit_audio_spec(
    name: str,
    model_path: str,
    num_frames: int | None = None,
    adapter_dir: str | None = None,
) -> ModelSpec:
    return ModelSpec(
        name=name,
        model_path=model_path,
        load=_explicit_audio_load,
        generate=_explicit_audio_generate,
        adapter_dir=adapter_dir,
        extra={"num_frames": num_frames},
    )


# ---- Nemotron-3-Nano-Omni-30B-A3B-Reasoning (BF16; vLLM server mode) -------------------------------
#
# Mamba2-Transformer hybrid MoE (C-RADIOv4-H video, Parakeet audio). The evaluation job starts its own
# vLLM servers (eval/models/serve_nemotron.sh, driven by eval/models/nemotron_servers.sh);
# this process is an HTTP client only and loads nothing. Client and conversation mapping live in
# `eval.models.nemotron` (imported lazily, so other backbones never import it).
# model_path is the checkpoint the servers load (provenance + preflight only).
NEMOTRON_OMNI_DIR = os.environ.get("NEMOTRON_OMNI_DIR") or (
    f"{setting('OMNISTREAM_STORAGE')}/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
)


def _import_nemotron_backend() -> Any:
    """Return the Nemotron vLLM client module (`eval.models.nemotron`)."""
    from eval.models import nemotron

    return nemotron


def _nemotron_vllm_load(spec: ModelSpec) -> tuple[Any, Any]:
    """Connect to the job's Nemotron vLLM servers (NEMOTRON_VLLM_URLS); returns (client, None)."""
    return _import_nemotron_backend().nemotron_vllm_load(spec)


def _nemotron_generate(model: Any, processor: Any, sample: dict) -> str:
    """Answer one sample through the shared Nemotron backend (same conversation builder as Qwen)."""
    backend = getattr(model, "_nemotron_backend", None)
    if backend is None:
        backend = _import_nemotron_backend().make_backend(
            model, processor, "nemotron3_nano_omni_vllm", sys.modules[__name__]
        )
        model._nemotron_backend = backend
    use_aiv = bool(sample.get("_use_audio_in_video", DEFAULT_USE_AUDIO_IN_VIDEO))
    return backend.generate(build_inference_conversation(sample), use_aiv)


def build_model_registry(
    adapter_dir: str | None = None,
) -> dict[str, ModelSpec]:
    """Build the model registry. `adapter_dir` is injected into the `*_sft` entries only.

    Returns a dict of `name -> ModelSpec` for the three backbones of the paper.
    """
    gemma_dir = os.environ.get("GEMMA4_IT_DIR") or f"{setting('OMNISTREAM_STORAGE')}/models/gemma-4-E4B-it"
    registry: dict[str, ModelSpec] = {
        # Qwen3-Omni 30B-A3B MoE thinker (text out), greedy.
        "qwen3_omni_30b_instruct": _make_qwen3_spec(
            "qwen3_omni_30b_instruct", QWEN3_OMNI_DIR
        ),
        # Fine-tuned Qwen3 = base Instruct thinker + PEFT LoRA adapter (dir from --adapter).
        "qwen3_omni_30b_sft": _make_qwen3_spec(
            "qwen3_omni_30b_sft", QWEN3_OMNI_DIR, adapter_dir=adapter_dir
        ),
        # Gemma-4 E4B instruction-tuned. Audio is a separate content block (no `use_audio_in_video`);
        # otherwise it shares the conversation builder, evaluation sets and graders with Qwen.
        "gemma_4_e4b_it": _make_explicit_audio_spec("gemma_4_e4b_it", gemma_dir),
        # Same base + the LoRA passed via --adapter.
        "gemma_4_e4b_it_sft": _make_explicit_audio_spec(
            "gemma_4_e4b_it_sft", gemma_dir, adapter_dir=adapter_dir
        ),
        # Nemotron-3-Nano-Omni-30B-A3B-Reasoning BF16 served by the evaluation job's own vLLM servers
        # (NEMOTRON_VLLM_URLS), enable_thinking false + greedy. A fine-tuned LoRA is merged into the
        # served checkpoint, so one entry covers pretrained and fine-tuned runs.
        "nemotron3_nano_omni_vllm": ModelSpec(
            name="nemotron3_nano_omni_vllm",
            model_path=NEMOTRON_OMNI_DIR,
            load=_nemotron_vllm_load,
            generate=_nemotron_generate,
            extra={"backend_family": "nemotron", "server": "vllm", "thinking": False},
        ),
    }
    return registry


# =========================================================================================
# Manifest row -> inference conversation
# =========================================================================================


def _split_media_tags(content: str) -> list[str]:
    """Split a user `content` string into an ordered list of `<video>` / `<audio>` tags and text runs."""
    parts: list[str] = []
    buf = ""
    i = 0
    while i < len(content):
        if content.startswith(VID_TAG, i):
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(VID_TAG)
            i += len(VID_TAG)
        elif content.startswith(AUD_TAG, i):
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(AUD_TAG)
            i += len(AUD_TAG)
        else:
            buf += content[i]
            i += 1
    if buf:
        parts.append(buf)
    return parts


def build_inference_conversation(sample: dict) -> list[dict]:
    """Convert a sample into the structured conversation to feed the model.

    The final assistant turn is DROPPED (it is the held-out reference). Inline `<video>`/`<audio>` tags in
    each user turn are replaced, in order, by structured content blocks referencing `sample["videos"]`
    / `sample["audios"]`. Video blocks carry the per-clip budgets (fps / max_frames / max_pixels /
    min_pixels) since `qwen_omni_utils` reads them from the element, not the environment.
    """
    videos = list(sample.get("videos") or [])
    audios = list(sample.get("audios") or [])
    vid_iter = iter(videos)
    aud_iter = iter(audios)

    # Only the FINAL assistant turn is the held-out reference. Earlier assistant turns are dialogue
    # history and must stay: dropping them turns a multi-turn ConvQA sample into a context-free
    # question. Single-turn sets have exactly one assistant turn and it is last.
    last_asst = max(
        (i for i, m in enumerate(sample["messages"]) if m["role"] == "assistant"),
        default=-1,
    )
    conversation: list[dict] = []
    for idx, msg in enumerate(sample["messages"]):
        role = msg["role"]
        if role == "assistant" and idx == last_asst:
            continue  # held-out reference — never shown to the model at inference
        text = msg.get("content", "") or ""
        if role != "user":
            conversation.append(
                {"role": role, "content": [{"type": "text", "text": text}]}
            )
            continue

        blocks: list[dict] = []
        for part in _split_media_tags(text):
            if part == VID_TAG:
                blocks.append(
                    {
                        "type": "video",
                        "video": next(vid_iter),
                        # per-clip caps (library ignores env; set on the element instead)
                        "fps": DEFAULT_FPS,
                        "max_frames": DEFAULT_MAX_FRAMES,
                        "max_pixels": DEFAULT_VIDEO_MAX_PIXELS,
                        "min_pixels": DEFAULT_VIDEO_MIN_PIXELS,
                    }
                )
            elif part == AUD_TAG:
                blocks.append({"type": "audio", "audio": next(aud_iter)})
            elif part.strip():
                blocks.append({"type": "text", "text": part})
        if not blocks:
            blocks = [{"type": "text", "text": ""}]
        conversation.append({"role": role, "content": blocks})
    return conversation


def get_reference_answer(sample: dict) -> str:
    """Return the held-out reference answer (last assistant turn's content), or '' if absent."""
    for msg in reversed(sample["messages"]):
        if msg["role"] == "assistant":
            return (msg.get("content", "") or "").strip()
    return ""


def get_question_text(sample: dict) -> str:
    """Return the user question text with `<video>`/`<audio>` tags stripped (for logging / judging)."""
    for msg in sample["messages"]:
        if msg["role"] == "user":
            raw = msg.get("content", "") or ""
            return re.sub(
                r"\s+", " ", raw.replace(VID_TAG, "").replace(AUD_TAG, "")
            ).strip()
    return ""


def get_family(sample: dict) -> str:
    """Return the family bucket for per-family accuracy; falls back to `sample_type` then '?'."""
    fam = sample.get("family")
    if fam:
        return str(fam)
    return str(sample.get("sample_type") or "?")


# =========================================================================================
# Grader A client (eval/grader.py) with a token-F1 fallback for offline smoke tests
# =========================================================================================


def _make_httpx_client(base_url: str) -> Any:
    """Build an OpenAI-compatible client backed by an `httpx` client with `trust_env=False`.

    `trust_env=False` makes local vLLM calls bypass any configured HTTP proxy. Returns None if
    `openai`/`httpx` are unavailable.
    """
    try:
        import httpx
        from openai import OpenAI
    except ImportError as e:
        logger.warning(
            "openai/httpx unavailable (%s); the grader will use the offline fallback", e
        )
        return None
    http_client = httpx.Client(trust_env=False, timeout=120.0)
    return OpenAI(base_url=base_url, api_key="EMPTY", http_client=http_client)


class Judge:
    """Scores a prediction against a reference with Grader A (`eval.grader.grade_answer`).

    On construction it probes the endpoint with a tiny request (`self.mode` is "llm" when it answers,
    else "fallback"); the live client is used for verdict repairs by
    `eval/scoring/single_turn.py`. `self.grader` names the grader that scores: "answer_grader"
    (`eval.grader.grade_answer`), or the deterministic token-F1 fallback when no grader function is
    available (refused by the campaign scorer unless explicitly allowed).

    Example:
        judge = Judge(endpoint={"model": "openai/gpt-oss-20b", "base_url": "http://127.0.0.1:8001/v1"})
        ok = judge.score(pred="a red mug", ref="the red mug", question="what did I pick up?")
    """

    def __init__(self, endpoint: dict | None) -> None:
        self.endpoint = endpoint
        self.client = None
        self.mode = "fallback"
        if endpoint:
            client = _make_httpx_client(endpoint["base_url"])
            if client is not None and self._probe(client):
                self.client = client
                self.mode = "llm"
        self.grader = (
            "answer_grader" if _answer_grade_one is not None else "token-F1 fallback"
        )
        logger.info(
            "Grader A: %s (endpoint probe=%s, endpoint=%s)",
            self.grader,
            self.mode,
            (endpoint or {}).get("base_url"),
        )

    def _probe(self, client: Any) -> bool:
        """Return True if the endpoint answers a 1-token request within the timeout."""
        try:
            client.chat.completions.create(
                model=self.endpoint["model"],
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0.0,
            )
            return True
        except (
            Exception
        ) as e:  # broad: any connect/auth/timeout error -> use the fallback metric
            logger.warning(
                "Grader endpoint probe failed (%s); using token-F1 fallback", e
            )
            return False

    def score(self, pred: str, ref: str, question: str) -> bool:
        """Score one prediction with Grader A (`eval.grader.grade_answer`)."""
        if _answer_grade_one is not None:
            ok, _rule = _answer_grade_one(
                {"question": question, "ref": ref, "pred": pred}
            )
            return ok
        # grader function unavailable -> deterministic fallback, never a silent wrong number
        pred_d, ref_d = _is_decline(pred), _is_decline(ref)
        if pred_d or ref_d:
            return pred_d and ref_d
        return _token_f1_match(pred, ref)


def _is_decline(s: str) -> bool:
    """Return True if the text declines / stays silent (empty or the '<no need to response>' marker)."""
    s = (s or "").strip().lower().strip("<> ")
    return s == "" or "no need to respon" in s


def _norm_tokens(s: str) -> list[str]:
    """Lowercase, strip punctuation, split into content tokens (>1 char) for the fallback metric."""
    return [t for t in re.sub(r"[^\w\s]", " ", (s or "").lower()).split() if len(t) > 1]


def _token_f1_match(pred: str, ref: str, threshold: float = 0.5) -> bool:
    """Offline fallback: True if normalized token-F1(pred, ref) >= threshold, or exact substring hit.

    Handles the silent-target case: if the reference is the literal silent marker, the prediction is
    correct only when it too declines / stays substantively empty.
    """
    ref_norm = (ref or "").strip().lower()
    pred_norm = (pred or "").strip().lower()
    if "no need to response" in ref_norm or ref_norm in ("", "<no need to response>"):
        # Silent reference: correct iff prediction is also silent / a short decline.
        return len(pred_norm) < 8 or "no need to response" in pred_norm

    p, r = _norm_tokens(pred), _norm_tokens(ref)
    if not p or not r:
        return False
    # Exact-containment shortcut (short refs).
    if ref_norm and ref_norm in pred_norm:
        return True
    common = Counter(p) & Counter(r)
    overlap = sum(common.values())
    if overlap == 0:
        return False
    precision = overlap / len(p)
    recall = overlap / len(r)
    f1 = 2 * precision * recall / (precision + recall)
    return f1 >= threshold
