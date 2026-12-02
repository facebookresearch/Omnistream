#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model backends shared by the campaign and the streaming runner.

A backend wraps one loaded registry entry (`eval.harness.build_model_registry`) behind
`generate(conversation, use_aiv) -> answer`, where `conversation` is a list of structured messages
(text / video / audio content blocks). Both runners load their backend here:

* `eval/generate/campaign.py` (QIVD, OmniStream-Bench ST/MT, AudioMC): `load_backend(args)`;
* `eval/generate/streaming.py` (EgoConv, OmniMMI): `load_backend(args, protocol="streaming")`.

The protocol argument selects the two protocol-specific behaviours:

* Gemma-4: `exact_frame_sampling` is on for the campaign protocol and off for the streaming protocol
  (`eval.harness.generate_explicit_audio_conversation`).
* Qwen3-Omni: the campaign backend honours a `QWEN_MAX_NEW_TOKENS` override of the 256-token answer
  budget (never set by the launchers); the streaming backend always uses 256.

Everything else (greedy decoding, prompts, media budgets, retries) is identical. Nemotron is a vLLM
client from `eval/models/nemotron.py` for both protocols.

Example:
    backend = load_local_backend("qwen3_omni_30b_sft", "/path/to/adapter", protocol="campaign")
    answer = backend.generate(conversation, use_aiv=True)
    free_backend(backend)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Protocol

from eval import harness as base

AUD_TAG = base.AUD_TAG
VID_TAG = base.VID_TAG
build_model_registry = base.build_model_registry
DEFAULT_FPS = base.DEFAULT_FPS
DEFAULT_MAX_FRAMES = base.DEFAULT_MAX_FRAMES
DEFAULT_MAX_NEW_TOKENS = base.DEFAULT_MAX_NEW_TOKENS
DEFAULT_USE_AUDIO_IN_VIDEO = base.DEFAULT_USE_AUDIO_IN_VIDEO
DEFAULT_VIDEO_MAX_PIXELS = base.DEFAULT_VIDEO_MAX_PIXELS
DEFAULT_VIDEO_MIN_PIXELS = base.DEFAULT_VIDEO_MIN_PIXELS
parse_media_path_maps = base.parse_media_path_maps
rewrite_media_path = base.rewrite_media_path
rewrite_sample_media = base.rewrite_sample_media

PROTOCOLS = ("campaign", "streaming")

logger: logging.Logger = logging.getLogger(__name__)


class MultiturnBackend(Protocol):
    """Generate one answer from a structured multimodal conversation."""

    name: str

    def generate(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        """Generate one assistant answer for the current conversation."""
        ...


class QwenBackend:
    """Qwen3-Omni thinker backend: greedy decoding with `use_audio_in_video`.

    Example:
        backend = QwenBackend(model, processor, "qwen3_omni_30b_instruct")
        answer = backend.generate(conversation, use_aiv=True)
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        name: str,
        *,
        max_new_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.name = name
        extra = getattr(model, "_explicit_audio_extra", {}) or {}
        if max_new_tokens is None:
            max_new_tokens = int(
                extra.get(
                    "max_new_tokens",
                    os.environ.get("QWEN_MAX_NEW_TOKENS", str(DEFAULT_MAX_NEW_TOKENS)),
                )
            )
        self.max_new_tokens = int(max_new_tokens)
        # Recorded with every campaign prediction; `eval.generate.campaign merge` requires one setting per
        # dataset.
        self.generation_config = {
            "backend": "transformers",
            "decoding": "greedy",
            "do_sample": False,
            "max_tokens": self.max_new_tokens,
            "video_fps": DEFAULT_FPS,
            "max_video_frames": DEFAULT_MAX_FRAMES,
            "video_max_pixels": DEFAULT_VIDEO_MAX_PIXELS,
            "video_min_pixels": DEFAULT_VIDEO_MIN_PIXELS,
        }

    def _generate_raw(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        return base.generate_qwen_conversation(
            self.model,
            self.processor,
            conversation,
            use_aiv,
            max_new_tokens=self.max_new_tokens,
        )

    def generate(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        """Generate one assistant answer; clips without an audio stream are retried visual-only."""
        for attempt in range(1, 4):
            try:
                try:
                    return self._generate_raw(conversation, use_aiv)
                except AssertionError as error:
                    if not use_aiv or "Video must has audio track" not in str(error):
                        raise
                    logger.warning(
                        "video has no audio stream; retrying Qwen generation as visual-only"
                    )
                    return self._generate_raw(conversation, False)
            except Exception as error:
                error_type = type(error)
                is_audio_timeout = (
                    error_type.__name__ == "ReadTimeoutError"
                    and error_type.__module__.startswith("audioread")
                )
                if not is_audio_timeout or attempt == 3:
                    raise
                delay_s = 2 ** (attempt - 1)
                logger.warning(
                    "audio decoder timed out; retrying turn in %ds (attempt %d/3)",
                    delay_s,
                    attempt + 1,
                )
                time.sleep(delay_s)
        raise AssertionError("unreachable Qwen generation retry state")


class GemmaBackend:
    """Gemma-4 backend using the registry's explicit-audio processor path.

    Example:
        backend = GemmaBackend(model, processor, "gemma_4_e4b_it", exact_frame_sampling=True)
        answer = backend.generate(conversation, use_aiv=True)   # use_aiv is ignored
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        name: str,
        *,
        exact_frame_sampling: bool = True,
    ) -> None:
        self.model = model
        self.processor = processor
        self.name = name
        self.exact_frame_sampling = bool(exact_frame_sampling)
        # Campaign merge requires a generation_config (otherwise it raises "predictions have no
        # generation_config"). Describes the shared explicit-audio path.
        self.generation_config = {
            "backend": "transformers",
            "decoding": "greedy",
            "do_sample": False,
            "max_tokens": DEFAULT_MAX_NEW_TOKENS,
            "video_fps": DEFAULT_FPS,
            "max_video_frames": DEFAULT_MAX_FRAMES,
            "audio": "explicit_blocks",
            "audio_block_max_s": base.AUDIO_BLOCK_MAX_S,
            "oom_fallback": "halve_frames_to_8_then_audio_tail_240_to_30s",
        }

    def generate(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        """Generate one answer from explicit video and audio content blocks."""
        del use_aiv
        return base.generate_explicit_audio_conversation(
            self.model,
            self.processor,
            conversation,
            exact_frame_sampling=self.exact_frame_sampling,
        )


def load_local_backend(
    model_name: str, adapter: str | None, protocol: str = "campaign"
) -> MultiturnBackend:
    """Load one local model registry entry as a backend for `protocol` ("campaign" or "streaming")."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")
    registry = build_model_registry(adapter_dir=adapter)
    if model_name not in registry:
        raise KeyError(f"unknown model {model_name}; available={sorted(registry)}")
    spec = registry[model_name]
    if spec.is_stub:
        raise NotImplementedError(spec.todo)
    logger.info(
        "loading model %s%s (%s protocol)",
        model_name,
        f" with adapter {adapter}" if adapter else "",
        protocol,
    )
    model, processor = spec.load(spec)
    if model_name.startswith("nemotron3_"):
        return base._import_nemotron_backend().make_backend(model, processor, model_name, base)
    if model_name.startswith("gemma_"):
        return GemmaBackend(
            model, processor, model_name, exact_frame_sampling=(protocol == "campaign")
        )
    return QwenBackend(
        model,
        processor,
        model_name,
        max_new_tokens=None if protocol == "campaign" else DEFAULT_MAX_NEW_TOKENS,
    )


def load_backend(args: Any, protocol: str = "campaign") -> MultiturnBackend:
    """Load the backend selected by `args.model` / `args.adapter`, labelled `args.model_alias`."""
    loaded = load_local_backend(args.model, args.adapter, protocol)
    if args.model_alias:
        loaded.name = args.model_alias
    return loaded


def free_backend(backend: MultiturnBackend) -> None:
    """Release GPU memory when the selected backend owns a local model."""
    if not hasattr(backend, "model"):
        return
    del backend.model  # pyre-ignore[16]
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        logger.debug("torch cleanup skipped", exc_info=True)


def add_backend_arguments(parser: Any) -> None:
    """Add the shared backend selection arguments to an argument parser."""
    parser.add_argument(
        "--backend",
        choices=["local", "qwen"],
        default="qwen",
        help="Local Hugging Face / vLLM-client backends (`qwen` is an alias of `local`).",
    )
    parser.add_argument("--model", default="qwen3_omni_30b_instruct")
    parser.add_argument(
        "--model_alias",
        default="",
        help="Optional result label; this does not change model loading.",
    )
    parser.add_argument("--adapter")
    parser.add_argument("--media_path_map", action="append", default=[])
    parser.add_argument(
        "--use_audio_in_video",
        action="store_true",
        default=DEFAULT_USE_AUDIO_IN_VIDEO,
    )
