#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit-audio extension of `train_lora.py` (this directory) for audio-only rows (multi-turn, audio only).

`train_lora.py` was written for rows with one `<video>` whose own track is the audio (native
audio-in-video). audio_only rows are spoken multi-turn conversations in the AudioMC eval layout: one `<audio>`
(a TTS wav) per user turn, earlier assistant turns as text history, the last assistant turn as the target, no video.
This module adds, without changing anything for rows that carry no `audios`:

1. Prompt: the same evaluation builder (`eval.harness.build_inference_conversation` -> `eval.models.nemotron.
   build_request` -> `render_text_content` -> chat template, `enable_thinking=False`); every audio block becomes one
   `<so_embedding>` placeholder, expanded exactly as vLLM's NanoNemotronVL processor does (`get_audio_repl`:
   AUDIO_START + AUDIO_CONTEXT x `ParakeetExtractor.audio_token_count` + AUDIO_END; the HF processor counts one more
   token per wav). `--probe` checks the token ids against a live vLLM `/render` of the same request.
2. Audio: each wav is loaded at 16 kHz mono exactly as vLLM loads an `audio_url` (`load_wav_like_vllm`); mel
   features come from vLLM's own `ParakeetExtractor` (clip split); all clips of a row go through ONE padded
   sound-encoder call (`extract_sound_feature`) and their valid frames fill the `<so_embedding>` positions in order,
   as in vLLM's `_process_audio_input`.
3. ZeRO-3 symmetry: a row without video still runs the frozen vision tower once on a small dummy tensor (output
   discarded) at the same point of the forward as a video row (after the token embedding, before the sound tower),
   and every row runs the sound tower exactly once, so all ranks issue the same parameter all-gathers in the same
   order whether they hold a video row or an audio_only row (mixed arms).

Activation: `train_lora.main()` calls `install(module)` when any dataset row has non-empty `audios` and
`NEMOTRON_EXPLICIT_AUDIO` is not `off`. Existing datasets (messages + videos only) never trigger it.

Example:
    from sft.backbones.nemotron import explicit_audio
    explicit_audio.install(sys.modules["__main__"])   # patches NemotronSFTData / collate / scatter_media / SFTWrapper
"""

from __future__ import annotations

import re
from typing import Any

import torch

DUMMY_VIDEO_SHAPE = (2, 3, 256, 256)  # 2 frames (one temporal patch), 16x16 patches: smallest valid ViT input
TARGET_SR = 16000


def load_wav_like_vllm(path: str):
    """16 kHz mono float32 waveform exactly as vLLM builds it for an `audio_url` file.

    vLLM decodes at the native rate (`load_audio`, sr=None) and its data parser resamples with
    `resample_audio_pyav`, trimmed to ceil(n * 16000 / sr) samples. The trainer's video-track loader
    (`load_audio_track_16k`, a flushed PyAV resampler) returns a few more samples, which made the HF processor
    count one extra `<so_embedding>` per TTS wav; the token count follows the sample count.
    """
    import numpy as np
    from vllm.multimodal.audio import resample_audio_pyav
    from vllm.multimodal.media.audio import load_audio

    wave, sr = load_audio(path, sr=None)
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=0)
    if int(round(sr)) != TARGET_SR:
        wave = resample_audio_pyav(wave, orig_sr=sr, target_sr=TARGET_SR)
    return np.asarray(wave, dtype=np.float32)


def install(tnl: Any) -> None:
    """Patch the trainer module `tnl` in place (classes / functions looked up at call time by train / probe)."""
    base_data, base_collate, base_scatter, base_wrapper = tnl.NemotronSFTData, tnl.collate, tnl.scatter_media, \
        tnl.SFTWrapper
    IGNORE = tnl.IGNORE

    class ExplicitAudioData(base_data):
        """`NemotronSFTData` + rows with explicit per-turn audios (no video)."""

        def _explicit(self, row: dict[str, Any]) -> bool:
            return bool(row.get("audios")) and not row.get("videos")

        def prompt_and_media(self, row: dict[str, Any]) -> dict[str, Any]:
            if not self._explicit(row):
                return super().prompt_and_media(row)
            conversation = tnl.eval_omni_task.build_inference_conversation(row)
            messages, info = tnl.nb.build_request(
                None, conversation, True, default_fps=tnl.eval_omni_task.DEFAULT_FPS,
                default_max_frames=tnl.eval_omni_task.DEFAULT_MAX_FRAMES, aiv_mode=self.aiv,
                wav_cache="/tmp/nemotron_train_wav",
            )
            assert not info["videos"] and info["audios"] == len(row["audios"]), (info, len(row["audios"]))
            rendered = [
                {"role": m["role"], "content": tnl.render_text_content(m["content"], info["aiv"])
                 if isinstance(m["content"], list) else m["content"]}
                for m in messages
            ]
            prompt = self.tokenizer.apply_chat_template(rendered, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
            paths = [p["audio_url"]["url"][len("file://"):] for m in messages if isinstance(m["content"], list)
                     for p in m["content"] if p.get("type") == "audio_url"]
            return {"prompt": prompt, "video": None, "has_audio": False, "audio_paths": paths}

        def _vllm_audio(self):
            """vLLM's own Parakeet extractor and audio special tokens (token counts / features as at inference)."""
            if getattr(self, "_va", None) is None:
                from transformers import AutoConfig
                from vllm.model_executor.models.parakeet import ParakeetExtractor
                from vllm.transformers_utils.processors import nano_nemotron_vl as vp

                cfg = AutoConfig.from_pretrained(self.tokenizer.name_or_path, trust_remote_code=True)
                self._va = (ParakeetExtractor(cfg.sound_config), vp.AUDIO_START, vp.AUDIO_END, vp.AUDIO_CONTEXT)
            return self._va

        def __getitem__(self, i: int) -> dict[str, Any] | None:
            row = self.rows[i]
            if not self._explicit(row):
                item = super().__getitem__(i)
                if item is not None and "pixel_values_videos" not in item:
                    item["dummy_video"] = True
                return item
            meta = self.prompt_and_media(row)
            target = tnl.eval_omni_task.get_reference_answer(row).strip() + "<|im_end|>"
            waves = [load_wav_like_vllm(p) for p in meta["audio_paths"]]
            if any(w is None or not len(w) for w in waves):
                return None
            # Expand each audio placeholder exactly as vLLM's NanoNemotronVL processor does (`get_audio_repl`:
            # ParakeetExtractor.audio_token_count per clip); the HF processor counts one more token per wav.
            extractor, a_start, a_end, a_ctx = self._vllm_audio()
            parts = [x for x in re.split(f"({re.escape(a_ctx)})", meta["prompt"]) if x]
            k = 0
            for j, part in enumerate(parts):
                if part == a_ctx:
                    parts[j] = a_start + a_ctx * extractor.audio_token_count(len(waves[k])) + a_end
                    k += 1
            assert k == len(waves), (k, len(waves))
            enc = self.processor(text=["".join(parts) + target], return_tensors="pt")
            input_ids = enc["input_ids"][0]
            if input_ids.shape[0] > self.max_length:
                return None
            n_target = len(self.tokenizer(target, add_special_tokens=False)["input_ids"])
            labels = torch.full_like(input_ids, IGNORE)
            labels[-n_target:] = input_ids[-n_target:]
            # vLLM's extractor wraps pure tensor ops in torch.compile; run them eagerly (no C compiler / Python.h
            # is needed in dataloader workers, and the result is the same math).
            with torch._dynamo.config.patch(disable=True):
                feats = extractor(waves)
            return {"input_ids": input_ids, "labels": labels, "row_index": i,
                    "sound_features": feats["input_audio_features"], "sound_mask": feats["feature_attention_mask"],
                    "dummy_video": True}

    def collate(batch: list[dict[str, Any] | None]) -> dict[str, Any]:
        out = base_collate(batch)
        items = [b for b in batch if b is not None]
        if items and items[0].get("dummy_video"):
            out["dummy_video"] = torch.tensor(1)
        return out

    def scatter_media(base, flat, ids, pixel_values_videos=None, sound_features=None, sound_mask=None):
        """Original path for video rows; audio-only rows: vLLM's `_process_audio_input` layout.

        All clips of all audios go through ONE sound-encoder call; clip c keeps its first
        `_get_subsampling_output_length(mask_c.sum())` frames, and the concatenation fills every `<so_embedding>`
        position in order (vLLM replaces exactly these positions).
        """
        if pixel_values_videos is not None or sound_features is None:
            return base_scatter(base, flat, ids, pixel_values_videos, sound_features, sound_mask)
        device = flat.device
        C = flat.shape[-1]
        flat = flat.clone()
        # ZeRO-3: run the vision tower here, right after the token embedding and before the sound tower, exactly
        # where a video row runs it (`scatter_media` of the base trainer), so every rank gathers the same
        # parameters in the same order. Output discarded.
        base.extract_video_feature(torch.zeros(DUMMY_VIDEO_SHAPE, device=device, dtype=torch.bfloat16))
        mask = sound_mask.to(device)
        sound = base.extract_sound_feature(sound_features.to(device=device, dtype=torch.bfloat16), mask)
        valid = base.sound_encoder.encoder._get_subsampling_output_length(mask.sum(dim=1)).tolist()
        feats = torch.cat([sound[c, : int(n)] for c, n in enumerate(valid)], dim=0).reshape(-1, C)
        positions = (ids.to(device).reshape(-1) == base.sound_context_token_id).nonzero().flatten()
        if positions.numel() != feats.shape[0]:
            raise RuntimeError(f"{positions.numel()} <so_embedding> tokens vs {feats.shape[0]} encoder frames")
        flat[positions] = feats.to(device=device, dtype=flat.dtype)
        return flat

    class SFTWrapper(base_wrapper):
        """`SFTWrapper` that accepts (and ignores) the collate's `dummy_video` flag; the dummy vision pass itself runs
        inside `scatter_media`, in the same position as a real video row's."""

        def forward(self, input_ids, labels, pixel_values_videos=None, sound_features=None, sound_mask=None,
                    skip=None, dummy_video=None):
            return super().forward(input_ids, labels, pixel_values_videos=pixel_values_videos,
                                   sound_features=sound_features, sound_mask=sound_mask, skip=skip)

    tnl.NemotronSFTData = ExplicitAudioData
    tnl.collate = collate
    tnl.scatter_media = scatter_media
    tnl.SFTWrapper = SFTWrapper
    tnl.logger.info("nemotron_explicit_audio installed (audio-only multi-turn rows + dummy vision keepalive)")
