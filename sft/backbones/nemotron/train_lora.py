#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoRA SFT of Nemotron-3-Nano-Omni-30B-A3B-Reasoning (BF16) on OmniStream SFT jsonl rows.

Purpose
-------
Our Qwen3-Omni SFT trainer is ms-swift 4.3.2, which has no NemotronH-Omni model/template (and the HF
wrapper's `forward` only handles images). This script trains the same kind of adapter with plain HF
Trainer + PEFT + DeepSpeed ZeRO-3, mirroring the Qwen3-Omni recipe (`qwen3_omni/train.sbatch` /
`worker.sh`): LoRA r16 / alpha 32 / dropout 0, LR 2e-4 cosine, warmup 3%, wd 0, grad-norm 1, micro-batch
1 x grad-accum 8 per GPU, 3 epochs, max length 16384, bf16, gradient checkpointing, vision/audio towers +
projectors frozen, seed 1337, 0.2% held-out rows.

Design decisions
----------------
* Inputs are built to be token-identical to what the evaluation sends to vLLM (`eval/models/nemotron.py`):
  the eval conversation builder (`eval.harness.build_inference_conversation`, FPS=2 /
  FPS_MAX_FRAMES=45 from env), the same frame count rule (`qwen_omni_utils.smart_nframes`) with vLLM's
  uniform `np.linspace(..., dtype=int)` indices, the model chat template with
  `enable_thinking=False` rendered like vLLM's string content format, and native audio-in-video
  (`<so_embedding>` right after `<video>`, the clip's own track at 16 kHz mono). The assistant target
  is the reference answer followed by `<|im_end|>` after the template's `<think></think>` prefill
  (instruct mode, no thinking targets). `--probe` checks this equality against a live vLLM server.
* The HF processor (`processing.py`, trust_remote_code) expands the placeholders (frame labels,
  tubelets, audio token counts) exactly as vLLM does. `SFTWrapper.forward` reproduces the wrapper's
  `generate` embedding path (video tubelets via `extract_video_feature`, Parakeet audio) and runs the
  NemotronH LM with labels.
* LoRA targets (`--targets`): attention q/k/v/o (6 layers), every routed expert's up/down (23 MoE
  layers x 128 experts), the shared expert, and Mamba-2 in_proj/out_proj (23 layers). The fused
  Mamba training kernel reads `out_proj.weight` directly (bypassing a LoRA wrapper), so the
  mem-efficient path is disabled and the Mamba-2 Triton SSD scan from `mamba_ssm` is used with
  `torch` depthwise conv (the HF naive fallback is documented to drift from the kernels).
* MoE layers are ZeRO-3 leaf modules (different ranks route to different experts; per-expert fetch
  would deadlock). Only the adapter is saved (gathered on rank 0) every `--save_steps` and at the end.

Usage
-----
    # 2-GPU probe (prompt parity vs a vLLM render dump, 1 fwd/bwd):
    python sft/backbones/nemotron/train_lora.py --probe --render_json R.json --dataset D.jsonl --output_dir O
    # training (see train.sbatch / worker.sh in this directory):
    torchrun ... sft/backbones/nemotron/train_lora.py --dataset D.jsonl --output_dir O --deepspeed zero3.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("train_nemotron_lora")

from omnistream.paths import setting
from eval import harness as eval_omni_task  # FPS / FPS_MAX_FRAMES read from env at import
from eval.models import nemotron as nb

IGNORE = -100
TARGET_PATTERNS = {
    "attn": r"mixer\.(q_proj|k_proj|v_proj|o_proj)",
    "experts": r"mixer\.experts\.\d+\.(up_proj|down_proj)",
    "shared": r"mixer\.shared_experts\.(up_proj|down_proj)",
    "mamba": r"mixer\.(in_proj|out_proj)",
}


# =========================================================================================
# Data
# =========================================================================================


STRAY_SENTINEL = "<SPECIAL_30>"  # unused single special token; swapped back to <so_embedding> after processing


def render_text_content(parts: list[dict[str, Any]], aiv: str) -> str:
    """User content as vLLM's string chat-content format builds it (placeholders first, then text).

    With native audio-in-video, vLLM's chat parser registers an extra audio placeholder for every video
    (`parse_video` -> `_add_placeholder("audio")`), so the string becomes `<video>\n<so_embedding>...`;
    the model processor then injects the real audio context right after `<video>` and the parser's
    `<so_embedding>` stays in the prompt as one bare token (checked against a vLLM render dump).
    """
    placeholders: list[str] = []
    texts: list[str] = []
    for part in parts:
        kind = part["type"]
        if kind == "video_url":
            placeholders.append("<video>")
            if aiv == "native":
                placeholders.append("<so_embedding>")
        elif kind == "audio_url":
            placeholders.append("<so_embedding>")
        elif kind == "text":
            texts.append(part["text"])
    # vLLM counts placeholders per string (Counter, first-seen order) and prepends the missing ones.
    ordered: list[str] = []
    for token in dict.fromkeys(placeholders):
        ordered += [token] * placeholders.count(token)
    text = "\n".join(texts)
    return "\n".join(ordered + [text]) if text else "\n".join(ordered)


def load_audio_track_16k(path: str) -> np.ndarray | None:
    """Mono 16 kHz float32 waveform of a clip's audio track (PyAV, like vLLM's load_audio_pyav)."""
    import av

    try:
        container = av.open(path)
    except Exception:
        return None
    with container:
        if not container.streams.audio:
            return None
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return None
    return np.concatenate(chunks).astype(np.float32)


def load_frames(path: str, num_frames: int) -> tuple[np.ndarray, list[int], float, int]:
    """Decode `num_frames` uniformly spaced RGB frames (vLLM's opencv-backend index rule)."""
    import decord

    reader = decord.VideoReader(path, num_threads=1)
    total = len(reader)
    fps = float(reader.get_avg_fps() or 0) or 30.0
    n = max(1, min(int(num_frames), total))
    idx = list(range(total)) if n == total else np.linspace(0, total - 1, n, dtype=int).tolist()
    frames = reader.get_batch(idx).asnumpy()  # T,H,W,C uint8
    return frames, idx, fps, total


class NemotronSFTData:
    """Lazy row -> model inputs (text expansion + pixels + audio features) for one SFT jsonl.

    Example:
        data = NemotronSFTData(rows, processor, max_length=16384)
        item = data[0]   # input_ids, labels, pixel_values_videos, sound_features, sound_mask
    """

    def __init__(self, rows: list[dict[str, Any]], processor: Any, max_length: int, aiv: str = "native") -> None:
        from transformers import ParakeetFeatureExtractor

        self.rows = rows
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.aiv = aiv
        self.feature_extractor = ParakeetFeatureExtractor(sampling_rate=16000, feature_size=128)

    def __len__(self) -> int:
        return len(self.rows)

    def prompt_and_media(self, row: dict[str, Any]) -> dict[str, Any]:
        """The eval-identical prompt text (+ media decisions) for one row."""
        conversation = eval_omni_task.build_inference_conversation(row)
        messages, info = nb.build_request(
            None, conversation, True, default_fps=eval_omni_task.DEFAULT_FPS,
            default_max_frames=eval_omni_task.DEFAULT_MAX_FRAMES, aiv_mode=self.aiv, wav_cache="/tmp/nemotron_train_wav",
        )
        rendered = [
            {"role": m["role"], "content": render_text_content(m["content"], info["aiv"]) if isinstance(m["content"], list) else m["content"]}
            for m in messages
        ]
        prompt = self.tokenizer.apply_chat_template(rendered, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        has_audio = info["aiv"] == "native"
        if has_audio:
            # vLLM's NanoNemotronVL processor injects the audio context right after each audible <video>;
            # the parser's own placeholder (now the next <so_embedding>) is left unexpanded by vLLM, so
            # it becomes a sentinel here and is turned back into a bare <so_embedding> id after the HF
            # processor has expanded the real one.
            head, *rest = prompt.split("<video>")
            rest = [part.replace("<so_embedding>", STRAY_SENTINEL, 1) for part in rest]
            prompt = head + "".join("<video><so_embedding>" + part for part in rest)
        video = info["videos"][0] if info["videos"] else None
        return {"prompt": prompt, "video": video, "has_audio": has_audio}

    def __getitem__(self, i: int) -> dict[str, Any] | None:
        from transformers.video_utils import VideoMetadata

        row = self.rows[i]
        meta = self.prompt_and_media(row)
        answer = eval_omni_task.get_reference_answer(row)
        target = answer.strip() + "<|im_end|>"
        kwargs: dict[str, Any] = {}
        if meta["video"] is not None:
            from PIL import Image

            frames, idx, fps, total = load_frames(meta["video"]["path"], meta["video"]["frames"] or 64)
            # The remote image processor's video mode reads `img.width/height`: one flat list of PIL frames.
            kwargs["videos"] = [Image.fromarray(frame) for frame in frames]
            kwargs["videos_kwargs"] = {"video_metadata": VideoMetadata(total_num_frames=total, fps=fps, frames_indices=idx)}
        wave = None
        if meta["has_audio"]:
            wave = load_audio_track_16k(meta["video"]["path"])
            if wave is None:
                return None
            kwargs["audio"] = [wave]
        enc = self.processor(text=[meta["prompt"] + target], return_tensors="pt", **kwargs)
        input_ids = enc["input_ids"][0]
        sentinel = self.tokenizer.convert_tokens_to_ids(STRAY_SENTINEL)
        input_ids = torch.where(input_ids == sentinel, torch.full_like(input_ids, self.processor.audio_token_id), input_ids)
        if input_ids.shape[0] > self.max_length:
            return None
        n_target = len(self.tokenizer(target, add_special_tokens=False)["input_ids"])
        labels = torch.full_like(input_ids, IGNORE)
        labels[-n_target:] = input_ids[-n_target:]
        item: dict[str, Any] = {"input_ids": input_ids, "labels": labels, "row_index": i}
        if "pixel_values_videos" in enc:
            item["pixel_values_videos"] = enc["pixel_values_videos"]
        if wave is not None:
            feats = self.feature_extractor([wave], sampling_rate=16000, return_tensors="pt")
            item["sound_features"] = feats["input_features"]
            item["sound_mask"] = feats.get("attention_mask")
        return item


def collate(batch: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Micro-batch of one sample (the wrapper's video path requires batch size 1)."""
    items = [b for b in batch if b is not None]
    if not items:
        return {"skip": torch.tensor(1)}
    item = items[0]
    out = {"input_ids": item["input_ids"][None], "labels": item["labels"][None]}
    for key in ("pixel_values_videos", "sound_features", "sound_mask"):
        if item.get(key) is not None:
            out[key] = item[key]
    return out


# =========================================================================================
# Model
# =========================================================================================


def scatter_media(base: Any, flat: torch.Tensor, ids: torch.Tensor, pixel_values_videos=None, sound_features=None,
                  sound_mask=None) -> torch.Tensor:
    """Fill video / audio placeholder rows of `flat` (N, C) like the wrapper's `generate` (no EVS).

    Audio fills the first K `<so_embedding>` positions (K = encoder outputs); a later bare
    `<so_embedding>` (vLLM's chat-parser placeholder, see `render_text_content`) keeps its token
    embedding, exactly as in vLLM where only the processed audio range is replaced.
    """
    device = flat.device
    C = flat.shape[-1]
    flat = flat.clone()
    if pixel_values_videos is not None:
        video = base.extract_video_feature(pixel_values_videos.to(device=device, dtype=torch.bfloat16))
        mask = ids.to(device) == base.img_context_token_id
        flat[mask] = video.reshape(-1, C).to(device=device, dtype=flat.dtype)
    if sound_features is not None:
        sound = base.extract_sound_feature(
            sound_features.to(device=device, dtype=torch.bfloat16), None if sound_mask is None else sound_mask.to(device)
        ).reshape(-1, C)
        positions = (ids.to(device) == base.sound_context_token_id).nonzero().flatten()
        if positions.numel() < sound.shape[0]:
            raise RuntimeError(f"sound tokens {positions.numel()} < encoder outputs {sound.shape[0]}")
        flat[positions[: sound.shape[0]]] = sound.to(device=device, dtype=flat.dtype)
    return flat


class SFTWrapper(torch.nn.Module):
    """Root module for Trainer/DeepSpeed: the wrapper's generate-time embedding path + LM loss.

    Example:
        wrapper = SFTWrapper(peft_model)
        loss = wrapper(input_ids=ids, labels=labels, pixel_values_videos=pv)["loss"]
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model  # PeftModel(NemotronH_Nano_Omni_Reasoning_V3)
        self._calls = 0
        self._last = time.time()
        self._log = int(os.environ.get("RANK", "0")) == 0

    def _base(self) -> Any:
        return self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model

    def forward(self, input_ids, labels, pixel_values_videos=None, sound_features=None, sound_mask=None, skip=None):
        base = self._base()
        lm = base.language_model
        embed = lm.get_input_embeddings()
        dtype = embed.weight.dtype if embed.weight.numel() else torch.bfloat16
        device = input_ids.device
        inputs_embeds = embed(input_ids)
        if skip is not None:
            # Empty micro-batch (row dropped for length): zero loss that still touches the graph.
            return {"loss": inputs_embeds.sum() * 0.0}
        B, N, C = inputs_embeds.shape
        with torch.no_grad():  # frozen towers + projectors
            flat = scatter_media(base, inputs_embeds.reshape(B * N, C), input_ids.reshape(B * N),
                                 pixel_values_videos, sound_features, sound_mask)
        embeds = flat.reshape(B, N, C).to(dtype).detach().requires_grad_(True)
        out = lm(inputs_embeds=embeds, labels=labels, use_cache=False)
        self._calls += 1
        if self._log and self.training:
            now = time.time()
            # Time since the previous micro-batch forward = one full fwd+bwd(+optimizer) cycle on this rank.
            logger.info("micro-step %d: seq_len=%d loss=%.4f cycle_s=%.1f", self._calls, N, float(out.loss), now - self._last)
            self._last = now
        return {"loss": out.loss}


def enable_mamba_triton(model: torch.nn.Module) -> int:
    """Route every Mamba-2 mixer through the Triton SSD scan (no fused out_proj); returns #mixers."""
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined

    n = 0
    for module in model.modules():
        if type(module).__name__ == "NemotronHMamba2Mixer":
            mod = sys.modules[type(module).__module__]
            mod.selective_state_update = selective_state_update
            mod.mamba_chunk_scan_combined = mamba_chunk_scan_combined
            mod.mamba_split_conv1d_scan_combined = mamba_split_conv1d_scan_combined
            mod.causal_conv1d_fn = None  # exact torch depthwise conv in cuda_kernels_forward
            mod.is_fast_path_available = True
            module.use_mem_eff_path = False
            n += 1
    return n


def patch_remote_compat(model: torch.nn.Module) -> None:
    """Adapt the remote modeling_nemotron_h.py to the installed transformers 5.12.1.

    The remote code calls `create_causal_mask(input_embeds=..., cache_position=...)`; 5.12.1 takes
    `inputs_embeds` and has no `cache_position` (vLLM does not use this code, so only training needs it).
    """
    import transformers.masking_utils as masking

    def create_causal_mask(config, input_embeds=None, attention_mask=None, cache_position=None, past_key_values=None,
                           position_ids=None, inputs_embeds=None, **kwargs):
        del cache_position
        return masking.create_causal_mask(
            config=config, inputs_embeds=input_embeds if input_embeds is not None else inputs_embeds,
            attention_mask=attention_mask, past_key_values=past_key_values, position_ids=position_ids, **kwargs,
        )

    for module in model.modules():
        if type(module).__name__ == "NemotronHModel":
            sys.modules[type(module).__module__].create_causal_mask = create_causal_mask


def lora_regex(targets: list[str]) -> str:
    alts = "|".join(TARGET_PATTERNS[t] for t in targets)
    return rf"language_model\.backbone\.layers\.\d+\.({alts})"


def build_model(args: argparse.Namespace, device_map: Any = None) -> tuple[torch.nn.Module, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    # The wrapper config defaults the LM to flash_attention_2 (not installed) and the wrapper class only
    # declares FA2 support: the wrapper itself has no attention ("eager" passes the check), the NemotronH
    # LM runs SDPA, and RADIO uses its non-flash (torch SDPA) attention.
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config._attn_implementation = "eager"
    config.llm_config._attn_implementation = "sdpa"
    config.vision_config.use_flash_attn = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=config, trust_remote_code=True, dtype=torch.bfloat16, device_map=device_map,
    )
    logger.info("attention: wrapper=%s lm=%s", model.config._attn_implementation, model.language_model.config._attn_implementation)
    n_mamba = enable_mamba_triton(model)
    patch_remote_compat(model)
    # RADIO's `summary_idxs` buffer is not in the checkpoint (load report: MISSING), so transformers leaves it
    # uninitialized; the ViT forward indexes with it (summary tokens, unused by Nemotron) and garbage values hit
    # a device-side "index out of bounds" assert. Rebuild it as RADIO's __init__ does.
    teachers = (getattr(config.vision_config, "args", None) or {}).get("teachers") or []
    radio = model.vision_model.radio_model
    if getattr(radio, "summary_idxs", None) is not None:
        idx = torch.tensor([i for i, t in enumerate(teachers) if t.get("use_summary", True)], dtype=torch.int64)
        radio.summary_idxs = idx.to(radio.summary_idxs.device)
        logger.info("RADIO summary_idxs set to %s", idx.tolist())
    model.requires_grad_(False)
    config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=lora_regex(args.targets.split(",")),
    )
    peft_model = get_peft_model(model, config)
    lora = [(n, p) for n, p in peft_model.named_parameters() if "lora_" in n]
    trainable = sum(p.numel() for _, p in lora if p.requires_grad)
    groups: dict[str, int] = {}
    for name, _ in lora:
        if ".lora_A." not in name:
            continue
        for key, pattern in TARGET_PATTERNS.items():
            import re

            if re.search(pattern, name):
                groups[key] = groups.get(key, 0) + 1
    logger.info("mamba mixers on triton path: %d; LoRA modules per group %s; trainable params %.1fM",
                n_mamba, groups, trainable / 1e6)
    base = peft_model.get_base_model()
    # The remote NemotronHForCausalLM does not declare support, but its blocks are GradientCheckpointingLayer.
    type(base.language_model).supports_gradient_checkpointing = True
    # Reentrant checkpointing: the non-reentrant variant re-reads ZeRO-3 partitioned weights at recompute
    # time ("Recomputed values ... different metadata"). Reentrant mode needs an input that
    # requires grad -- SFTWrapper marks inputs_embeds.
    base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    base.language_model.config.use_cache = False
    return peft_model, {"lora_modules": groups, "trainable_params": trainable, "mamba_triton": n_mamba}


def check_loaded_weights(peft_model: Any, model_dir: str) -> None:
    """Fail fast unless a few LM / tower tensors equal the checkpoint (guards against a silent random init)."""
    from safetensors import safe_open

    index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    params = dict(peft_model.get_base_model().named_parameters())
    probes = [k for k in ("language_model.backbone.embeddings.weight",
                          "language_model.backbone.layers.5.mixer.q_proj.weight",
                          "language_model.backbone.layers.1.mixer.experts.7.up_proj.weight",
                          "language_model.lm_head.weight") if k in index]
    for key in probes:
        wrapped = key[: -len(".weight")] + ".base_layer.weight"  # PEFT-wrapped Linear
        name = next((c for c in (key, wrapped) if c in params), None)
        if name is None:
            raise RuntimeError(f"no parameter for checkpoint tensor {key}")
        with safe_open(os.path.join(model_dir, index[key]), framework="pt") as reader:
            ref = reader.get_slice(key)[:4]
        got = params[name].detach()[:4].to("cpu", ref.dtype)
        if got.shape != ref.shape or not torch.equal(got, ref):
            raise RuntimeError(f"{key} does not match the checkpoint (random init?)")
    logger.info("checkpoint weights verified on %d probe tensors", len(probes))


def save_adapter(peft_model: Any, output_dir: str, args: argparse.Namespace) -> None:
    """Gather the (ZeRO-3 partitioned) LoRA tensors and write a PEFT adapter dir on rank 0."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    params = [p for n, p in peft_model.named_parameters() if "lora_" in n]
    rank = int(os.environ.get("RANK", "0"))
    try:
        import deepspeed

        ctx = deepspeed.zero.GatheredParameters(params, modifier_rank=None) if any(hasattr(p, "ds_id") for p in params) else None
    except ImportError:
        ctx = None
    if ctx is None:
        import contextlib

        ctx = contextlib.nullcontext()
    with ctx:
        if rank == 0:
            state = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in get_peft_model_state_dict(peft_model).items()}
            os.makedirs(output_dir, exist_ok=True)
            save_file(state, os.path.join(output_dir, "adapter_model.safetensors"), metadata={"format": "pt"})
            peft_model.peft_config["default"].save_pretrained(output_dir)
            json.dump({k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool))},
                      open(os.path.join(output_dir, "train_args.json"), "w"), indent=2)
            logger.info("saved adapter (%d tensors) -> %s", len(state), output_dir)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


# =========================================================================================
# Probe (2 GPUs, single process)
# =========================================================================================


def probe(args: argparse.Namespace, rows: list[dict[str, Any]], processor: Any) -> None:
    data = NemotronSFTData(rows, processor, args.max_length)
    report: dict[str, Any] = {"parity": []}
    render = json.load(open(args.render_json)) if args.render_json else {}
    for key, ref in render.items():
        i = int(key)
        item = data[i]
        if item is None:
            report["parity"].append({"row": i, "error": "dropped"})
            continue
        ids = item["input_ids"].tolist()
        n_prompt = int((item["labels"] == IGNORE).sum())
        prompt_ids = ids[:n_prompt]
        ref_ids = ref["token_ids"]
        first = next((j for j, (a, b) in enumerate(zip(prompt_ids, ref_ids)) if a != b), None)
        entry = {"row": i, "hf_prompt_len": len(prompt_ids), "vllm_prompt_len": len(ref_ids),
                 "equal": prompt_ids == ref_ids, "first_mismatch": first}
        if first is not None or len(prompt_ids) != len(ref_ids):
            j = first if first is not None else min(len(prompt_ids), len(ref_ids))
            tok = processor.tokenizer
            entry["hf_context"] = tok.decode(prompt_ids[max(0, j - 30): j + 30])
            entry["vllm_context"] = tok.decode(ref_ids[max(0, j - 30): j + 30])
        report["parity"].append(entry)
        logger.info("parity row %d: %s", i, {k: v for k, v in entry.items() if "context" not in k})
    t0 = time.time()
    peft_model, info = build_model(args, device_map="auto")
    report.update(info)
    report["load_s"] = round(time.time() - t0, 1)
    wrapper = SFTWrapper(peft_model)
    wrapper.train()
    device = peft_model.get_base_model().language_model.get_input_embeddings().weight.device
    params = [p for n, p in peft_model.named_parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.learning_rate)
    steps = []
    for i in range(args.probe_steps):
        item = data[i]
        if item is None:
            continue
        batch = collate([item])
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        loss = wrapper(**batch)["loss"]
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        steps.append({"row": i, "seq_len": int(batch["input_ids"].shape[1]), "loss": float(loss),
                      "step_s": round(time.time() - t1, 2),
                      "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())]})
        logger.info("probe step %s", steps[-1])
    report["steps"] = steps
    # Teacher-forced agreement with vLLM's greedy answer (same weights, same prompt) on render rows.
    agree = []
    wrapper.eval()
    with torch.no_grad():
        for key, ref in render.items():
            if not ref.get("greedy_token_ids"):
                continue
            i = int(key)
            item = data[i]
            if item is None:
                continue
            n_prompt = int((item["labels"] == IGNORE).sum())
            gen = ref["greedy_token_ids"]
            ids = torch.tensor(item["input_ids"].tolist()[:n_prompt] + gen)[None].to(device)
            base = peft_model.get_base_model()
            with peft_model.disable_adapter():
                embeds = base.language_model.get_input_embeddings()(ids)
                flat = scatter_media(base, embeds.reshape(-1, embeds.shape[-1]), ids.reshape(-1),
                                     item.get("pixel_values_videos"), item.get("sound_features"), item.get("sound_mask"))
                logits = base.language_model(inputs_embeds=flat[None], use_cache=False).logits[0]
            pred = logits[n_prompt - 1: n_prompt - 1 + len(gen)].argmax(-1).tolist()
            agree.append({"row": i, "tokens": len(gen), "argmax_agree": sum(a == b for a, b in zip(pred, gen)) / max(1, len(gen))})
            logger.info("greedy agreement %s", agree[-1])
    report["greedy_agreement"] = agree
    save_adapter(peft_model, os.path.join(args.output_dir, "probe_adapter"), args)
    json.dump(report, open(os.path.join(args.output_dir, "probe_report.json"), "w"), indent=2)
    print("PROBE_REPORT", json.dumps(report))


def render_dump(args: argparse.Namespace, rows: list[dict[str, Any]]) -> None:
    """Ask a live vLLM server for the prompt token ids of the eval request for `--probe_rows` rows."""
    import urllib.request

    url = os.environ["NEMOTRON_VLLM_URLS"].split(",")[0].rstrip("/")
    client = nb.NemotronVLLMClient([url])
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    out = {}
    for i in range(args.probe_rows):
        conversation = eval_omni_task.build_inference_conversation(rows[i])
        messages, info = nb.build_request(
            client, conversation, True, default_fps=eval_omni_task.DEFAULT_FPS,
            default_max_frames=eval_omni_task.DEFAULT_MAX_FRAMES, aiv_mode="native", wav_cache="/tmp/nemotron_train_wav",
        )
        frames = [v["frames"] for v in info["videos"] if v["frames"]]
        body = {"model": client.model, "messages": messages, "max_tokens": 48, "temperature": 0.0, "top_p": 1.0, "top_k": -1,
                "chat_template_kwargs": {"enable_thinking": False}}
        if info["videos"]:
            body["media_io_kwargs"] = {"video": {"fps": -1, **({"num_frames": min(frames)} if frames else {})}}
        if info["aiv"] == "native":
            body["mm_processor_kwargs"] = {"use_audio_in_video": True}
        req = urllib.request.Request(url + "/chat/completions/render", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        rendered = json.loads(opener.open(req, timeout=600).read())
        entry = {"token_ids": rendered["token_ids"], "aiv": info["aiv"], "frames": min(frames) if frames else None}
        if i < args.probe_greedy:
            body["logprobs"] = False
            body["return_token_ids"] = True
            req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            resp = json.loads(opener.open(req, timeout=600).read())
            choice = resp["choices"][0]
            entry["greedy_token_ids"] = choice.get("token_ids") or []
            entry["greedy_finish"] = choice.get("finish_reason")
        out[str(i)] = entry
        logger.info("rendered row %d: %d tokens, aiv=%s, frames=%s, greedy=%d", i, len(entry["token_ids"]), entry["aiv"],
                    entry["frames"], len(entry.get("greedy_token_ids") or []))
    json.dump(out, open(args.render_json, "w"))


# =========================================================================================
# Training
# =========================================================================================


def train(args: argparse.Namespace, rows: list[dict[str, Any]], processor: Any) -> None:
    import deepspeed
    from transformers import Trainer, TrainerCallback, TrainingArguments

    rng = random.Random(args.seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    n_eval = int(round(len(rows) * args.eval_ratio))
    held_out = set(order[:n_eval])
    train_rows = [r for i, r in enumerate(rows) if i not in held_out]
    # Load BEFORE TrainingArguments(deepspeed=...): under HF's ZeRO-3 init path transformers 5.12.1 maps none of
    # the remote LM's checkpoint keys (every language_model.* tensor reported MISSING = random LM).
    # Each rank loads the bf16 model on CPU (page-cache shared) and DeepSpeed partitions it at initialize.
    peft_model, info = build_model(args)
    targs = TrainingArguments(
        output_dir=args.output_dir, per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
        max_grad_norm=1.0, num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True,
        logging_steps=args.logging_steps, save_strategy="no", deepspeed=args.deepspeed, seed=args.seed,
        dataloader_num_workers=args.workers, remove_unused_columns=False, report_to=[],
        gradient_checkpointing=False, ddp_timeout=7200,
    )
    check_loaded_weights(peft_model, args.model)
    moe_cls = {type(m) for m in peft_model.modules() if type(m).__name__ == "NemotronHMoE"}
    deepspeed.utils.set_z3_leaf_modules(peft_model, list(moe_cls))
    wrapper = SFTWrapper(peft_model)
    dataset = NemotronSFTData(train_rows, processor, args.max_length)

    class SaveAdapter(TrainerCallback):
        def on_step_end(self, targs_, state, control, **kwargs):
            if args.save_steps and state.global_step % args.save_steps == 0:
                save_adapter(peft_model, os.path.join(args.output_dir, f"checkpoint-{state.global_step}"), args)

    trainer = Trainer(model=wrapper, args=targs, train_dataset=dataset, data_collator=collate, callbacks=[SaveAdapter()])
    if int(os.environ.get("RANK", "0")) == 0:
        logger.info("train rows %d (held out %d), %s", len(train_rows), n_eval, info)
    trainer.train()
    save_adapter(peft_model, os.path.join(args.output_dir, f"checkpoint-{trainer.state.global_step}"), args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=f"{setting('OMNISTREAM_STORAGE')}/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--targets", default="attn,experts,shared,mamba")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_length", type=int, default=16384)
    parser.add_argument("--save_steps", type=int, default=54)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_ratio", type=float, default=0.002)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--deepspeed", default=None)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--render_dump", action="store_true")
    parser.add_argument("--render_json", default="")
    parser.add_argument("--probe_rows", type=int, default=4)
    parser.add_argument("--probe_greedy", type=int, default=2)
    parser.add_argument("--probe_steps", type=int, default=2)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = [json.loads(line) for line in open(args.dataset) if line.strip()]
    # audio_only: rows with explicit per-turn `audios` and no video (spoken multi-turn conversations)
    # go through explicit_audio.py in this directory; datasets without such rows are untouched.
    # NEMOTRON_EXPLICIT_AUDIO=off disables it.
    if os.environ.get("NEMOTRON_EXPLICIT_AUDIO", "auto") != "off" and any(r.get("audios") for r in rows):
        from sft.backbones.nemotron import explicit_audio

        explicit_audio.install(sys.modules[__name__])
    if args.render_dump:
        render_dump(args, rows)
        return
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    if args.probe:
        probe(args, rows, processor)
        return
    train(args, rows, processor)


if __name__ == "__main__":
    main()
