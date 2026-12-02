#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Nemotron-3-Nano-Omni-30B-A3B-Reasoning (BF16) vLLM client backend for the OmniStream eval harness.

Purpose
-------
Lets the evaluation harness (`eval.harness` registry -> `eval.models.backends`, used by the campaign runner
`eval.generate.campaign` and the streaming runner `eval.generate.streaming`) evaluate
`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` with the SAME conversations, frame budgets and
output contract as the Qwen3-Omni-30B-A3B runs. Scoring is untouched: this module only returns the
final user-visible answer string, exactly like the Qwen backends do.

Design decisions
----------------
* Serving: the eval job starts one `vllm serve` per GPU (TP1, `serve_nemotron.sh`); this process is a
  stdlib HTTP client (no GPU, no weights). `NEMOTRON_VLLM_URLS` lists the servers; each client process
  pins itself to `urls[shard_index % n]` (shard index from `--shard_index` in argv) and fails over to
  the next server on connection errors.
* Two modes, selected by the registry entry's `extra["thinking"]`: instruct (`enable_thinking=false`,
  greedy, `QWEN_MAX_NEW_TOKENS` / 256 tokens like the Qwen3-Omni runs; the evaluation's
  `nemotron3_nano_omni_vllm` entry) and thinking (`enable_thinking=true`, T=0.6 / top_p=0.95 / top_k=20,
  `QWEN_THINKING_MAX_NEW_TOKENS` / 8192, per-prompt seed from `QWEN_THINKING_SEED`, and an appended
  step-by-step instruction; not used by the reported evaluation). Reasoning is budget-controlled inside
  that total (NVIDIA's mechanism: `reasoning_budget` 6144 announced in the prompt, vLLM forces
  `</think>` after 6144 + 512 tokens), which leaves room for the answer. Only the text after `</think>` is
  returned; an unclosed trace returns "" (`think_closed=False`).
* Frames: each video block's own `fps` / `max_frames` (what Qwen's `qwen_omni_utils` reads) are turned
  into an exact frame count with `qwen_omni_utils.smart_nframes` on the decord frame count / fps, and
  sent as per-request `media_io_kwargs.video.num_frames` (fps=-1 disables vLLM's own fps cap), so
  Nemotron sees the same number of uniformly spaced frames as Qwen. Frame resolution is Nemotron's
  native video size (1024 patches per frame, aspect kept; 2-frame tubelets -> 256 tokens per pair);
  Qwen's 448x224 pixel cap is not applied. EVS video-token pruning is disabled server-side.
* Audio in video: when the harness asks for it (`use_aiv`) and the clip has an audio stream, the
  request sets `mm_processor_kwargs.use_audio_in_video=true` (the model's native AV path: vLLM decodes
  the track and places it right after the video). Silent clips are sent visual-only. With
  `NEMOTRON_AIV_MODE=explicit` the track is instead extracted (ffmpeg, 16 kHz mono, last
  `NEMOTRON_AUDIO_MAX_S`=600 s) and sent as a separate audio block right after the video.
  OmniMMI uses explicit: its 15-35 min clips exceed vLLM's 600 s audio-decode cap.
* Context overflow (HTTP 400) halves the frames down to `NEMOTRON_MIN_FRAMES`; HTTP 5xx / connection
  errors retry `NEMOTRON_VLLM_RETRIES` times.

Usage
-----
    # in the eval job (see eval/models/serve_nemotron.sh and eval/models/nemotron_servers.sh):
    NEMOTRON_VLLM_URLS=http://127.0.0.1:40000/v1,http://127.0.0.1:40001/v1 ...
    client, _ = nemotron_vllm_load(spec)            # registry entry nemotron3_nano_omni_vllm
    backend = make_backend(client, None, spec.name, harness)   # harness = eval.harness
    answer = backend.generate(conversation, use_aiv=True)
    traces = backend.pop_reasoning_traces()
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from typing import Any

logger = logging.getLogger(__name__)

SERVED_MODEL = "nemotron3_nano_omni"
THINK_CLOSE = "</think>"
# Step-by-step instruction appended to the last user turn in thinking mode.
THINKING_INSTRUCTION = (
    "Analyze the available audio and visual evidence step by step. "
    "After reasoning, give a concise final answer to the user's latest question."
)
_CONTEXT_RE = re.compile(r"context length|too long|maximum.*(tokens|length)|exceeds|longer than", re.I)
_AUDIO_ERR_RE = re.compile(r"audio", re.I)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# =========================================================================================
# Media helpers
# =========================================================================================

_PROBE_CACHE: dict[str, dict[str, Any]] = {}


def _probe_video(path: str) -> dict[str, Any]:
    """Return {frames, fps, has_audio} for a clip (decord frame count/fps like Qwen; PyAV for audio)."""
    if path in _PROBE_CACHE:
        return _PROBE_CACHE[path]
    info: dict[str, Any] = {"frames": None, "fps": None, "has_audio": None}
    try:
        import decord

        reader = decord.VideoReader(path, num_threads=1)
        info["frames"] = len(reader)
        info["fps"] = float(reader.get_avg_fps() or 0) or None
    except Exception as error:  # vLLM's own loader will decide; keep the server default
        logger.warning("decord could not read %s: %s", path, error)
    try:
        import av

        with av.open(path) as container:
            info["has_audio"] = len(container.streams.audio) > 0
    except Exception as error:
        logger.warning("PyAV could not probe audio of %s: %s", path, error)
    _PROBE_CACHE[path] = info
    return info


def _fallback_smart_nframes(ele: dict[str, Any], total_frames: int, video_fps: float) -> int:
    """Replica of qwen_omni_utils.v2_5 smart_nframes (FRAME_FACTOR 2, FPS_MIN_FRAMES 4)."""
    import math

    factor = 2
    fps = float(ele.get("fps", 2.0))
    min_frames = math.ceil(int(ele.get("min_frames", 4)) / factor) * factor
    max_frames = math.floor(int(ele.get("max_frames", min(768, total_frames))) / factor) * factor
    nframes = total_frames / video_fps * fps
    nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
    return int(math.floor(nframes / factor) * factor)


def qwen_frame_count(path: str, fps: float, max_frames: int) -> int | None:
    """Number of frames Qwen's `qwen_omni_utils` would sample for this clip, or None if unknown."""
    info = _probe_video(path)
    total, video_fps = info["frames"], info["fps"]
    if not total or not video_fps:
        return None
    ele = {"fps": float(fps), "max_frames": int(max_frames)}
    try:
        from qwen_omni_utils.v2_5.vision_process import smart_nframes

        n = int(smart_nframes(ele, total_frames=int(total), video_fps=float(video_fps)))
    except ImportError:
        n = _fallback_smart_nframes(ele, int(total), float(video_fps))
    except ValueError:  # clip shorter than FRAME_FACTOR frames
        n = int(total)
    return max(1, n)


def _extract_wav_16k(clip: str, cache_dir: str, max_s: float = 0.0) -> str | None:
    """Cached mono 16 kHz WAV of `clip`'s audio track (explicit AIV mode), or None if silent.

    `max_s` > 0 keeps only the last `max_s` seconds (the most recent audio before the question).
    """
    os.makedirs(cache_dir, exist_ok=True)
    real = os.path.realpath(clip)
    try:
        stat = os.stat(real)
        ident = f"{real}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        ident = real
    stem = os.path.splitext(os.path.basename(clip))[0]
    tail = f"__tail{int(max_s)}s" if max_s > 0 else ""
    wav = os.path.join(cache_dir, f"{stem}__{hashlib.sha256(ident.encode()).hexdigest()[:12]}{tail}__16k.wav")
    if os.path.exists(wav) and os.path.getsize(wav) > 0:
        return wav
    tmp = f"{wav}.tmp{os.getpid()}.wav"
    seek = ["-sseof", f"-{max_s:.3f}"] if max_s > 0 else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, "-i", clip, "-vn", "-ac", "1", "-ar", "16000", tmp],
                   check=False)
    if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, wav)
        return wav
    if os.path.exists(tmp):
        os.remove(tmp)
    return None


def compact_video(clip: str, num_frames: int, cache_dir: str) -> str | None:
    """Small mp4 holding exactly the `num_frames` frames vLLM would sample from a huge clip.

    vLLM's OpenCV loader reads the whole file into a BytesIO; on OmniMMI's 1-2.7 GiB clips its FFmpeg
    stream reader segfaulted the API server (avio_seek in avformat_open_input).
    Frames are the same uniform `np.linspace(0, total - 1, n, dtype=int)` indices, re-encoded (x264 crf 12,
    long side <= 1280) at fps = 1 / frame spacing, so the server samples all of them and its per-frame
    timestamps (index x 1/fps) match the original sampling times to within rounding.
    """
    import numpy as np

    os.makedirs(cache_dir, exist_ok=True)
    real = os.path.realpath(clip)
    stat = os.stat(real)
    key = hashlib.sha256(f"{real}:{stat.st_size}:{stat.st_mtime_ns}:{num_frames}".encode()).hexdigest()[:16]
    out = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(clip))[0]}__{key}__n{num_frames}.mp4")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    try:
        import decord

        reader = decord.VideoReader(clip, num_threads=1)
        total = len(reader)
        src_fps = float(reader.get_avg_fps() or 0) or 30.0
        n = max(1, min(int(num_frames), total))
        idx = np.linspace(0, total - 1, n, dtype=int)
        frames = reader.get_batch(idx.tolist()).asnumpy()
    except Exception as error:
        logger.warning("could not compact %s: %s", clip, error)
        return None
    h, w = frames.shape[1:3]
    spacing = (idx[-1] - idx[0]) / max(1, n - 1) / src_fps if n > 1 else 1.0
    fps = 1.0 / max(spacing, 1e-3)
    scale = min(1.0, 1280.0 / max(h, w))
    vf = ["-vf", f"scale={int(w * scale) // 2 * 2}:{int(h * scale) // 2 * 2}"] if scale < 1.0 else []
    tmp = f"{out}.tmp{os.getpid()}.mp4"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
         "-i", "-", *vf, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-an", tmp],
        input=np.ascontiguousarray(frames).tobytes(), check=False,
    )
    if proc.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, out)
        return out
    if os.path.exists(tmp):
        os.remove(tmp)
    return None


# =========================================================================================
# Client
# =========================================================================================


def _shard_index() -> int:
    """This process's shard index (from `--shard_index N` in argv), else its pid."""
    value = os.environ.get("NEMOTRON_SHARD_INDEX")
    if value is not None:
        return int(value)
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == "--shard_index" and i + 1 < len(argv):
            return int(argv[i + 1])
        if arg.startswith("--shard_index="):
            return int(arg.split("=", 1)[1])
    return os.getpid()


class NemotronVLLMClient:
    """Handle for the job's `vllm serve` endpoints, used in place of the transformers model.

    Stdlib only (urllib), proxies bypassed (all endpoints are localhost).

    Example:
        client = NemotronVLLMClient(["http://127.0.0.1:40000/v1"])
        body = client.chat({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    """

    def __init__(self, urls: list[str], timeout: float | None = None) -> None:
        import urllib.request

        if not urls:
            raise ValueError("no Nemotron vLLM URLs")
        self.urls = [u.rstrip("/") for u in urls]
        self.timeout = float(timeout or _env("NEMOTRON_VLLM_TIMEOUT", "3600"))
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.primary = _shard_index() % len(self.urls)
        self.model = _env("NEMOTRON_VLLM_MODEL", "") or self._get(self.urls[self.primary], "/models")["data"][0]["id"]
        self.extra: dict[str, Any] = {}
        self.model_path = ""

    def _get(self, url: str, route: str) -> dict[str, Any]:
        with self.opener.open(url + route, timeout=60) as response:
            return json.loads(response.read())

    def chat(self, body: dict[str, Any], attempt: int = 0) -> dict[str, Any]:
        """POST /chat/completions to this shard's server (next server on later attempts)."""
        import urllib.request

        url = self.urls[(self.primary + attempt) % len(self.urls)]
        request = urllib.request.Request(
            url + "/chat/completions",
            data=json.dumps({"model": self.model, **body}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=self.timeout) as response:
            return json.loads(response.read())


def nemotron_vllm_load(spec: Any) -> tuple[NemotronVLLMClient, None]:
    """Connect to the job's Nemotron vLLM servers (NEMOTRON_VLLM_URLS, comma-separated)."""
    raw = _env("NEMOTRON_VLLM_URLS", "") or _env("NEMOTRON_VLLM_URL", "")
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    if not urls:
        raise RuntimeError("nemotron3_nano_omni_vllm needs NEMOTRON_VLLM_URLS (e.g. http://127.0.0.1:40000/v1)")
    client = NemotronVLLMClient(urls)
    client.extra = dict(getattr(spec, "extra", {}) or {})
    client.model_path = str(getattr(spec, "model_path", "") or "")
    logger.info(
        "Nemotron vLLM endpoints %s (primary %s) serving %s (model_path=%s, thinking=%s)",
        client.urls, client.urls[client.primary], client.model, spec.model_path, client.extra.get("thinking"),
    )
    return client, None


# =========================================================================================
# Generation
# =========================================================================================


def split_nemotron_output(raw: str, thinking: bool) -> tuple[str, str, bool]:
    """Return `(reasoning, answer, closed)`.

    The thinking template pre-fills `<think>\\n`, so a completion is `reasoning</think>answer`; one
    without `</think>` never closed (budget exhausted) and has no scoreable answer. Instruct
    completions are the answer itself (any stray `<think>...</think>` prefix is dropped).
    """
    text = str(raw or "")
    if THINK_CLOSE in text:
        reasoning, answer = text.rsplit(THINK_CLOSE, 1)
        return reasoning.replace("<think>", "").strip(), answer.strip(), True
    if thinking:
        return text.replace("<think>", "").strip(), "", False
    return "", text.replace("<think>", "").strip(), True


def build_request(
    client: NemotronVLLMClient,
    conversation: list[dict[str, Any]],
    use_aiv: bool,
    *,
    default_fps: float,
    default_max_frames: int,
    aiv_mode: str,
    wav_cache: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map harness content blocks to OpenAI chat messages. Returns (messages, media_info).

    System / assistant contents are sent as plain strings (the server runs with
    `--chat-template-content-format string`, which the Nemotron template needs: it renders a
    list-valued system message as its Python repr).
    """
    info: dict[str, Any] = {"videos": [], "audios": 0, "aiv": "off"}
    messages: list[dict[str, Any]] = []
    videos_with_audio, videos_silent = 0, 0
    for message in conversation:
        role = message["role"]
        content = message.get("content")
        if isinstance(content, str) or role != "user":
            if isinstance(content, list):
                text = "".join(str(b.get("text") or "") for b in content if b.get("type") == "text")
            else:
                text = str(content or "")
            messages.append({"role": role, "content": text})
            continue
        parts: list[dict[str, Any]] = []
        for block in content or []:
            kind = block.get("type")
            if kind == "video":
                clip = str(block.get("video") or block.get("path"))
                fps = float(block.get("fps") or default_fps)
                max_frames = int(block.get("max_frames") or default_max_frames)
                probe = _probe_video(clip)
                want_audio = bool(use_aiv and block.get("has_audio", True))
                has_audio = bool(want_audio and probe["has_audio"])
                n_frames = qwen_frame_count(clip, fps, max_frames)
                served = clip
                large = os.path.getsize(clip) > float(_env("NEMOTRON_COMPACT_VIDEO_MB", "256")) * 2**20
                if large and n_frames:
                    if aiv_mode == "native" and has_audio:
                        # The compact copy has no audio track: this request carries the track explicitly.
                        return build_request(
                            client, conversation, use_aiv, default_fps=default_fps, default_max_frames=default_max_frames,
                            aiv_mode="explicit", wav_cache=wav_cache,
                        )
                    served = compact_video(clip, n_frames, os.path.join(wav_cache, "compact")) or clip
                info["videos"].append(
                    {"path": clip, "fps": fps, "max_frames": max_frames, "frames": n_frames,
                     "src_frames": probe["frames"], "src_fps": probe["fps"], "audio": has_audio, "compact": served != clip}
                )
                parts.append({"type": "video_url", "video_url": {"url": "file://" + os.path.abspath(served)}})
                if has_audio:
                    videos_with_audio += 1
                    if aiv_mode == "explicit":
                        wav = _extract_wav_16k(clip, wav_cache, float(_env("NEMOTRON_AUDIO_MAX_S", "600")))
                        if wav:
                            parts.append({"type": "audio_url", "audio_url": {"url": "file://" + wav}})
                            info["audios"] += 1
                elif want_audio:
                    videos_silent += 1
            elif kind == "audio":
                path = str(block.get("audio") or block.get("path"))
                parts.append({"type": "audio_url", "audio_url": {"url": "file://" + os.path.abspath(path)}})
                info["audios"] += 1
            elif kind == "text":
                parts.append({"type": "text", "text": str(block.get("text") or "")})
            else:
                raise ValueError(f"unsupported content block for Nemotron vLLM: {kind}")
        messages.append({"role": "user", "content": parts})
    if aiv_mode == "native" and videos_with_audio:
        if videos_silent:
            # Mixed silent / audible clips in one request: native AIV needs one track per video, so
            # this request falls back to explicit 16 kHz tracks after the audible videos.
            return build_request(
                client, conversation, use_aiv, default_fps=default_fps, default_max_frames=default_max_frames,
                aiv_mode="explicit", wav_cache=wav_cache,
            )
        info["aiv"] = "native"
    elif aiv_mode == "explicit" and videos_with_audio:
        info["aiv"] = "explicit"
    return messages, info


def generate_nemotron_turn(
    client: NemotronVLLMClient,
    conversation: list[dict[str, Any]],
    use_aiv: bool,
    *,
    thinking: bool,
    max_new_tokens: int,
    seed: int,
    default_fps: float,
    default_max_frames: int,
    aiv_mode: str,
    wav_cache: str,
    reasoning_budget: int = 0,
    reasoning_grace: int = 0,
) -> dict[str, Any]:
    """One chat completion through the job's vLLM servers; returns a trace dict with `answer`."""
    import urllib.error

    if thinking:
        conversation = copy.deepcopy(conversation)
        for message in reversed(conversation):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, list):
                content.append({"type": "text", "text": "\n\n" + THINKING_INSTRUCTION})
            elif isinstance(content, str):
                message["content"] = content + "\n\n" + THINKING_INSTRUCTION
            break
    messages, info = build_request(
        client, conversation, use_aiv,
        default_fps=default_fps, default_max_frames=default_max_frames, aiv_mode=aiv_mode, wav_cache=wav_cache,
    )
    frames = [v["frames"] for v in info["videos"] if v["frames"]]
    num_frames = min(frames) if frames else None
    min_frames = int(_env("NEMOTRON_MIN_FRAMES", "8"))
    retries = int(_env("NEMOTRON_VLLM_RETRIES", "5"))
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if thinking:
        digest = hashlib.sha256((json.dumps(conversation, sort_keys=True, default=str) + f":{seed}").encode()).digest()
        body.update({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0,
                     "seed": int.from_bytes(digest[:4], "big")})
        if reasoning_budget > 0:
            # NVIDIA's budget-controlled reasoning inside the total token budget: the template appends
            # "{thinking token budget: N}" to the last user turn and vLLM forces </think> after N + grace
            # reasoning tokens (server --reasoning-config), leaving the rest of max_tokens for the answer.
            body["chat_template_kwargs"]["reasoning_budget"] = int(reasoning_budget)
            body["thinking_token_budget"] = int(reasoning_budget + reasoning_grace)
    else:
        # temperature 0 = greedy; explicit values override the checkpoint's sampling generation_config.
        body.update({"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0})
    aiv = info["aiv"]
    attempt = 0
    while True:
        if info["videos"]:
            video_kwargs: dict[str, Any] = {"fps": -1}
            if num_frames:
                video_kwargs["num_frames"] = int(num_frames)
            body["media_io_kwargs"] = {"video": video_kwargs}
        if aiv == "native":
            body["mm_processor_kwargs"] = {"use_audio_in_video": True}
        else:
            body.pop("mm_processor_kwargs", None)
        t0 = time.time()
        try:
            response = client.chat(body, attempt)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:2000]
            if error.code == 400 and _CONTEXT_RE.search(detail) and num_frames and num_frames > min_frames:
                num_frames = max(min_frames, (num_frames // 2) // 2 * 2)
                logger.warning("Nemotron prompt too long; retrying with %d frames", num_frames)
                continue
            if error.code == 400 and aiv == "native" and _AUDIO_ERR_RE.search(detail):
                logger.warning("Nemotron native audio-in-video rejected (%s); retrying visual-only", detail[:200])
                aiv = "failed_visual_only"
                continue
            if error.code >= 500 and attempt < retries:
                attempt += 1
                logger.warning("Nemotron vLLM HTTP %d (attempt %d/%d): %s", error.code, attempt, retries, detail[:300])
                time.sleep(min(60, 5 * attempt))
                continue
            raise RuntimeError(f"Nemotron vLLM HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt < retries:
                attempt += 1
                logger.warning("Nemotron vLLM request failed (attempt %d/%d): %s", attempt, retries, error)
                time.sleep(min(60, 5 * attempt))
                continue
            raise
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        usage = response.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reasoning, answer, closed = split_nemotron_output(raw, thinking)
        return {
            "raw_completion": raw,
            "reasoning": reasoning,
            "answer": answer,
            "closed": closed,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": completion_tokens,
            "hit_max_new_tokens": choice.get("finish_reason") == "length" or completion_tokens >= max_new_tokens,
            "num_frames_requested": num_frames,
            "media": {**info, "aiv": aiv},
            "generate_s": round(time.time() - t0, 2),
        }


class NemotronBackend:
    """Harness backend (the `eval.models.backends` interface of both runners) for Nemotron-3-Nano-Omni.

    Example:
        client, _ = nemotron_vllm_load(spec)
        backend = NemotronBackend(client, "nemotron3_nano_omni_vllm", thinking=False, fps=2.0, max_frames=45)
        answer = backend.generate(conversation, use_aiv=True)
        traces = backend.pop_reasoning_traces()
    """

    # Rows carry per-turn `reasoning_traces` (raw completion, token counts, frames) in both modes;
    # merge / score / Grader B read only the answers.
    thinking = True

    def __init__(self, client: NemotronVLLMClient, name: str, *, thinking: bool, fps: float, max_frames: int) -> None:
        self.model = client
        self.name = name
        self.thinking_mode = bool(thinking)
        default_tokens = "8192" if self.thinking_mode else "256"
        self.max_new_tokens = int(
            _env("QWEN_THINKING_MAX_NEW_TOKENS" if self.thinking_mode else "QWEN_MAX_NEW_TOKENS", default_tokens)
        )
        self.seed = int(_env("QWEN_THINKING_SEED", "1337"))
        # Thinking mode only: the reasoning is budgeted inside the same 8192-token total (6144 announced
        # + 512 grace before vLLM forces </think>), which leaves room for the answer after </think>.
        # 0 disables the budget (plain cap).
        self.reasoning_budget = int(_env("NEMOTRON_REASONING_BUDGET", "6144")) if self.thinking_mode else 0
        self.reasoning_grace = int(_env("NEMOTRON_REASONING_GRACE", "512")) if self.thinking_mode else 0
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.aiv_mode = _env("NEMOTRON_AIV_MODE", "native")
        if self.aiv_mode not in ("native", "explicit"):
            raise ValueError(f"NEMOTRON_AIV_MODE must be native|explicit, got {self.aiv_mode!r}")
        self.wav_cache = _env(
            "NEMOTRON_WAV_CACHE", os.path.join(_env("EXPLICIT_AUDIO_WAV_CACHE", "/tmp/wav_cache_explicit"), "nemotron16k")
        )
        self._traces: list[dict[str, Any]] = []
        self.generation_config: dict[str, Any] = {
            "backend": "vllm_openai",
            "weights": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 (bf16)",
            "served_model": client.model,
            "enable_thinking": self.thinking_mode,
            "decoding": "thinking_sample" if self.thinking_mode else "greedy",
            "do_sample": self.thinking_mode,
            "max_tokens": self.max_new_tokens,
            "chat_template": "model_native (content_format=string)",
            "video_fps": self.fps,
            "max_video_frames": self.max_frames,
            "video_frames_rule": "qwen_omni_utils.smart_nframes(decord frames/fps) -> media_io_kwargs.num_frames",
            "video_resolution": "nemotron_native_1024_patches_per_frame_tubelet2",
            "video_pruning_rate": 0.0,
            "large_clips": f">{_env('NEMOTRON_COMPACT_VIDEO_MB', '256')} MiB: sampled frames re-encoded to a compact mp4 + explicit audio",
            "audio_in_video": f"{self.aiv_mode} (silent clips visual-only)"
            + (f"; explicit track = last {_env('NEMOTRON_AUDIO_MAX_S', '600')}s" if self.aiv_mode == "explicit" else ""),
            "judge_uses_final_answer_only": True,
        }
        if self.thinking_mode:
            self.generation_config.update(
                {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0, "seed": self.seed,
                 "prompt": "+stepwise_instruction" + ("+thinking_token_budget_hint" if self.reasoning_budget else ""),
                 "reasoning_budget": self.reasoning_budget,
                 "thinking_token_budget": (self.reasoning_budget + self.reasoning_grace) if self.reasoning_budget else None}
            )
        else:
            self.generation_config.update({"temperature": 0.0})

    def pop_reasoning_traces(self) -> list[dict[str, Any]]:
        traces, self._traces = self._traces, []
        return traces

    def generate(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        trace = generate_nemotron_turn(
            self.model, conversation, use_aiv,
            thinking=self.thinking_mode, max_new_tokens=self.max_new_tokens, seed=self.seed,
            default_fps=self.fps, default_max_frames=self.max_frames, aiv_mode=self.aiv_mode, wav_cache=self.wav_cache,
            reasoning_budget=self.reasoning_budget, reasoning_grace=self.reasoning_grace,
        )
        self._traces.append(
            {
                "raw_completion": trace["raw_completion"],
                "reasoning": trace["reasoning"],
                "answer": trace["answer"],
                "think_closed": trace["closed"],
                "reasoning_words": len(trace["reasoning"].split()),
                "answer_words": len(trace["answer"].split()),
                **{k: trace[k] for k in (
                    "finish_reason", "prompt_tokens", "completion_tokens", "hit_max_new_tokens",
                    "num_frames_requested", "media", "generate_s",
                )},
            }
        )
        logger.info(
            "nemotron turn: prompt=%s completion=%s frames=%s aiv=%s closed=%s finish=%s gen=%.1fs",
            trace["prompt_tokens"], trace["completion_tokens"], trace["num_frames_requested"], trace["media"]["aiv"],
            trace["closed"], trace["finish_reason"], trace["generate_s"],
        )
        return trace["answer"]


def make_backend(model: Any, processor: Any, name: str, base_module: Any) -> NemotronBackend:
    """Construct the backend with the harness module's media defaults (FPS / FPS_MAX_FRAMES)."""
    del processor
    thinking = bool((getattr(model, "extra", {}) or {}).get("thinking", False))
    return NemotronBackend(model, name, thinking=thinking, fps=base_module.DEFAULT_FPS, max_frames=base_module.DEFAULT_MAX_FRAMES)
