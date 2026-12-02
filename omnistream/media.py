# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared media helpers: probing, audio windows, loudness, spoken-request mixing and clip rendering.

Used by paper step 5 (speech synthesis and scene mixing) and by export. Everything shells out to ffmpeg/ffprobe
(`OMNISTREAM_FFMPEG` / `OMNISTREAM_FFPROBE`, else PATH) and does the arithmetic in pure Python, so importing this
module needs only the standard library.

Public API
    probe(path) -> {"ok", "duration_s", "has_video", "has_audio"}
    read_wav(path) -> (mono samples in [-1, 1], sample_rate)              PCM16 / PCM32 WAV
    write_wav(path, samples, sample_rate)                                  mono PCM16, atomic
    wav_info(path) -> (duration_s, rms)
    extract_audio(path, start_s, duration_s, sample_rate) -> mono samples  any media with an audio stream
    active_rms_dbfs(samples, sample_rate) -> (dBFS | None, details)        speech-active loudness
    scene_level_dbfs(path, center_s, window_s, ...) -> (dBFS | None, details)
    request_volume(scene_dbfs, speech_dbfs, ...) -> (volume, status, gain_db)
    mix_filter(requests, duration_s, has_background, ...) -> ffmpeg filter graph
    render_mix(video, background, requests, start_s, end_s, out_path, ...) -> error message | None
    rms_db(samples) / audibility_margins(path, spans, background_db)       post-mix audibility check
    extract_frame(video, t_s, out_jpg, width) -> bool

Mixing recipe (paper step 5): each request's gain puts its active speech level `target_offset_db` (3 dB) above the
active scene level measured in a window around the question (20 s), clamped to [-6, +7.5] dB and to a volume factor
in [0.65, 2.4] (factor 1.4 when the scene level cannot be measured). The requests are laid on a silent track with
short fades; the scene audio is ducked by a sidechain compressor keyed on that track (threshold 0.01, ratio 10,
attack 5 ms, release 250 ms), the two are summed and peak limited (0.95).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array
from typing import Any, Callable, Sequence

# Training clip format shared by every component (640x360 letterbox, 2 fps).
VIDEO_FILTER = ("scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                "fps={fps}")


def ffmpeg() -> str:
    return os.environ.get("OMNISTREAM_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"


def ffprobe() -> str:
    return os.environ.get("OMNISTREAM_FFPROBE") or shutil.which("ffprobe") or ""


def probe(path: str) -> dict[str, Any]:
    """Duration and stream types of one media file (ffprobe; falls back to the ffmpeg banner)."""
    if ffprobe():
        cmd = [ffprobe(), "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", path]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            payload = json.loads(res.stdout) if res.returncode == 0 else {}
            duration = float((payload.get("format") or {}).get("duration") or 0.0)
            streams = [s.get("codec_type") for s in payload.get("streams", [])]
            return {"ok": duration > 0, "duration_s": duration, "has_video": "video" in streams,
                    "has_audio": "audio" in streams}
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    try:
        res = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return {"ok": False, "duration_s": 0.0, "has_video": False, "has_audio": False}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", res.stderr)
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    return {"ok": duration > 0, "duration_s": duration, "has_video": "Video:" in res.stderr,
            "has_audio": "Audio:" in res.stderr}


def _pcm(raw: bytes, width: int) -> list[float]:
    if width == 2:
        data, scale = array("h"), 32768.0
    elif width == 4:
        data, scale = array("i"), 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    data.frombytes(raw[: len(raw) - len(raw) % width])
    if sys.byteorder == "big":
        data.byteswap()
    return [v / scale for v in data]


def read_wav(path: str) -> tuple[list[float], int]:
    """Mono samples (channels averaged) and sample rate of a PCM16/PCM32 WAV file."""
    with wave.open(path, "rb") as handle:
        rate, channels, width = handle.getframerate(), handle.getnchannels(), handle.getsampwidth()
        raw = handle.readframes(handle.getnframes())
    values = _pcm(raw, width)
    if channels > 1:
        values = [sum(values[i:i + channels]) / channels for i in range(0, len(values), channels)]
    return values, rate


def write_wav(path: str, samples: Sequence[float], sample_rate: int) -> None:
    """Write mono PCM16 (clipped to [-1, 1]) atomically."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = array("h", (int(max(-1.0, min(1.0, v)) * 32767.0) for v in samples))
    if sys.byteorder == "big":
        data.byteswap()
    tmp = f"{path}.tmp.{os.getpid()}.wav"
    with wave.open(tmp, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data.tobytes())
    os.replace(tmp, path)


def wav_info(path: str) -> tuple[float, float]:
    """(duration_s, RMS) of a WAV file; (0.0, 0.0) when it cannot be read."""
    try:
        samples, rate = read_wav(path)
    except (OSError, EOFError, ValueError, wave.Error):
        return 0.0, 0.0
    if not samples or rate <= 0:
        return 0.0, 0.0
    return len(samples) / float(rate), math.sqrt(sum(v * v for v in samples) / len(samples))


def extract_audio(path: str, start_s: float, duration_s: float, sample_rate: int = 16000,
                  accurate: bool = False) -> list[float]:
    """Mono samples of `[start_s, start_s + duration_s]` of any media file ([] when ffmpeg fails).

    By default ffmpeg seeks in the input (fast). `accurate=True` decodes the audio from the beginning and cuts by
    sample position instead, so the cut matches a full decode of the file sample for sample (ffmpeg's seek can be
    off by the audio encoder delay, about 21 ms for AAC). It is slower on long files but streams, so memory stays
    small.
    """
    if accurate:
        cmd = [ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1"]
        skip = int(round(max(0.0, start_s) * sample_rate)) * 2
        take = int(round(duration_s * sample_rate)) * 2
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
                while skip > 0:
                    chunk = proc.stdout.read(min(skip, 1 << 20))
                    if not chunk:
                        break
                    skip -= len(chunk)
                data = proc.stdout.read(take) if skip <= 0 else b""
                proc.kill()
        except OSError:
            return []
        return _pcm(data, 2) if data else []
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{duration_s:.3f}", "-i", path, "-vn",
           "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1"]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return _pcm(res.stdout, 2) if res.returncode == 0 else []


def active_rms_dbfs(samples: Sequence[float], sample_rate: int) -> tuple[float | None, dict[str, Any]]:
    """Speech-active loudness: median RMS of the active 20 ms frames, in dBFS.

    A frame is active when its RMS is at least max(-45 dBFS, 10% of the loudest frame).
    """
    if not samples or sample_rate <= 0:
        return None, {"reason": "empty_audio"}
    frame = max(1, int(sample_rate * 0.02))
    peak = max(abs(v) for v in samples)
    frames = []
    for offset in range(0, len(samples), frame):
        chunk = samples[offset:offset + frame]
        if chunk:
            frames.append(math.sqrt(sum(v * v for v in chunk) / len(chunk)))
    if not frames:
        return None, {"reason": "empty_frames"}
    threshold = max(10 ** (-45.0 / 20.0), max(frames) * 0.1)
    active = sorted(v for v in frames if v >= threshold)
    if not active:
        return None, {"reason": "no_active_frames", "peak": peak}
    rms = active[len(active) // 2]
    return 20.0 * math.log10(max(rms, 1e-8)), {"duration_s": len(samples) / float(sample_rate),
                                                "active_ratio": len(active) / len(frames), "peak": peak,
                                                "frames": len(frames), "active_frames": len(active)}


def scene_level_dbfs(path: str, center_s: float, window_s: float = 20.0, sample_rate: int = 16000,
                     min_active_ratio: float = 0.02) -> tuple[float | None, dict[str, Any]]:
    """Active scene loudness in the `window_s` window centred on `center_s` (None when not measurable)."""
    samples = extract_audio(path, max(0.0, center_s - window_s / 2.0), window_s, sample_rate)
    if not samples:
        return None, {"reason": "no_audio"}
    level, details = active_rms_dbfs(samples, sample_rate)
    if level is not None and details.get("active_ratio", 0.0) < min_active_ratio:
        return None, {**details, "reason": "too_few_active_frames"}
    return level, details


def request_volume(scene_dbfs: float | None, speech_dbfs: float | None, target_offset_db: float = 3.0,
                   gain_db_bounds: Sequence[float] = (-6.0, 7.5), volume_bounds: Sequence[float] = (0.65, 2.4),
                   default_volume: float = 1.4) -> tuple[float, str, float | None]:
    """Volume factor that puts the request `target_offset_db` above the scene, within the gain/volume bounds."""
    if scene_dbfs is None:
        return default_volume, "missing_source_level", None
    if speech_dbfs is None:
        return default_volume, "missing_tts_level", None
    gain_db = max(gain_db_bounds[0], min(gain_db_bounds[1], scene_dbfs + target_offset_db - speech_dbfs))
    volume = max(volume_bounds[0], min(volume_bounds[1], 10 ** (gain_db / 20.0)))
    return volume, "ok", gain_db


def fade_filter(fade_ms: float, duration_s: float) -> str:
    """`afade` in/out suffix for one request ('' when disabled or the request is too short for two ramps)."""
    if fade_ms <= 0.0 or duration_s <= 0.0:
        return ""
    fade_s = min(fade_ms / 1000.0, duration_s / 4.0)
    if fade_s <= 0.0005:
        return ""
    return (f",afade=t=in:st=0:d={fade_s:.6f}"
            f",afade=t=out:st={max(0.0, duration_s - fade_s):.6f}:d={fade_s:.6f}")


def mix_filter(requests: Sequence[tuple[float, float, float]], duration_s: float, has_background: bool, *,
               background_volume: float = 1.0, duck_threshold: float = 0.01, duck_ratio: float = 10.0,
               duck_attack_ms: float = 5.0, duck_release_ms: float = 250.0, limiter_limit: float = 0.95,
               mix_gain: float = 1.0, fade_ms: float = 0.0, background_input: int = 0,
               first_request_input: int = 1) -> str:
    """ffmpeg filter graph that lays `requests` = [(start_s, duration_s, volume)] over the scene audio -> `[a]`.

    Requests must be sorted and non-overlapping; request k is ffmpeg input `first_request_input + k`. The ducking
    sidechain is tapped before `mix_gain`, so lowering the request in the mix does not weaken the ducking.
    """
    parts, labels, cursor = [], [], 0.0
    for index, (start_s, wav_s, volume) in enumerate(requests, start=1):
        gap_s = max(0.0, start_s - cursor)
        if gap_s > 0.0005:
            parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={gap_s:.6f}[gap{index}]")
            labels.append(f"[gap{index}]")
        parts.append(f"[{first_request_input + index - 1}:a]aresample=48000,aformat=channel_layouts=stereo,"
                     f"volume={volume:.6f}{fade_filter(fade_ms, wav_s)}[q{index}]")
        labels.append(f"[q{index}]")
        cursor = start_s + wav_s
    tail_s = max(0.0, duration_s - cursor)
    if tail_s > 0.0005:
        parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={tail_s:.6f}[tail]")
        labels.append("[tail]")
    parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1,atrim=duration={duration_s:.6f}[queries]")
    if has_background:
        parts += [f"[{background_input}:a]aresample=48000,aformat=channel_layouts=stereo,"
                  f"volume={background_volume:.6f}[background]",
                  "[queries]asplit=2[query_premix][query_sidechain]",
                  f"[query_premix]volume={mix_gain:.6f}[query_mix]",
                  "[background][query_sidechain]sidechaincompress="
                  f"threshold={duck_threshold:.6f}:ratio={duck_ratio:.6f}:"
                  f"attack={duck_attack_ms:.3f}:release={duck_release_ms:.3f}[ducked]",
                  "[ducked][query_mix]amix=inputs=2:normalize=0:duration=first,"
                  f"alimiter=limit={limiter_limit:.6f}[a]"]
    else:
        parts.append(f"[queries]alimiter=limit={limiter_limit:.6f}[a]")
    return ";".join(parts)


def render_mix(video_path: str, background_path: str | None, requests: Sequence[tuple[str, float, float, float]],
               start_s: float, end_s: float, out_path: str, *, mix: dict[str, Any] | None = None, width: int = 640,
               height: int = 360, fps: float = 2, crf: int = 28, preset: str = "fast", audio_bitrate: str = "128k",
               sample_rate: int = 48000) -> str | None:
    """Render `[start_s, end_s]` of `video_path` in the training clip format with the requests mixed in.

    `requests` = [(wav_path, start_s, wav_duration_s, volume)] with start times on the source timeline.
    `background_path` is the scene-audio source (the video itself, a separate synced recording, or None for a
    silent scene). Returns None on success, else a short error message. The output is written atomically.
    """
    duration = end_s - start_s
    span = ["-ss", f"{start_s:.3f}", "-t", f"{duration:.3f}"]
    cmd = [ffmpeg(), "-v", "error", "-y", *span, "-i", video_path]
    has_background = bool(background_path) and probe(str(background_path)).get("has_audio", False)
    background_input, first_request_input = 0, 1
    if has_background and os.path.realpath(str(background_path)) != os.path.realpath(video_path):
        cmd += [*span, "-i", str(background_path)]
        background_input, first_request_input = 1, 2
    for wav, _, _, _ in requests:
        cmd += ["-i", wav]
    graph = mix_filter([(s - start_s, d, v) for _, s, d, v in requests], duration, has_background,
                       background_input=background_input, first_request_input=first_request_input, **(mix or {}))
    graph += f";[0:v:0]{VIDEO_FILTER.format(w=width, h=height, fps=fps)}[v]"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fd, script = tempfile.mkstemp(prefix="omnistream_mix_", suffix=".txt")
    os.close(fd)
    tmp = f"{out_path}.tmp.{os.getpid()}.mp4"
    try:
        with open(script, "w") as handle:
            handle.write(graph)
        cmd += ["-filter_complex_script", script, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", preset,
                "-crf", str(crf), "-c:a", "aac", "-b:a", audio_bitrate, "-ar", str(sample_rate), "-ac", "2",
                "-t", f"{duration:.3f}", "-movflags", "+faststart", tmp]
        res = subprocess.run(cmd, capture_output=True, timeout=86400)
        if res.returncode != 0:
            return "ffmpeg: " + res.stderr.decode(errors="replace")[-300:]
        os.replace(tmp, out_path)
        return None
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"ffmpeg: {error!r}"
    finally:
        for path in (script, tmp):
            if os.path.exists(path):
                os.remove(path)


def rms_db(samples: Sequence[float]) -> float:
    """Plain RMS level in dB (-120 dB for silence; 1e-6 RMS for an empty window)."""
    rms = math.sqrt(sum(v * v for v in samples) / len(samples) + 1e-12) if len(samples) else 1e-6
    return 20.0 * math.log10(rms + 1e-12)


def audibility_margins(path: str, spans: Sequence[tuple[float, float]],
                       background_db: float | Callable[[], float | None] | None,
                       sample_rate: int = 48000) -> list[float]:
    """Level of each request over the second before it, measured on the rendered audio (media time, seconds).

    The pre-second must be longer than 0.25 s and free of earlier requests; otherwise the request is compared with
    `background_db` (the unmixed scene level, or a callable computing it on first use; None / no scene = -120 dB).
    """
    out, cached = [], []
    for k, (a, b) in enumerate(spans):
        q_db = rms_db(extract_audio(path, a, b - a, sample_rate))
        lo = max(0.0, a - 1.0)
        clean = all(not (lo < sb and a > sa) for sa, sb in spans[:k])
        if a - lo > 0.25 and clean:
            pre_db = rms_db(extract_audio(path, lo, a - lo, sample_rate))
        else:
            if not cached:
                cached.append(background_db() if callable(background_db) else background_db)
            pre_db = cached[0] if cached[0] is not None else -120.0
        out.append(round(q_db - pre_db, 1))
    return out


def extract_frame(video_path: str, t_s: float, out_jpg: str, width: int = 640) -> bool:
    """Write one JPEG frame at `t_s` (cached: an existing non-empty file is reused)."""
    if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 0:
        return True
    os.makedirs(os.path.dirname(out_jpg) or ".", exist_ok=True)
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{max(0.0, t_s):.2f}", "-i", video_path, "-frames:v", "1",
           "-vf", f"scale={width}:-2", "-q:v", "3", out_jpg]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=45)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return res.returncode == 0 and os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 0
