#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rebuild OmniStream-Instruct and OmniStream-Bench from their annotations.

    python -m data_gen.rebuild --config configs/data/omnistream_instruct.yaml --annotations DIR [--out DIR]

The annotation folder holds row files (`*.jsonl`, also in subfolders: the training rows in ms-swift format and the
OmniStream-Bench rows) and `media.jsonl`. Rows name their media as `@media/<id>`; `media.jsonl` has one recipe per id:

  clip    a window [start_s, end_s] of a public video (`src`, a dataset reference) or of another recipe's output
          (`@media/<id>`), encoded with a named preset (PRESETS); its spoken requests (`speech`: text, voice, start
          within the window, recorded duration) are mixed over the background (the source's own track, silence, or
          another file) with a named mixing rule (MIXERS). A request with `span_s` [a, b] plays only seconds a..b of
          its take from its start (a request that the window cuts).
  speech  a spoken user turn without video (text, voice)
  blank   a blank video of a given length and size
  paralinguistic
          an ambient-overlap item variant rendered with `data_gen/sources/paralinguistic.py`: the Ego4D scene
          (`scene`, `scene_row`, `scene_clip`), the question voiced with CosyVoice2 in `question.voice` and kept at its
          recorded length, the ambient sounds of both variants (`ambients`) and the injection offset; the output keeps
          the recorded video length (`video_s`)
  audio_track
          the sound of another recipe's clip (`src`: `@media/<id>`) as a mono 16 kHz WAV: the whole track, or the
          piece [start_s, start_s + duration_s) of the decoded track (the Gemma-4 training rows hand a clip's sound to
          the model as separate audio blocks of at most 30 s)

Dataset references read `@<dataset>.<key>/<path>`: `<path>` under the folder that `sources.<dataset>.<key>` names in
the data config. Voices are a bank voice (`{"bank": rank}`, cut from the public videos with
`data_gen/splits/voice_bank_sources.jsonl`) or an interval of a public video (`{"cut": {"src", "start_s", "end_s"}}`).

Stages (`--stage all` runs them in order, with `release.attempts` rounds of tts + asr):
  voices  cut the reference voices (spoken segments and paralinguistic questions)
  tts     Qwen3-TTS takes of every spoken segment with its wording and voice (GPU; --shard/--num_shards)
  asr     transcripts of the takes when step5.asr is enabled (GPU; sharded)
  render  each segment keeps its first take that passes the checks (duration within `release.max_stretch` of the
          recorded duration, the step-5 WER gate), time-scaled to the recorded duration; the paralinguistic items are
          rendered first in this process (CosyVoice2 on the GPU), then every other recipe (CPU; sharded; rerun until
          nothing is left when recipes build on each other)
  rows    the row files with every `@media/<id>` replaced by the rendered file, at the same paths under OUT
          (default ${OMNISTREAM_WORKSPACE}/data/export, where the evaluation configs read OmniStream-Bench)
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

from data_gen import release, tts
from data_gen import step5_speech_mixing as step5
from data_gen.sources import paralinguistic, run_ffmpeg
from omnistream import config as config_lib
from omnistream import io, media, paths

MEDIA = "media.jsonl"
MEDIA_REF = re.compile(r"^@media/(.+)$")
STAGES = ("voices", "tts", "asr", "render", "rows")
LANGUAGES = {"en": "english", "zh": "chinese"}

# Encoder presets: video filter (`vf`), H.264 settings (`x264`), audio codec (`audio`); optionally an output frame rate
# (`rate`: a number, or "recipe" for the recipe's `fps`) and further output options (`extra`). The output keeps the
# window length exactly (-t).
LETTERBOX_640 = "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1"
AAC_48K = ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
EVEN_640 = "scale='trunc(min(1,640/max(iw,ih))*iw/2)*2':'trunc(min(1,640/max(iw,ih))*ih/2)*2'"
PRESETS: dict[str, dict[str, Any]] = {
    "letterbox_640x360_2fps": {"vf": f"{LETTERBOX_640},fps=2", "x264": ["-preset", "fast", "-crf", "28"],
                               "audio": AAC_48K},
    # The same, holding the last frame for up to 10 s when a window runs past the end of the footage.
    "letterbox_640x360_2fps_tpad10": {"vf": f"{LETTERBOX_640},tpad=stop_mode=clone:stop_duration=10,fps=2",
                                      "x264": ["-preset", "fast", "-crf", "28"], "audio": AAC_48K},
    # 2 fps, longest side at most 640 (even sides, no letterbox); the background passes through 16 kHz.
    "ego4d_window_640_2fps": {"vf": f"fps=2,{EVEN_640},setsar=1",
                              "x264": ["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"], "audio": AAC_48K,
                              "background_sample_rate": 16000},
    # Streaming-QA question windows: 2 fps output rate, stretched to 640x360, AAC at the encoder's default bitrate
    # (48 kHz stereo from the mix).
    "sqa_window_2fps": {"vf": "scale=640:360", "rate": "2", "x264": ["-crf", "30", "-preset", "veryfast"],
                        "audio": ["-c:a", "aac"], "extra": ["-movflags", "+faststart"]},
    # Multi-turn chunks: 384 px wide (aspect kept, even height), the recipe's frame rate (min(2, 16 / chunk length)),
    # cut to the shorter stream.
    "sqa_mt_chunk": {"vf": "scale=384:-2", "rate": "recipe", "x264": ["-preset", "veryfast", "-crf", "32"],
                     "audio": ["-c:a", "aac"], "extra": ["-shortest", "-movflags", "+faststart"]},
}
# Blank videos: black frames with a silent track.
BLANK_PRESETS: dict[str, dict[str, Any]] = {
    "blank_black_veryfast_crf23": {"x264": ["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"],
                                   "audio_bitrate": "64k"},
}

# Mixing rules. `level_match`: each request plays `target_db` over the background RMS of the `context_s` before and
# during it (gain clamped to `gain_db`) with the background ducked `duck_db` while it plays; over a background quieter
# than `silent_bg_dbfs` (when set) it plays at `silent_dbfs` RMS; the mix is then peak-limited to `peak`. The clip
# carries the mono mix at full level on both channels.
LEVEL_MATCH_3DB = {"rule": "level_match", "sample_rate": 48000, "target_db": 3.0, "context_s": 3.0,
                   "gain_db": [-6.0, 20.0], "duck_db": 6.0, "silent_bg_dbfs": -55.0, "silent_dbfs": -22.0, "peak": 0.99}
# `sidechain_duck`: the requests (fitted takes at their start times, no fades) form a 48 kHz stereo track at their
# volumes over the background (`background_volume`), which a sidechain compressor keyed on that track ducks; amix keeps
# the background's length, then a peak limiter. A request's volume puts it `target_offset_db` over the recorded scene
# level `calib_source_dbfs` against the take's active level (`media.active_rms_dbfs`), gain and volume clamped;
# `default_volume` when the recipe has no scene level. A silent background leaves the request track and the limiter.
# `passthrough`: no requests and no mixing; the background (the source's own track over the window, another file from
# its start, or silence) goes straight to the encoder, keeping its channels.
MIXERS: dict[str, dict[str, Any]] = {
    "passthrough": {"rule": "passthrough", "sample_rate": 48000},
    "level_match_3db": LEVEL_MATCH_3DB,
    "level_match_3db_nofloor": {**LEVEL_MATCH_3DB, "silent_bg_dbfs": None},  # no level floor on a quiet background
    "sqa_duck": {"rule": "sidechain_duck", "sample_rate": 48000, "target_offset_db": 3.0, "gain_db": [-6.0, 7.5],
                 "volume_bounds": [0.65, 2.4], "default_volume": 1.4, "background_volume": 1.0,
                 "duck_threshold": 0.01, "duck_ratio": 10.0, "duck_attack_ms": 5.0, "duck_release_ms": 250.0,
                 "limiter_limit": 0.95, "mix_gain": 1.0, "fade_ms": 0.0},
}


# ================================================================================================================
# Annotations
# ================================================================================================================

def load_media(ann_dir: Path) -> dict[str, dict[str, Any]]:
    recipes: dict[str, dict[str, Any]] = {}
    for r in io.read_jsonl(ann_dir / MEDIA):
        if r["id"] in recipes:
            raise ValueError(f"media id {r['id']} appears twice in {MEDIA}")
        recipes[r["id"]] = r
    return recipes


def row_files(ann_dir: Path) -> list[Path]:
    """Every row file of the folder and its subfolders (all `*.jsonl` but media.jsonl and the rebuild's own media)."""
    return sorted(p for p in ann_dir.rglob("*.jsonl") if p.relative_to(ann_dir).as_posix() != MEDIA
                  and p.relative_to(ann_dir).parts[0] != "media")


def media_path(out: Path, recipe: dict[str, Any]) -> Path:
    return out / "media" / f"{recipe['id']}.{'wav' if recipe['kind'] in ('speech', 'audio_track') else 'mp4'}"


def resolve(value: str, cfg: dict[str, Any], out: Path, recipes: dict[str, dict[str, Any]]) -> str:
    """A dataset reference or `@media/<id>` as a file path."""
    m = MEDIA_REF.match(value)
    if m:
        return str(media_path(out, recipes[m.group(1)]))
    return release.decode_path(value, cfg, paths.workspace())


# ================================================================================================================
# voices and speech segments
# ================================================================================================================

def voice_key(voice: dict[str, Any]) -> str:
    if "bank" in voice:
        return f"bank:{int(voice['bank'])}"
    cut = voice["cut"]
    return f"cut:{cut['src']}:{float(cut['start_s']):.3f}:{float(cut['end_s']):.3f}"


def segments(recipes: dict[str, dict[str, Any]]) -> Iterable[tuple[str, dict[str, Any], bool]]:
    """(request id, segment, audio_only) for every spoken segment: clip requests and speech turns."""
    for mid, r in recipes.items():
        if r["kind"] == "clip":
            for k, seg in enumerate(r.get("speech") or []):
                yield f"{mid}#{k}", seg, False
        elif r["kind"] == "speech":
            yield mid, r, True


def question_voices(recipes: dict[str, dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """The voice of every paralinguistic question (voiced by CosyVoice2, not by Qwen3-TTS)."""
    for mid, r in recipes.items():
        if r["kind"] == "paralinguistic":
            voice = (r.get("question") or {}).get("voice")
            if not voice:
                raise ValueError(f"{mid}: the paralinguistic question has no voice")
            yield voice


def resolve_voices(cfg: dict[str, Any], recipes: dict[str, dict[str, Any]], work: Path,
                   dry_run: bool) -> dict[str, str]:
    """Voice key -> reference wav, cut from the public datasets (written to <work>/voices.json)."""
    wanted = {voice_key(seg["voice"]): seg["voice"] for _, seg, _ in segments(recipes)}
    wanted.update({voice_key(v): v for v in question_voices(recipes)})
    kinds = collections.Counter(key.split(":")[0] for key in wanted)
    print(f"[voices] {len(wanted)} voices: {dict(kinds)}", flush=True)
    if dry_run:
        return {}
    voices: dict[str, str] = {}
    if kinds["bank"]:
        st, _ = step5.settings(cfg)
        out = tts.cut_voice_bank(st["voice_bank"]["sources"], st["voice_bank"]["video_dirs"],
                                 str(work / "voice_bank"), dry_run)
        bank = {int(r["bank_rank"]): r["bank_wav"] for r in json.loads(Path(out).read_text())["references"]} \
            if out else {}
        voices.update({key: bank[int(v["bank"])] for key, v in wanted.items()
                       if "bank" in v and int(v["bank"]) in bank})
    for key, v in wanted.items():
        if "cut" in v:
            cut = v["cut"]
            name = hashlib.md5(key.encode()).hexdigest()[:16]
            wav = release.cut_interval(release.decode_path(cut["src"], cfg, paths.workspace()), float(cut["start_s"]),
                                       float(cut["end_s"]), work / "voice_cuts" / f"{name}.wav")
            if wav:
                voices[key] = wav
    missing = sorted(set(wanted) - set(voices))
    if missing:
        raise FileNotFoundError(f"{len(missing)} voices could not be cut, e.g. {missing[0]}")
    (work / "voices.json").write_text(json.dumps(voices, indent=1) + "\n")
    return voices


def language(seg: dict[str, Any]) -> str:
    lang = seg.get("language") or ("zh" if re.search(r"[一-鿿]", seg["text"]) else "en")
    return LANGUAGES.get(lang, lang)


def speech_rows(recipes: dict[str, dict[str, Any]], voices: dict[str, str], work: Path) -> list[dict[str, Any]]:
    """One row per spoken segment in the form `release.run_tts` / `run_asr` / `judge` take: wording, voice, recorded
    duration (`target_s`, None for speech turns, whose take is kept as it is) and the final wav (`wav`)."""
    rows = []
    for req_id, seg, audio_only in segments(recipes):
        key = voice_key(seg["voice"])
        h = hashlib.md5(req_id.encode()).hexdigest()
        rows.append({"req_id": req_id, "text": seg["text"], "language": language(seg), "voice_key": key,
                     "voice_wav": voices.get(key, ""), "audio_only": audio_only,
                     "target_s": None if audio_only else float(seg["duration_s"]),
                     "wav": str(work / "wavs" / h[:2] / f"{h}.wav")})
    return rows


def settle_takes(cfg: dict[str, Any], rows: list[dict[str, Any]], work: Path, opts: dict[str, Any],
                 dry_run: bool) -> None:
    """Keep each segment's chosen take: fitted to the recorded duration (clip requests) or as it is (speech turns)."""
    st, _ = step5.settings(cfg)
    transcripts = release.take_transcripts(work)
    counts: collections.Counter = collections.Counter()
    for row in rows:
        if os.path.isfile(row["wav"]):
            counts["fitted"] += 1
            continue
        action, take = release.judge(row, st, transcripts, opts, final=True)
        counts[action if take else "no_take"] += 1
        if take and not dry_run:
            if row["target_s"] is None:
                os.makedirs(os.path.dirname(row["wav"]), exist_ok=True)
                shutil.copyfile(take, row["wav"])
            else:
                release.fit_duration(take, row["target_s"], row["wav"])
    print(f"[render] spoken segments: {dict(counts)}", flush=True)


# ================================================================================================================
# render
# ================================================================================================================

def decode(path: str, start_s: float | None, duration_s: float, sample_rate: int,
           via_rate: int | None = None) -> array:
    """Mono float samples of `path` from `start_s` (input seek; whole file when None), exactly duration_s long;
    `via_rate`: resampled through that rate first."""
    args = [media.ffmpeg(), "-v", "error"]
    if start_s is not None:
        args += ["-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}"]
    via = ["-af", f"aresample={via_rate}"] if via_rate else []
    r = subprocess.run(args + ["-i", path, "-vn", "-ac", "1", *via, "-ar", str(sample_rate), "-f", "f32le", "-"],
                       capture_output=True)
    out = array("f")
    if r.returncode == 0:
        out.frombytes(r.stdout[: len(r.stdout) // 4 * 4])
    n = max(0, round(duration_s * sample_rate)) if start_s is not None else len(out)
    return out[:n] + array("f", bytes(4 * max(0, n - len(out))))


def rms(x: array) -> float:
    return math.sqrt(math.fsum(v * v for v in x) / len(x) + 1e-12) if len(x) else 1e-6


def db(x: array) -> float:
    return 20 * math.log10(rms(x) + 1e-12)


def level_match(bg: array, waves: list[tuple[float, array]], rule: dict[str, Any]) -> array:
    """The `level_match` rule (see MIXERS): requests at their start times over the background."""
    sr, n = rule["sample_rate"], len(bg)
    out = array("f", bg)
    lo, hi = rule["gain_db"]
    for start_s, q in waves:
        a = round(start_s * sr)
        b = min(n, a + len(q))
        if b <= a or not len(q):
            continue
        ref = bg[max(0, a - round(rule["context_s"] * sr)):b]
        if rule["silent_bg_dbfs"] is not None and db(ref) < rule["silent_bg_dbfs"]:
            g = rule["silent_dbfs"] - db(q)
        else:
            g = min(hi, max(lo, 20 * math.log10(rms(ref) / rms(q)) + rule["target_db"]))
        duck, gain = 10 ** (-rule["duck_db"] / 20), 10 ** (g / 20)
        out[a:b] = array("f", (out[i] * duck + q[i - a] * gain for i in range(a, b)))
    peak = max((abs(v) for v in out), default=0.0)
    if peak > rule["peak"]:
        scale = rule["peak"] / peak
        out = array("f", (v * scale for v in out))
    return out


def take_part(samples: array, seg: dict[str, Any], sample_rate: int) -> array:
    """The part of a take a request plays: seconds [a, b] of `span_s`, else the whole take."""
    span = seg.get("span_s")
    if not span:
        return samples
    return samples[round(float(span[0]) * sample_rate):round(float(span[1]) * sample_rate)]


def encode_args(preset: dict[str, Any], r: dict[str, Any]) -> list[str]:
    """Output options of a preset: video filter, frame rate, H.264, audio codec, further options."""
    rate = preset.get("rate")
    if rate == "recipe":
        rate = f"{float(r['fps']):.3f}"
    return (["-vf", preset["vf"]] + (["-r", str(rate)] if rate else []) + ["-c:v", "libx264", *preset["x264"],
            *preset["audio"], *preset.get("extra", [])])


def render_clip(r: dict[str, Any], out: Path, src: str, background: str | None, wavs: dict[str, str]) -> str:
    """`src`: the resolved video source; `background`: the resolved background file (None: silence)."""
    preset, rule = PRESETS[r["encode"]], MIXERS[r["mix"]]
    if rule["rule"] == "sidechain_duck":
        return render_clip_duck(r, out, src, background, wavs, preset, rule)
    if rule["rule"] == "passthrough":
        return render_clip_passthrough(r, out, src, background, preset, rule)
    sr = rule["sample_rate"]
    start, dur = float(r["start_s"]), float(r["end_s"]) - float(r["start_s"])
    spec = r.get("background", "src")
    if background is None:
        bg = array("f", bytes(4 * round(dur * sr)))
    else:
        bg = decode(background, start if spec == "src" else float(spec["start_s"]), dur, sr,
                    preset.get("background_sample_rate"))
    waves = [(float(seg["start_s"]), take_part(decode(wavs[f"{r['id']}#{k}"], None, 0.0, sr), seg, sr))
             for k, seg in enumerate(r.get("speech") or [])]
    mixed = level_match(bg, waves, rule) if rule["rule"] == "level_match" else bg
    target = media_path(out, r)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{target}.tmp.{os.getpid()}.mp4"
    cmd = [media.ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src,
           "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-map", "0:v:0", "-map", "1:a:0",
           "-af", "pan=stereo|c0=c0|c1=c0", *encode_args(preset, r), "-t", f"{dur:.3f}", tmp]
    done = subprocess.run(cmd, input=mixed.tobytes(), capture_output=True)
    if done.returncode != 0:
        return f"ffmpeg: {done.stderr.decode(errors='replace')[-200:]}"
    os.replace(tmp, target)
    return "ok"


def render_clip_passthrough(r: dict[str, Any], out: Path, src: str, background: str | None, preset: dict[str, Any],
                            rule: dict[str, Any]) -> str:
    """A window whose audio is the background as it is (a typed-question clip): the source's own track over the
    window, another file from the recipe's background start, or stereo silence; no requests."""
    if r.get("speech"):
        return "error: a passthrough clip carries no spoken requests"
    start, dur = float(r["start_s"]), float(r["end_s"]) - float(r["start_s"])
    spec = r.get("background", "src")
    cmd = [media.ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src]
    if background is None:
        cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", f"anullsrc=r={rule['sample_rate']}:cl=stereo"]
    else:
        cmd += ["-ss", f"{start if spec == 'src' else float(spec['start_s']):.3f}", "-t", f"{dur:.3f}",
                "-i", background]
    target = media_path(out, r)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{target}.tmp.{os.getpid()}.mp4"
    cmd += ["-map", "0:v:0", "-map", "1:a:0", *encode_args(preset, r), "-t", f"{dur:.3f}", tmp]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        return f"ffmpeg: {done.stderr.decode(errors='replace')[-200:]}"
    os.replace(tmp, target)
    return "ok"


def duck_volume(seg: dict[str, Any], take: str, rule: dict[str, Any]) -> float:
    """Volume of one request under `sidechain_duck`: `target_offset_db` over the recorded scene level against the
    take's active level, gain and volume clamped; `default_volume` without a scene level or an audible take."""
    samples, rate = media.read_wav(take)
    take_db, _ = media.active_rms_dbfs(samples, rate)
    volume, _, _ = media.request_volume(seg.get("calib_source_dbfs"), take_db, rule["target_offset_db"],
                                        rule["gain_db"], rule["volume_bounds"], rule["default_volume"])
    return volume


def slice_wav(src: str, start_s: float, end_s: float, out: str) -> str:
    """Seconds [start_s, end_s] of a PCM WAV file, sample-exact (same rate, width and channels)."""
    with wave.open(src, "rb") as handle:
        params, rate = handle.getparams(), handle.getframerate()
        a = min(params.nframes, max(0, round(start_s * rate)))
        b = min(params.nframes, max(a, round(end_s * rate)))
        handle.setpos(a)
        data = handle.readframes(b - a)
    with wave.open(out, "wb") as handle:
        handle.setnchannels(params.nchannels)
        handle.setsampwidth(params.sampwidth)
        handle.setframerate(rate)
        handle.writeframes(data)
    return out


def wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def render_clip_duck(r: dict[str, Any], out: Path, src: str, background: str | None, wavs: dict[str, str],
                     preset: dict[str, Any], rule: dict[str, Any]) -> str:
    """A clip mixed with the `sidechain_duck` rule (the filter graph of `media.mix_filter`) in one ffmpeg run."""
    start, dur = float(r["start_s"]), float(r["end_s"]) - float(r["start_s"])
    spec = r.get("background", "src")
    target = media_path(out, r)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{target}.tmp.{os.getpid()}.mp4"
    with tempfile.TemporaryDirectory(prefix="omnistream_duck_") as parts:
        requests = []
        for k, seg in enumerate(r.get("speech") or []):
            take = wavs[f"{r['id']}#{k}"]
            volume = duck_volume(seg, take, rule)  # the level of the whole take sets the volume
            if seg.get("span_s"):
                a, b = (float(v) for v in seg["span_s"])
                take = slice_wav(take, a, b, os.path.join(parts, f"{k}.wav"))
            requests.append((take, float(seg["start_s"]), wav_seconds(take), volume))
        requests.sort(key=lambda q: q[1])
        cmd = [media.ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src]
        has_background = background is not None and bool(media.probe(background).get("has_audio"))
        background_input, first_request_input = 0, 1
        if has_background and spec != "src":
            cmd += ["-ss", f"{float(spec['start_s']):.3f}", "-t", f"{dur:.3f}", "-i", background]
            background_input, first_request_input = 1, 2
        for take, _, _, _ in requests:
            cmd += ["-i", take]
        graph = media.mix_filter([(s, d, v) for _, s, d, v in requests], dur, has_background,
                                 background_volume=rule["background_volume"], duck_threshold=rule["duck_threshold"],
                                 duck_ratio=rule["duck_ratio"], duck_attack_ms=rule["duck_attack_ms"],
                                 duck_release_ms=rule["duck_release_ms"], limiter_limit=rule["limiter_limit"],
                                 mix_gain=rule["mix_gain"], fade_ms=rule["fade_ms"],
                                 background_input=background_input, first_request_input=first_request_input)
        cmd += ["-filter_complex", graph, "-map", "0:v:0", "-map", "[a]", *encode_args(preset, r), "-t", f"{dur:.3f}",
                tmp]
        done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        return f"ffmpeg: {done.stderr.decode(errors='replace')[-200:]}"
    os.replace(tmp, target)
    return "ok"


def render_blank(r: dict[str, Any], out: Path) -> str:
    """Black frames with a silent track (`audio`: sample rate and channels; default 48 kHz stereo AAC)."""
    target = media_path(out, r)
    preset = BLANK_PRESETS.get(r.get("encode") or "", {"x264": ["-pix_fmt", "yuv420p"], "audio_bitrate": "128k"})
    w, h, fps = int(r["width"]), int(r["height"]), r.get("fps", 2)
    args = ["-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r={fps}:d={float(r['duration_s']):.3f}"]
    audio = r.get("audio", {})
    if audio is not False:
        audio = audio if isinstance(audio, dict) else {}
        rate, channels = int(audio.get("sample_rate", 48000)), int(audio.get("channels", 2))
        layout = "mono" if channels == 1 else "stereo"
        args += ["-f", "lavfi", "-i", f"anullsrc=r={rate}:cl={layout}", "-shortest", "-c:a", "aac",
                 "-b:a", preset["audio_bitrate"], "-ar", str(rate), "-ac", str(channels)]
    args += ["-c:v", "libx264", *preset["x264"]]
    return "ok" if run_ffmpeg(args, target) else "ffmpeg failed"


def render_audio_track(r: dict[str, Any], out: Path, src: str) -> str:
    """The sound of a rendered clip as a WAV (default mono 16 kHz): the whole track, or a piece cut from the decoded
    track (decode first, then cut, as the Gemma-4 training rows were built, so a piece starts on the same sample)."""
    target = media_path(out, r)
    rate, channels = str(int(r.get("sample_rate", 16000))), str(int(r.get("channels", 1)))
    decode_args = ["-i", src, "-ac", channels, "-ar", rate, "-vn"]
    if r.get("start_s") is None:
        return "ok" if run_ffmpeg(decode_args, target) else "ffmpeg failed"
    with tempfile.TemporaryDirectory() as tmp:
        track = Path(tmp) / "track.wav"
        if not run_ffmpeg(decode_args, track):
            return "ffmpeg failed"
        ok = run_ffmpeg(["-ss", f"{float(r['start_s']):.3f}", "-t", f"{float(r['duration_s']):.3f}",
                         "-i", str(track), "-ac", channels, "-ar", rate], target)
    return "ok" if ok else "ffmpeg failed"


def render_speech(r: dict[str, Any], out: Path, take: str, ambient: str | None) -> str:
    """The chosen take; with `ambient`, over the looped Clotho clip as the audio-only pipeline mixes it."""
    target = media_path(out, r)
    target.parent.mkdir(parents=True, exist_ok=True)
    amb = r.get("ambient")
    if not amb:
        shutil.copyfile(take, target)
        return "ok"
    from data_gen.sources import audio_only
    audio_only.mix_ambient(take, ambient, str(target), float(amb.get("lead_s", 1.0)), float(amb.get("tail_s", 0.6)),
                           float(amb.get("relative_rms", 0.35)))
    return "ok"


# ================================================================================================================
# paralinguistic items
# ================================================================================================================

# Renderer settings of the released paralinguistic items (`sources.paralinguistic` / `step2.paralinguistic` values);
# they override the data config so that a recipe always renders the same way.
PARALINGUISTIC_RENDER = {
    "source": {"scene_pre_s": 6.0, "scene_post_s": 2.0, "tts_engine": "cosyvoice"},
    "params": {"inject_offset_s": 2.0, "inject_min_s": 0.5, "inject_tail_s": 6.0, "question_volume": 1.0,
               "ambient_volume": 0.7},
}


def paralinguistic_design(r: dict[str, Any]) -> dict[str, Any]:
    """The item design `data_gen/sources/paralinguistic.py` renders, built from one recipe (both variants)."""
    ambients = r.get("ambients") or {}
    if not {"A", "B"} <= set(ambients):
        raise ValueError(f"{r['id']}: `ambients` must name the sounds of variants A and B")
    return {"item_id": r["item_id"], "type": paralinguistic.AXIS, "skill": "sound_grounding",
            "scene_uid": r["scene_clip"][:8], "scene_clip": r["scene_clip"], "inject_offset_s": None,
            "base_text": r["question"]["text"], "renderable_now": True, "render_method": "ambient_overlay",
            "variant_a": {"label": ambients["A"], "ambient": ambients["A"]},
            "variant_b": {"label": ambients["B"], "ambient": ambients["B"]}, "scene_row": dict(r["scene_row"])}


def question_take_path(design: dict[str, Any]) -> Path:
    """Where `paralinguistic.render` reads the question take of a (scene, question) pair."""
    digest = hashlib.md5(design["base_text"].encode()).hexdigest()[:8]
    return paralinguistic.media_root() / "tts" / f"{design['scene_uid']}_{digest}.wav"


def question_tts(ctx: Any) -> Callable[[str, str, str], None]:
    """`tts(text, voice_wav, out_wav)` of the renderer's engine (`sources.paralinguistic.tts_engine`)."""
    engine = ctx.source["tts_engine"]
    if engine == "cosyvoice":
        return paralinguistic._cosyvoice_tts(ctx)
    if engine == "vibevoice":
        return paralinguistic._vibevoice_tts(ctx)
    raise ValueError(f"sources.{paralinguistic.DATASET}.tts_engine must be cosyvoice or vibevoice: {engine!r}")


def render_paralinguistic(cfg: dict[str, Any], recs: list[dict[str, Any]], out: Path, voices: dict[str, str],
                          work: Path, dry_run: bool, tts_fn: Callable[[str, str, str], None] | None = None
                          ) -> collections.Counter:
    """Render paralinguistic recipes with `data_gen/sources/paralinguistic.py`, in this process.

    1. The renderer's inputs: each recipe's question voice is its scene wearer's reference (`refs_dir/<uid8>.wav`),
       its scene clip is cut from `scene_row` (`cut_scene_clips`), and the question is synthesized once per (scene,
       question) and padded with silence or cut to its recorded length `question.duration_s`.
    2. `paralinguistic.render` mutes the scene and mixes the question and each variant's ambient sound in at the
       injection offset (both variants of an item).
    3. Each recipe's variant is written with the recorded video length `video_s` (the muted scene's video, copied)
       and the rendered audio track.
    """
    counts: collections.Counter = collections.Counter()
    todo = [r for r in recs if not media_path(out, r).is_file()]
    counts["exists"] += len(recs) - len(todo)
    print(f"[paralinguistic] {len(todo)} of {len(recs)} recipes to render", flush=True)
    if dry_run or not todo:
        return counts
    workspace = paths.workspace()
    scene_dirs = {str(Path(release.decode_path(r["scene"]["src"], cfg, workspace)).parent) for r in todo}
    if len(scene_dirs) != 1:
        raise ValueError(f"the paralinguistic scenes come from {len(scene_dirs)} video folders, expected one")
    cfg = copy.deepcopy(cfg)
    cfg["sources"] = cfg.get("sources") or {}
    section = dict(cfg["sources"].get(paralinguistic.DATASET) or {})
    refs = work / "paralinguistic_refs"
    section.update({**PARALINGUISTIC_RENDER["source"], "refs_dir": str(refs), "video_dir": scene_dirs.pop(),
                    "clips_dir": section.get("clips_dir") or str(paralinguistic.media_root() / "scene_clips")})
    cfg["sources"][paralinguistic.DATASET] = section
    cfg["step2"] = cfg.get("step2") or {}
    cfg["step2"][paralinguistic.DATASET] = {**(cfg["step2"].get(paralinguistic.DATASET) or {}),
                                            **PARALINGUISTIC_RENDER["params"]}
    ctx = release.paralinguistic_context(cfg)

    """
    Step 1: voices, scene clips and question takes
    """
    designs: dict[str, dict[str, Any]] = {}
    lengths: dict[tuple[str, str], float] = {}
    ref_of: dict[str, str] = {}
    for r in todo:
        design = paralinguistic_design(r)
        if paralinguistic._scene_clip_name(design["scene_row"]) != design["scene_clip"]:
            raise ValueError(f"{r['id']}: scene_clip does not name the clip of scene_row")
        row, pre, post = design["scene_row"], ctx.source["scene_pre_s"], ctx.source["scene_post_s"]
        start = float(f"{max(0.0, float(row['video_start_time']) - pre):.2f}")
        seconds = max(1.0, float(row["q_end_sec"]) - float(row["q_start_sec"])) + pre + post
        if abs(start - float(r["scene"]["start_s"])) > 0.011 or \
                abs(start + seconds - float(r["scene"]["end_s"])) > 0.011:
            raise ValueError(f"{r['id']}: scene {r['scene']} is not the scene clip of scene_row")
        if designs.setdefault(r["item_id"], design) != design:
            raise ValueError(f"{r['id']}: item {r['item_id']} differs between its recipes")
        wav = voices.get(voice_key(r["question"]["voice"]))
        if not wav:
            raise FileNotFoundError(f"{r['id']}: question voice {r['question']['voice']} was not cut (stage voices)")
        if ref_of.setdefault(design["scene_uid"], wav) != wav:
            raise ValueError(f"{r['id']}: scene {design['scene_uid']} has two question voices")
        if r["question"].get("duration_s") is not None:
            lengths.setdefault((design["scene_uid"], design["base_text"]), float(r["question"]["duration_s"]))
    refs.mkdir(parents=True, exist_ok=True)
    for uid8, wav in ref_of.items():
        shutil.copyfile(wav, refs / f"{uid8}.wav")
    paralinguistic.cut_scene_clips(ctx, [d["scene_row"] for d in designs.values()])
    for d in designs.values():
        take = question_take_path(d)
        if take.is_file():
            continue
        tts_fn = tts_fn or question_tts(ctx)
        take.parent.mkdir(parents=True, exist_ok=True)
        raw = take.with_name(f"{take.stem}.{os.getpid()}.raw.wav")
        tts_fn(d["base_text"], str(refs / f"{d['scene_uid']}.wav"), str(raw))
        seconds = lengths.get((d["scene_uid"], d["base_text"]))
        if seconds is None:
            os.replace(raw, take)
            continue
        fitted = run_ffmpeg(["-i", str(raw), "-af", "apad", "-t", f"{seconds:.6f}", "-ac", "1", "-c:a", "pcm_s16le"],
                            take)
        os.remove(raw)
        if not fitted:
            raise RuntimeError(f"{take}: the question take could not be fitted to {seconds:.3f} s")

    """
    Step 2: both variants of every item
    """
    paralinguistic.render(ctx, list(designs.values()))

    """
    Step 3: the recipes' variants at their recorded video length
    """
    for r in todo:
        d = designs[r["item_id"]]
        spoken = d["variant_a" if r["variant"] == "A" else "variant_b"].get("spoken_video")
        if not spoken or not os.path.isfile(spoken):
            counts["failed"] += 1
            print(f"[paralinguistic] {r['id']}: the renderer left the item pending", flush=True)
            continue
        if abs(float(d["inject_offset_s"]) - float(r["offset_s"])) > 0.005:
            counts["failed"] += 1
            print(f"[paralinguistic] {r['id']}: offset {d['inject_offset_s']} differs from {r['offset_s']}", flush=True)
            continue
        target = media_path(out, r)
        if r.get("video_s"):
            done = run_ffmpeg(["-i", d["scene_video"], "-i", spoken, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                               "-t", f"{float(r['video_s']):.3f}"], target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(spoken, target)
            done = True
        counts["rendered" if done else "failed"] += 1
    print(f"[paralinguistic] {dict(counts)}", flush=True)
    return counts


def render_one(job: tuple[dict[str, Any], str, str, str | None, dict[str, str]]) -> str:
    r, out_dir, src, background, wavs = job
    out = Path(out_dir)
    try:
        if r["kind"] == "clip":
            return render_clip(r, out, src, background, wavs)
        if r["kind"] == "speech":
            return render_speech(r, out, wavs[r["id"]], background)
        if r["kind"] == "blank":
            return render_blank(r, out)
        if r["kind"] == "audio_track":
            return render_audio_track(r, out, src)
        return f"unknown kind {r['kind']}"
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        return f"error: {error!r}"


def run_render(cfg: dict[str, Any], recipes: dict[str, dict[str, Any]], out: Path, wavs: dict[str, str],
               shard: int, num_shards: int, workers: int, dry_run: bool,
               ambient: dict[str, str] | None = None, voices: dict[str, str] | None = None, work: Path | None = None,
               question_tts_fn: Callable[[str, str, str], None] | None = None) -> collections.Counter:
    """Render this shard's recipes whose inputs exist, in passes until nothing more can be rendered (a recipe built
    on another one's output waits for it; missing takes or a source in another shard wait for a later run). The
    paralinguistic recipes are rendered first, in this process (`render_paralinguistic`)."""
    ids = sorted(recipes)
    mine = ids[shard::num_shards] if num_shards > 1 else ids
    done: collections.Counter = collections.Counter()
    items = [recipes[mid] for mid in mine if recipes[mid]["kind"] == "paralinguistic"]
    if items:
        para = render_paralinguistic(cfg, items, out, voices or {}, work or paths.data_dir("rebuild_annotations"),
                                     dry_run, question_tts_fn)
        done.update({k: v for k, v in para.items() if k != "exists"})
    while True:
        counts: collections.Counter = collections.Counter()
        jobs = []
        for mid in mine:
            r = recipes[mid]
            if media_path(out, r).is_file():
                counts["exists"] += 1
                continue
            if r["kind"] == "paralinguistic":  # rendered above; left over only when that failed
                counts["paralinguistic_pending"] += 1
                continue
            needs = [f"{mid}#{k}" for k in range(len(r.get("speech") or []))] if r["kind"] == "clip" else \
                [mid] if r["kind"] == "speech" else []
            source = MEDIA_REF.match(str(r.get("src") or ""))
            clotho = (r.get("ambient") or {}).get("clotho_file") if r["kind"] == "speech" else None
            if any(not os.path.isfile(wavs.get(n, "")) for n in needs):
                counts["waiting_speech"] += 1
            elif clotho and clotho not in (ambient or {}):
                counts["waiting_ambient"] += 1
            elif source and not media_path(out, recipes[source.group(1)]).is_file():
                counts["waiting_source"] += 1
            elif r["kind"] == "clip":
                src = resolve(r["src"], cfg, out, recipes)
                spec = r.get("background", "src")
                background = None if spec == "silent" else src if spec == "src" else \
                    resolve(spec["src"], cfg, out, recipes)
                jobs.append((r, str(out), src, background, {n: wavs[n] for n in needs}))
            elif r["kind"] == "audio_track":
                jobs.append((r, str(out), resolve(r["src"], cfg, out, recipes), None, {}))
            else:  # speech turns carry their ambient clip in the background slot; blanks need nothing
                jobs.append((r, str(out), "", (ambient or {}).get(clotho) if clotho else None,
                             {n: wavs[n] for n in needs}))
        print(f"[render] {len(jobs)} recipes to render in this shard ({dict(counts)})", flush=True)
        if dry_run or not jobs:
            return counts
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                results = list(pool.map(render_one, jobs, chunksize=4))
        else:
            results = [render_one(job) for job in jobs]
        for (r, *_), status in zip(jobs, results):
            done["rendered" if status == "ok" else "failed"] += 1
            if status != "ok":
                print(f"[render] {r['id']}: {status}", flush=True)
        print(f"[render] {dict(done)}", flush=True)
        if not counts["waiting_source"] or not done["rendered"]:
            return counts + done


def write_rows(cfg: dict[str, Any], ann_dir: Path, out: Path, recipes: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Every row file with `@media/<id>` replaced by the rendered file; rows with a missing file are left out."""
    report = {}
    for path in row_files(ann_dir):
        rows, dropped = [], 0
        for row in io.read_jsonl(path):
            refs = [m.group(1) for s in strings(row) for m in [MEDIA_REF.match(s)] if m]
            if any(not media_path(out, recipes[mid]).is_file() for mid in refs):
                dropped += 1
                continue
            rows.append(release.map_strings(row, lambda s: resolve(s, cfg, out, recipes)
                                            if MEDIA_REF.match(s) else s))
        rel = path.relative_to(ann_dir).as_posix()
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        io.write_jsonl(out / rel, rows)
        report[rel] = len(rows)
        print(f"[rows] {rel}: {len(rows)} rows" + (f", {dropped} without media" if dropped else ""), flush=True)
    return report


def strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)
    elif isinstance(obj, str):
        yield obj


# ================================================================================================================
# stages
# ================================================================================================================

def rebuild(cfg: dict[str, Any], ann_dir: Path, out: Path, stage: str = "all", shard: int = 0, num_shards: int = 1,
            workers: int = 8, dry_run: bool = False, synthesizer: Any = None, transcriber: Any = None,
            question_tts_fn: Callable[[str, str, str], None] | None = None) -> None:
    opts = release.settings(cfg)
    work = paths.data_dir("rebuild_annotations")
    recipes = load_media(ann_dir)
    print(f"[rebuild] {len(recipes)} media recipes: "
          f"{dict(collections.Counter(r['kind'] for r in recipes.values()))}", flush=True)
    if stage == "all":
        if num_shards > 1:
            raise ValueError("--stage all runs in one process; run the stages one by one to shard them")
        stages = ["voices"] + ["tts", "asr"] * opts["attempts"] + ["render", "rows"]
    else:
        stages = [stage]
    for name in stages:
        if name == "voices":
            resolve_voices(cfg, recipes, work, dry_run)
            continue
        if name == "rows":
            if not dry_run:
                write_rows(cfg, ann_dir, out, recipes)
            continue
        voices_file = work / "voices.json"
        if not voices_file.is_file():
            print(f"[{name}] {voices_file} is missing: run --stage voices first", flush=True)
            return
        voices = json.loads(voices_file.read_text())
        rows = speech_rows(recipes, voices, work)
        if name == "tts":
            release.run_tts(cfg, rows, work, opts, shard, num_shards, dry_run, synthesizer)
        elif name == "asr":
            release.run_asr(cfg, rows, work, opts, shard, num_shards, dry_run, transcriber)
        elif name == "render":
            settle_takes(cfg, rows, work, opts, dry_run)
            wavs = {r["req_id"]: r["wav"] for r in rows}
            names = {r["ambient"]["clotho_file"] for r in recipes.values()
                     if r["kind"] == "speech" and r.get("ambient")}
            clotho = ((cfg.get("sources") or {}).get("audio_only") or {}).get("clotho_dir") or ""
            ambient = release.extract_clotho(clotho, names, work / "ambient_clips", dry_run) if names else {}
            run_render(cfg, recipes, out, wavs, shard, num_shards, workers, dry_run, ambient, voices, work,
                       question_tts_fn)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--annotations", required=True, help="folder with media.jsonl and the row files")
    ap.add_argument("--out", default="", help="output folder (default ${OMNISTREAM_WORKSPACE}/data/export)")
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8, help="render processes")
    ap.add_argument("--dry_run", action="store_true", help="print counts; no models, no media, no outputs")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, --num_shards)")
    cfg = config_lib.load(args.config)
    out = Path(args.out) if args.out else paths.data_dir("export")
    rebuild(cfg, Path(args.annotations), out, args.stage, args.shard, args.num_shards, args.workers, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
