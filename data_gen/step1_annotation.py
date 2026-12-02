#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 1 (basic annotation): native timestamped annotations and timestamped visual/audio captions.

Sources that ship dense native annotations (keysteps, step and error labels, sound events, dialogue turns, action
segments) contribute them directly. Sources that lack dense descriptions are captioned following EgoAVU: every
recording is tiled into 90 s compute units of 10 s chunks, each chunk gets a visual-only pass (plus higher-resolution
detail and 2 s micro rechecks when reflections or uncertain observations appear) and an audio-only pass, and the full
unit audio gets a fixed-bin sequence review. Visual claims are then verified by an independent model that may only
DELETE unsupported content (a deterministic validator rejects additions, rewrites, reordering and changed numbers);
a chunk without an accepted edit keeps no visual claims. Verified chunks are assembled into one absolute-time
timeline per recording.

Stages (`--stage`, run in this order by `all`):

1. `index`        adapters' `sources()` and `native_events()` -> sources.jsonl, native/<dataset>.jsonl
2. `units`        caption compute units for captioned sources -> captions/units.jsonl
3. `materialize`  cut the units (libx264 crf 23 + AAC) -> captions/units/<source>/<unit>.mp4
4. `caption`      visual/audio caption candidates (llm.captioner) -> captions/windows/<unit>/...
5. `verify`       deletion-only visual verification (llm.caption_verifier) -> cases/*/edited.json, verified.json
6. `tracks`       verified chunks + native events -> timelines.jsonl (+ timelines.done when coverage gates pass)
7. `speech`       who-speaks-when from Ego4D audio-visual diarization -> speech_timeline.jsonl
8. `avd`          Ego4D AVD camera-wearer questions: diarization-constrained ASR, then a causal assistant-directed
                  QA call (llm.avd_transcriber) -> avd/{requests,responses,qa_rows}.jsonl, avd/reference_bank.json

All outputs live under `${OMNISTREAM_WORKSPACE}/data/step1_annotation/`. Every stage skips work whose outputs exist
(`--overwrite` redoes it), `--shard/--num_shards` split the expensive stages, `--limit` truncates for smoke tests
and `--dry_run` only prints what would run.

Models used for the released data: captions by Qwen3-Omni-30B-A3B-Instruct (through an OpenAI-compatible endpoint),
deletion-only verification by an OpenAI GPT reasoning model (a chat call with the verification prompt and acceptance
rule), and the
Ego4D AVD transcription/QA by Gemini 3.1 Pro (default endpoint model name `gemini-3.1-pro-preview`).

Usage:
    python -m data_gen.step1_annotation --config configs/data/omnistream_instruct.yaml --stage all
    python -m data_gen.step1_annotation --config ... --stage caption --shard 3 --num_shards 16
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from omnistream import config as config_lib
from omnistream import io, media, paths
from data_gen import sources as S

STEP = "step1_annotation"
STAGES = ("index", "units", "materialize", "caption", "verify", "tracks", "speech", "avd")

# Every key of the `step1:` config section with its default (the values used for the released data).
STEP1_DEFAULTS: dict[str, Any] = {
    "caption_datasets": ["egoexo4d", "ego4d"],  # datasets whose sources (meta.caption true) are captioned
    "unit_s": 90.0,  # caption compute unit; never a QA or split identity
    "chunk_s": 10.0,  # caption chunk inside a unit
    "min_tail_s": 0.5,  # a shorter unit tail has nothing to caption
    "materialize_duration_tolerance_s": 0.6,  # a cut unit must match its planned duration within this
    "materialize_max_fail_share": 0.01,  # more failed cuts than this aborts the stage
    "visual_fps": 3.0,
    "visual_max_frames": 30,
    "visual_max_pixels": 301056,
    "visual_detail_fps": 5.0,
    "visual_detail_max_frames": 50,
    "visual_micro_s": 2.0,
    "visual_micro_fps": 10.0,
    "json_retries": 4,  # attempts per caption call until one complete JSON object parses
    "caption_max_attempts": 3,  # a unit that failed this often is left for the report
    "audio_similarity": False,  # source-agnostic acoustic similarity matrix (diagnostic only; needs librosa)
    "verify_retries": 2,  # retries after the first deletion-only edit attempt
    "keep_verify_evidence": False,  # keep the contact sheets after an accepted edit
    "min_verified_coverage": 0.95,  # share of chunks with an accepted edit, per (dataset, view)
    "max_missing_unit_share": 0.02,  # share of sources with an uncaptioned unit, per (dataset, view)
    "speech_merge_gap_s": 1.0,  # merge same-speaker transcription chunks closer than this
    "wearer_voice_refs": True,  # also cut each Ego4D video's camera-wearer voice (speech synthesis reference)
    "avd": {},  # see AVD_DEFAULTS
}
AVD_DEFAULTS: dict[str, Any] = {
    "pre_s": 30.0,  # causal video context before the camera-wearer question
    "min_query_s": 0.6,  # shortest isolated question interval
    "fps": 2,
    "frame_width": 640,
    "asr_max_tokens": 512,
    "max_tokens": 2048,
    "temperature": 0.1,
    "top_p": 0.9,
    "retries": 2,
    "retry_sleep_s": 2.0,
    "store_raw_response": False,
}


# ======================================================================================================
# Small shared helpers
# ======================================================================================================

def _out(*parts: str) -> Path:
    """Path under this step's output directory (writers create parent directories themselves)."""
    return paths.workspace().joinpath("data", STEP, *parts)


def _select(items: list[Any], args: argparse.Namespace) -> list[Any]:
    """This run's round-robin shard of `items`, truncated to `--limit`."""
    out = io.shard(list(items), args.shard, args.num_shards)
    return out[: args.limit] if args.limit else out


def _params(cfg: dict[str, Any]) -> dict[str, Any]:
    section = dict(cfg.get("step1") or {})
    p = S.merged(STEP1_DEFAULTS, section, "step1")
    p["avd"] = S.merged(AVD_DEFAULTS, section.get("avd"), "step1.avd")
    return p


def _client(cfg: dict[str, Any], role: str) -> Any:
    from omnistream import llm

    spec = (cfg.get("llm") or {}).get(role)
    if not spec:
        raise KeyError(f"set llm.{role} (base_url + model) in the data config")
    return llm.client(spec)


def _part(path: Path, shard: int, num_shards: int) -> Path:
    """Per-shard output file (the plain path when the stage runs as one shard)."""
    return path if num_shards <= 1 else path.with_name(f"{path.stem}.{shard:03d}-of-{num_shards:03d}{path.suffix}")


def _read_parts(path: Path) -> list[dict[str, Any]]:
    """Rows of `path` and of all its per-shard parts."""
    files = ([path] if path.is_file() else []) + sorted(path.parent.glob(f"{path.stem}.*-of-*{path.suffix}"))
    return [row for f in files for row in io.read_jsonl(f)]


def _safe(value: Any, limit: int = 96) -> str:
    raw = str(value or "").strip()
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "item"
    if len(clean) <= limit and clean == raw:
        return clean
    return f"{clean[: max(1, limit - 11)]}_{hashlib.sha1(raw.encode()).hexdigest()[:10]}"


def _completed_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _b64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _video_part(path: str | Path) -> dict[str, Any]:
    return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{_b64(path)}"}}


def _audio_part(path: str | Path) -> dict[str, Any]:
    return {"type": "input_audio", "input_audio": {"data": _b64(path), "format": "wav"}}


def _image_part(path: str | Path) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(path)}"}}


def _sha256(value: bytes | str) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


# ======================================================================================================
# Stage 1: index (sources + native annotations from the adapters)
# ======================================================================================================

def stage_index(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Write sources/<dataset>.jsonl, native/<dataset>.jsonl and the merged sources.jsonl."""
    names = S.enabled(cfg)
    for name in names:
        src_path, native_path = _out("sources", f"{name}.jsonl"), _out("native", f"{name}.jsonl")
        if src_path.is_file() and not args.overwrite:
            print(f"[index] {name}: exists, skipped", flush=True)
            continue
        mod = S.adapter(name)
        ctx = S.Context(cfg, name, _out("work", name), limit=args.limit, dry_run=args.dry_run)
        rows = mod.sources(ctx)
        if args.limit:
            rows = rows[: args.limit]
        native = []
        if hasattr(mod, "native_events"):
            for src in rows:
                events = mod.native_events(ctx, src)
                if events:
                    native.append({"source_id": src["source_id"], "dataset": name, "events": events})
        print(f"[index] {name}: {len(rows)} sources, {len(native)} with native events", flush=True)
        if args.dry_run:
            continue
        io.write_jsonl(native_path, native)
        io.write_jsonl(src_path, rows)  # written last: its presence marks the dataset as indexed
    if not args.dry_run:
        merged = [row for name in names if _out("sources", f"{name}.jsonl").is_file()
                  for row in io.read_jsonl(_out("sources", f"{name}.jsonl"))]
        io.write_jsonl(_out("sources.jsonl"), merged)


def _load_sources() -> list[dict[str, Any]]:
    path = _out("sources.jsonl")
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run --stage index first")
    return list(io.read_jsonl(path))


def _load_native() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(_out("native").glob("*.jsonl")):
        for row in io.read_jsonl(path):
            out[row["source_id"]] = row.get("events") or []
    return out


# ======================================================================================================
# Stage 2-3: caption compute units and their clips
# ======================================================================================================

def caption_units(src: dict[str, Any], unit_s: float, min_tail_s: float, root: Path) -> list[dict[str, Any]]:
    """Tile one source (or its `meta.caption_spans`) continuously into compute units; the last unit is the tail.

    Units are resumable compute containers only: the timeline, QA and split identity stay the source recording.
    """
    meta = src.get("meta") or {}
    duration = float(src.get("duration_s") or 0.0)
    spans = meta.get("caption_spans") or [[0.0, duration]]
    native, view, cam = str(meta.get("native_id") or src["source_id"]), src.get("view") or "", meta.get("cam", "")
    # Exo cameras carry no microphone: their audio is the take microphone captioned once on the ego track.
    audio_src = "" if view == "exo" else (meta.get("audio_src") or "")
    has_audio = False if view == "exo" else (bool(meta["has_audio"]) if "has_audio" in meta else bool(audio_src))
    route = meta.get("audio_route") or ("unit_audio" if has_audio else
                                        "take_audio_from_ego_track" if view == "exo" else "no_audio_stream")
    rows, index = [], 0
    for span_start, span_end in spans:
        span_start, span_end = float(span_start), min(float(span_end), duration or float(span_end))
        for i in range(max(1, math.ceil((span_end - span_start) / unit_s - 1e-6))):
            s = round(span_start + i * unit_s, 3)
            e = round(min(span_end, s + unit_s), 3)
            if e - s < min_tail_s:
                continue
            digest = S.stable_hash(src["source_id"], s, e, cam, n=8)
            uid = f"{src['dataset']}_{view}_{_safe(native, 60)}_{index:03d}_{digest}"
            rows.append({
                "unit_uid": uid, "source_id": src["source_id"], "dataset": src["dataset"], "view": view,
                "raw_video_path": src.get("video_path"), "audio_src": audio_src,
                "clip_path": str(root / _safe(src["source_id"]) / f"{uid}.mp4"), "unit_index": index,
                "start_s": s, "end_s": e, "duration_s": round(e - s, 3), "has_audio": has_audio,
                "audio_route": route, "prompt_set": meta.get("prompt_set") or ("exo" if view == "exo" else "ego"),
                "take_uid": meta.get("take_uid"), "cam": cam,
            })
            index += 1
    return rows


def stage_units(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    """Plan the caption units of every captioned source -> captions/units.jsonl."""
    rows = [s for s in _load_sources()
            if s["dataset"] in p["caption_datasets"] and (s.get("meta") or {}).get("caption")]
    if args.limit:
        rows = rows[: args.limit]
    units = [u for s in rows for u in caption_units(s, float(p["unit_s"]), float(p["min_tail_s"]),
                                                    _out("captions", "units"))]
    chunks = sum(math.ceil(u["duration_s"] / float(p["chunk_s"]) - 1e-6) for u in units)
    print(f"[units] {len(rows)} sources -> {len(units)} units, {chunks} chunks, "
          f"{sum(s.get('duration_s') or 0 for s in rows) / 3600:.2f} h", flush=True)
    if not args.dry_run:
        io.write_jsonl(_out("captions", "units.jsonl"), units)


def _load_units() -> list[dict[str, Any]]:
    path = _out("captions", "units.jsonl")
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run --stage units first")
    return list(io.read_jsonl(path))


def _valid_clip(path: Path, want_s: float, need_audio: bool, tolerance_s: float) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    duration, has_video, has_audio = S.probe_media(path)
    return has_video and abs(duration - want_s) < tolerance_s and (has_audio or not need_audio)


def cut_unit(unit: dict[str, Any], tolerance_s: float) -> str:
    """Cut one unit at native resolution (libx264 veryfast crf 23, AAC, +faststart). Resumable."""
    dst, want, aud = Path(unit["clip_path"]), float(unit["duration_s"]), unit.get("audio_src") or ""
    need_audio = bool(aud)
    if _valid_clip(dst, want, need_audio, tolerance_s):
        return "skipped"
    if dst.exists():
        dst.unlink()
    cmd = ["-ss", str(unit["start_s"]), "-i", str(unit["raw_video_path"])]
    if aud:  # separate synchronized microphone track (e.g. the Ego-Exo4D Aria audio)
        cmd += ["-ss", str(unit["start_s"]), "-i", aud]
    cmd += ["-t", str(unit["duration_s"]), "-map", "0:v:0"]
    if aud:
        cmd += ["-map", "1:a:0", "-c:a", "aac"]
    elif unit.get("has_audio"):
        cmd += ["-map", "0:a?", "-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"]
    if not S.run_ffmpeg(cmd, dst) or not _valid_clip(dst, want, need_audio, tolerance_s):
        if dst.exists():
            dst.unlink()
        return "failed"
    return "completed"


def stage_materialize(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    units = _select(_load_units(), args)
    print(f"[materialize] {len(units)} units in this shard", flush=True)
    if args.dry_run:
        return
    results = Counter()
    fails = []
    for unit in units:
        status = cut_unit(unit, float(p["materialize_duration_tolerance_s"]))
        results[status] += 1
        if status == "failed":
            fails.append(unit["unit_uid"])
    summary = {"units": len(units), **results, "failures": fails[:50]}
    S.write_json(_part(_out("captions", "status", "materialize.json"), args.shard, args.num_shards), summary)
    print(f"[materialize] {summary}", flush=True)
    # A corrupt recording later drops its whole timeline; more than the allowed share is a real problem.
    if len(fails) > float(p["materialize_max_fail_share"]) * max(1, len(units)):
        raise SystemExit(f"materialize: {len(fails)} of {len(units)} cuts failed")


# ======================================================================================================
# Stage 4: visual / audio captions (one OpenAI-compatible multimodal endpoint)
# ======================================================================================================

JSON_RETRY_TEXT = ("Your previous response was not one complete JSON object matching the schema. Return only the "
                   "corrected JSON object now.")
PROMPT_FILES = {
    "visual_chunk": "step1_visual_chunk", "visual_detail": "step1_visual_detail",
    "visual_micro": "step1_visual_micro", "visual_delete_verify": "step1_visual_delete_verify",
    "audio_chunk": "step1_audio_chunk", "audio_sequence": "step1_audio_sequence",
}
EXO_PROMPTS = ("visual_chunk", "visual_detail", "visual_micro")  # third-person wording, same schema


def caption_prompts(prompt_set: str) -> dict[str, str]:
    """Caption system prompts (stripped); `exo` swaps the visual prompts."""
    out = {key: S.load_prompt(name).strip() for key, name in PROMPT_FILES.items()}
    if prompt_set == "exo":
        out.update({key: S.load_prompt(f"{PROMPT_FILES[key]}_exo").strip() for key in EXO_PROMPTS})
    return out


def extract_json_object(text: str, required_keys: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Longest JSON object in `text` that has every required key (code fences ignored)."""
    cleaned = re.sub(r"```(?:json)?", "", str(text).strip(), flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, consumed = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and all(key in value for key in required_keys):
            candidates.append((consumed, value))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def decoding(attempt: int) -> dict[str, Any]:
    """Caption decoding per attempt: greedy, then T=0.1 / top-p 0.9, then T=0.7 / top-p 0.9 / repetition 1.15."""
    if attempt == 1:
        return {"temperature": 0.0}
    if attempt == 2:
        return {"temperature": 0.1, "top_p": 0.9}
    return {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15}


def model_json_call(client: Any, *, system: str, media: dict[str, Any], media_ref: str, text: str,
                    trace_base: Path, max_tokens: int, required_keys: tuple[str, ...], retries: int,
                    mm_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """One caption call: retry until a complete JSON object with the required keys parses; every attempt traced."""
    last_error = ""
    for attempt in range(1, retries + 1):
        content = [media, {"type": "text", "text": text}]
        if attempt > 1:
            content.append({"type": "text", "text": JSON_RETRY_TEXT})
        opts = decoding(attempt)
        extra = {"mm_processor_kwargs": {**(mm_kwargs or {}), "use_audio_in_video": False}}
        if "repetition_penalty" in opts:
            extra["repetition_penalty"] = opts.pop("repetition_penalty")
        started = time.time()
        trace: dict[str, Any] = {"attempt": attempt, "system_prompt": system, "media": media_ref,
                                 "user_text": [part["text"] for part in content[1:]], "max_tokens": max_tokens,
                                 "decoding": {**opts, **{k: v for k, v in extra.items() if k != "mm_processor_kwargs"}},
                                 "mm_processor_kwargs": extra["mm_processor_kwargs"], "started_at": started}
        try:
            reply = client.chat([{"role": "system", "content": system}, {"role": "user", "content": content}],
                                max_tokens=max_tokens, extra_body=extra, **opts).strip()
            parsed = extract_json_object(reply, required_keys)
            trace.update(raw_response=reply, parsed_response=parsed, elapsed_s=round(time.time() - started, 3),
                         status="complete" if parsed is not None else "invalid_json")
            S.write_json(trace_base.with_name(f"{trace_base.name}_attempt{attempt}.json"), trace)
            if parsed is not None:
                return parsed
            last_error = "no complete JSON object"
        except Exception as exc:  # noqa: BLE001 - keep the trace and retry
            last_error = f"{type(exc).__name__}: {exc}"[:1500]
            trace.update(status="error", error=last_error, elapsed_s=round(time.time() - started, 3))
            S.write_json(trace_base.with_name(f"{trace_base.name}_attempt{attempt}.json"), trace)
    raise RuntimeError(f"model returned no valid JSON: {last_error}")


def cut_video_interval(video: Path, start: float, end: float, out: Path) -> Path:
    """Exact visual-only interval of a unit clip (the media the visual passes see)."""
    if not S.run_ffmpeg(["-ss", f"{start:.3f}", "-i", str(video), "-t", f"{end - start:.3f}", "-an",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-movflags", "+faststart"], out):
        raise RuntimeError(f"video interval extraction failed: {video} {start}-{end}")
    return out


def ffmpeg_audio_chunk(video: Path, start: float, duration: float, out: Path) -> None:
    """Mono 16 kHz PCM interval of a clip (the audio-only passes hear only this)."""
    if out.is_file() and out.stat().st_size > 1024:
        return
    if not S.run_ffmpeg(["-ss", str(start), "-i", str(video), "-t", str(duration), "-vn", "-ac", "1",
                         "-ar", "16000", "-c:a", "pcm_s16le"], out, timeout=300):
        raise RuntimeError(f"audio extraction failed: {video}")


def clamp_offset(value: Any, duration: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return round(max(0.0, min(duration, number)), 2)


def _timed_items(items: Any, chunk_id: int, start: float, duration: float, prefix: str) -> list[dict[str, Any]]:
    out = []
    for index, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        local_start = clamp_offset(item.get("start_offset_s"), duration)
        local_end = max(local_start, clamp_offset(item.get("end_offset_s"), duration))
        out.append({**item, "event_id": f"{prefix[0]}{chunk_id:02d}_{prefix[1:]}{index:02d}",
                    "start_offset_s": local_start, "end_offset_s": local_end,
                    "start_s": round(start + local_start, 2), "end_s": round(start + local_end, 2)})
    return out


def normalize_visual(value: dict[str, Any], chunk_id: int, start: float, end: float) -> dict[str, Any]:
    """Clamp action offsets to the chunk, add event ids and unit-local times; drop malformed items."""
    return {
        "scene": str(value.get("scene") or "").strip(),
        "people": [item for item in value.get("people") or [] if isinstance(item, dict)],
        "actions": _timed_items(value.get("actions"), chunk_id, start, end - start, "va"),
        "objects": [item for item in value.get("objects") or [] if isinstance(item, dict)],
        "scene_changes": [str(item) for item in value.get("scene_changes") or []],
        "uncertain_observations": [str(item) for item in value.get("uncertain_observations") or []],
    }


def normalize_audio(value: dict[str, Any], chunk_id: int, start: float, end: float) -> dict[str, Any]:
    return {
        "speech": _timed_items(value.get("speech"), chunk_id, start, end - start, "asp"),
        "sounds": _timed_items(value.get("sounds"), chunk_id, start, end - start, "aso"),
        "ambient": [str(item) for item in value.get("ambient") or []],
        "silence_or_no_significant_audio": bool(value.get("silence_or_no_significant_audio")),
        "uncertain_observations": [str(item) for item in value.get("uncertain_observations") or []],
    }


def normalize_audio_sequence(value: dict[str, Any], duration: float, chunk_seconds: float) -> dict[str, Any]:
    """One entry per fixed bin (missing bins filled with neutral values), in chronological order."""
    expected = math.ceil(duration / chunk_seconds)
    supplied = {int(item.get("chunk_id")): item for item in value.get("chunks") or []
                if isinstance(item, dict) and str(item.get("chunk_id", "")).isdigit()}
    chunks = []
    for chunk_id in range(expected):
        item = supplied.get(chunk_id) or {}
        start = round(chunk_id * chunk_seconds, 2)
        chunks.append({
            "chunk_id": chunk_id, "start_s": start, "end_s": round(min(duration, start + chunk_seconds), 2),
            "acoustic_summary": str(item.get("acoustic_summary") or "").strip(),
            "recurring_pattern_id": item.get("recurring_pattern_id"),
            "continuity_with_previous": str(item.get("continuity_with_previous") or "uncertain"),
            "source_hypotheses": [str(source) for source in item.get("source_hypotheses") or []],
            "speech": [str(speech) for speech in item.get("speech") or []],
            "confidence": item.get("confidence"),
        })
    return {"review_type": "audio_only_full_track_fixed_10s_bins", "chunks": chunks,
            "global_patterns": [item for item in value.get("global_patterns") or [] if isinstance(item, dict)]}


def flatten_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).casefold()


def needs_visual_detail(value: dict[str, Any]) -> bool:
    searchable = flatten_text({k: value.get(k) for k in ("scene", "people", "objects", "scene_changes")})
    return "mirror" in searchable or "reflection" in searchable or bool(value.get("uncertain_observations"))


def needs_visual_micro(value: dict[str, Any]) -> bool:
    searchable = flatten_text({k: value.get(k) for k in ("scene", "people", "objects")})
    return "mirror" in searchable or "reflection" in searchable


def _description_tokens(value: Any) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", str(value or "").casefold()) if word not in {"a", "an", "the"}}


def merge_people_entries(primary: list[Any], secondary: list[Any]) -> list[dict[str, Any]]:
    """Merge people without retaining article-only duplicates from a second pass."""
    combined = [dict(item) for item in primary if isinstance(item, dict)]
    for item in secondary:
        if not isinstance(item, dict):
            continue
        role = str(item.get("person") or "")
        tokens = _description_tokens(item.get("description"))
        duplicate_index = None
        for index, existing in enumerate(combined):
            if str(existing.get("person") or "") != role:
                continue
            existing_tokens = _description_tokens(existing.get("description"))
            if tokens == existing_tokens or (role == "wearer" and tokens and existing_tokens
                                             and (tokens <= existing_tokens or existing_tokens <= tokens)):
                duplicate_index = index
                break
        if duplicate_index is None:
            combined.append(item)
        elif len(tokens) > len(_description_tokens(combined[duplicate_index].get("description"))):
            combined[duplicate_index] = item
    return combined


def _merge_named(merged: dict[str, Any], extra: dict[str, Any]) -> None:
    """Append `extra`'s objects / scene changes not already present (by name / text, case-insensitive)."""
    for field, identity in (("objects", lambda item: str(item.get("name") or "").casefold()),
                            ("scene_changes", lambda item: str(item).casefold())):
        combined = list(merged.get(field) or [])
        seen = {identity(item) for item in combined if isinstance(item, dict) or field == "scene_changes"}
        for item in extra.get(field) or []:
            if not (isinstance(item, dict) or field == "scene_changes"):
                continue
            key = identity(item)
            if key and key not in seen:
                combined.append(item)
                seen.add(key)
        merged[field] = combined


def merge_visual_passes(first: dict[str, Any], detail: dict[str, Any]) -> dict[str, Any]:
    """Prefer the detail pass while retaining distinct grounded context from the first pass."""
    merged = dict(detail)
    if not str(merged.get("scene") or "").strip():
        merged["scene"] = first.get("scene") or ""
    if not merged.get("actions"):
        merged["actions"] = first.get("actions") or []
    merged["people"] = merge_people_entries(list(merged.get("people") or []), list(first.get("people") or []))
    _merge_named(merged, first)
    if "uncertain_observations" not in merged:
        merged["uncertain_observations"] = first.get("uncertain_observations") or []
    return merged


def merge_visual_micro(base: dict[str, Any], micro: dict[str, Any], offset: float) -> dict[str, Any]:
    """Shift a micro pass into chunk offsets and append its new actions, people, objects and uncertainties."""
    merged = dict(base)

    def key(item: dict[str, Any]) -> tuple:
        return (str(item.get("description") or "").casefold(), round(float(item.get("start_offset_s") or 0.0), 1),
                round(float(item.get("end_offset_s") or 0.0), 1))

    existing = list(merged.get("actions") or [])
    seen = {key(item) for item in existing if isinstance(item, dict)}
    for item in micro.get("actions") or []:
        if not isinstance(item, dict):
            continue
        shifted = dict(item)
        shifted["start_offset_s"] = round(offset + float(item.get("start_offset_s") or 0.0), 2)
        shifted["end_offset_s"] = round(offset + float(item.get("end_offset_s") or 0.0), 2)
        if key(shifted) not in seen:
            existing.append(shifted)
            seen.add(key(shifted))
    merged["actions"] = existing
    merged["people"] = merge_people_entries(list(merged.get("people") or []), list(micro.get("people") or []))
    _merge_named(merged, micro)
    uncertainties = list(merged.get("uncertain_observations") or [])
    for item in micro.get("uncertain_observations") or []:
        if str(item) not in uncertainties:
            uncertainties.append(str(item))
    merged["uncertain_observations"] = uncertainties
    return merged


VISUAL_REQUIRED = ("scene", "people", "actions", "objects")


def generate_case(client: Any, case: dict[str, Any], out_dir: Path, prompts: dict[str, str],
                  p: dict[str, Any]) -> dict[str, Any]:
    """Visual candidate for one 10 s chunk: first pass, detail recheck, 2 s micro rechecks, editor request."""
    case_id, uid, chunk_id = str(case["case_id"]), str(case["video_uid"]), int(case.get("chunk_id", 0))
    video, full_duration = Path(case["video"]), float(case["duration_s"])
    start = float(case.get("start_s", 0.0))
    end = min(full_duration, float(case.get("end_s", start + 10.0)))
    duration = end - start
    if not video.is_file():
        raise FileNotFoundError(video)
    if duration <= 0:
        raise ValueError(f"{case_id}: invalid interval {start}-{end}")
    case_dir = out_dir / "cases" / case_id
    traces, media = case_dir / "traces", case_dir / "media"
    retries, max_pixels = int(p["json_retries"]), int(p["visual_max_pixels"])
    interval = cut_video_interval(video, start, end, media / "visual.mp4")
    header = (f"Video UID: {uid}\nFull clip duration: {full_duration:.2f} seconds.\n"
              f"This chunk covers absolute time {start:.2f}-{end:.2f} seconds.\n")
    max_frames = int(p["visual_max_frames"])
    visual_raw = model_json_call(
        client, system=prompts["visual_chunk"], media=_video_part(interval), media_ref=f"{video}#{start}-{end}",
        text=header + "All output offsets must be relative to this chunk. Produce the visual JSON now.",
        trace_base=traces / "visual", max_tokens=1000, required_keys=VISUAL_REQUIRED, retries=retries,
        mm_kwargs={"fps": float(p["visual_fps"]), "min_frames": min(8, max_frames), "max_frames": max_frames,
                   "min_pixels": 25088, "max_pixels": max_pixels})
    detail_used = needs_visual_detail(visual_raw)
    if detail_used:
        detail_frames = int(p["visual_detail_max_frames"])
        detail = model_json_call(
            client, system=prompts["visual_detail"], media=_video_part(interval), media_ref=f"{video}#{start}-{end}",
            text=(header + "All output offsets must be relative to this chunk.\nLower-resolution first pass:\n"
                  f"{json.dumps(visual_raw, ensure_ascii=False)}\n"
                  "Reinspect the video and produce the complete replacement visual JSON now."),
            trace_base=traces / "visual_detail", max_tokens=1400, required_keys=VISUAL_REQUIRED, retries=retries,
            mm_kwargs={"fps": float(p["visual_detail_fps"]), "min_frames": min(16, detail_frames),
                       "max_frames": detail_frames, "min_pixels": 50176, "max_pixels": max_pixels})
        visual_raw = merge_visual_passes(visual_raw, detail)
    micro_passes = 0
    if needs_visual_micro(visual_raw):
        micro_s, micro_fps = float(p["visual_micro_s"]), float(p["visual_micro_fps"])
        for micro_id in range(math.ceil(duration / micro_s)):
            micro_offset = round(micro_id * micro_s, 2)
            micro_duration = min(micro_s, duration - micro_offset)
            if micro_duration <= 0:
                continue
            micro_start = round(start + micro_offset, 2)
            micro_end = round(micro_start + micro_duration, 2)
            clip = cut_video_interval(video, micro_start, micro_end, media / f"visual_micro_{micro_id:02d}.mp4")
            frames = math.ceil(micro_duration * micro_fps)
            micro_raw = model_json_call(
                client, system=prompts["visual_micro"], media=_video_part(clip),
                media_ref=f"{video}#{micro_start}-{micro_end}",
                text=(f"Video UID: {uid}\nParent 10-second chunk: {start:.2f}-{end:.2f}s.\n"
                      f"This short interval: absolute {micro_start:.2f}-{micro_end:.2f}s; duration "
                      f"{micro_duration:.2f}s.\nAll output offsets must be relative to this short interval. Produce "
                      "the fine-grained visual JSON now."),
                trace_base=traces / f"visual_micro_{micro_id:02d}", max_tokens=800, required_keys=VISUAL_REQUIRED,
                retries=retries, mm_kwargs={"fps": micro_fps, "min_frames": min(8, frames),
                                            "max_frames": max(8, frames), "min_pixels": 50176,
                                            "max_pixels": max_pixels})
            visual_raw = merge_visual_micro(visual_raw, micro_raw, micro_offset)
            micro_passes += 1
    for clip in media.glob("visual*.mp4"):  # interval cuts are cheap to redo; keep only the audio
        clip.unlink()
    candidate_path = case_dir / "candidate.json"
    S.write_json(candidate_path, visual_raw)
    S.write_json(case_dir / "normalized_candidate.json", normalize_visual(visual_raw, chunk_id, start, end))
    S.write_json(case_dir / "editor_request.json", {
        "case_id": case_id, "video_uid": uid, "video": str(video), "start_s": start, "end_s": end,
        "audio_is_forbidden": True, "editor_system_prompt": prompts["visual_delete_verify"],
        "candidate_path": str(candidate_path), "edited_output_path": str(case_dir / "edited.json"),
        "candidate": visual_raw})
    result = {"case_id": case_id, "status": "candidate_ready", "candidate_path": str(candidate_path),
              "detail_pass": detail_used, "micro_passes": micro_passes}
    S.write_json(case_dir / "status.json", result)
    return result


def generate_audio_chunk(client: Any, case: dict[str, Any], case_dir: Path, system: str,
                         retries: int) -> tuple[dict[str, Any], Path]:
    output, audio_path = case_dir / "audio.json", case_dir / "media" / "audio.wav"
    existing = _completed_json(output)
    if existing is not None:
        return existing, audio_path
    start, end = float(case["start_s"]), float(case["end_s"])
    ffmpeg_audio_chunk(Path(case["video"]), start, end - start, audio_path)
    raw = model_json_call(
        client, system=system, media=_audio_part(audio_path), media_ref=str(audio_path),
        text=(f"Video UID: {case['video_uid']}\nFull clip duration: {float(case['duration_s']):.2f} seconds.\n"
              f"This audio chunk covers absolute time {start:.2f}-{end:.2f} seconds.\n"
              "All output offsets must be relative to this chunk. Produce the audio JSON now."),
        trace_base=case_dir / "traces" / "audio", max_tokens=750, required_keys=("speech", "sounds", "ambient"),
        retries=retries)
    normalized = normalize_audio(raw, int(case["chunk_id"]), start, end)
    S.write_json(output, normalized)
    return normalized, audio_path


def compute_audio_signal_similarity(audio_paths: list[Path]) -> dict[str, Any]:
    """Source-agnostic acoustic similarity between fixed chunks (diagnostic; needs librosa + numpy)."""
    import librosa
    import numpy as np

    vectors = []
    for path in audio_paths:
        waveform, sample_rate = librosa.load(path, sr=16000, mono=True)
        rms_scalar = float(np.sqrt(np.mean(waveform * waveform))) if waveform.size else 0.0
        waveform = waveform / max(rms_scalar, 1e-8)
        mel = librosa.feature.melspectrogram(y=waveform, sr=sample_rate, n_fft=1024, hop_length=160, n_mels=64,
                                             power=2)
        mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=np.max), n_mfcc=20)
        contrast = librosa.feature.spectral_contrast(y=waveform, sr=sample_rate, n_fft=1024, hop_length=160)
        zero_crossing = librosa.feature.zero_crossing_rate(waveform, frame_length=1024, hop_length=160)
        rms = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=160)
        vectors.append(np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1), contrast.mean(axis=1), contrast.std(axis=1),
            np.asarray([zero_crossing.mean(), zero_crossing.std(), rms.std() / max(float(rms.mean()), 1e-8)])]))
    matrix = np.stack(vectors)
    standardized = (matrix - matrix.mean(axis=0)) / (matrix.std(axis=0) + 1e-6)
    standardized /= np.linalg.norm(standardized, axis=1, keepdims=True) + 1e-8
    similarities = standardized @ standardized.T
    top_matches = []
    for chunk_id, row in enumerate(similarities):
        matches = [{"chunk_id": int(other), "similarity": round(float(row[other]), 3)}
                   for other in np.argsort(-row) if int(other) != chunk_id][:4]
        top_matches.append({"chunk_id": chunk_id, "matches": matches})
    return {"method": "normalized_mfcc_spectral_contrast_zcr_rms_cosine",
            "interpretation": ("Higher values indicate more similar source-agnostic spectral/rhythmic texture; "
                               "similarity does not by itself identify the sound source."),
            "chunk_ids": list(range(len(audio_paths))),
            "cosine_similarity": [[round(float(value), 3) for value in row] for row in similarities],
            "top_matches": top_matches}


def caption_unit(client: Any, unit: dict[str, Any], p: dict[str, Any], window_dir: Path) -> dict[str, Any]:
    """Caption one unit: per chunk visual candidate (+ audio when the unit has audio), then the sequence review."""
    uid = str(unit["unit_uid"])
    video = Path(str(unit["clip_path"]))
    if not video.is_file():
        raise FileNotFoundError(video)
    prompts = caption_prompts(unit.get("prompt_set") or "ego")
    has_audio, route = bool(unit.get("has_audio")), unit.get("audio_route") or "no_audio_stream"
    duration, chunk_s, retries = float(unit["duration_s"]), float(p["chunk_s"]), int(p["json_retries"])
    chunks, audio_paths = [], []
    for chunk_id in range(math.ceil(duration / chunk_s - 1e-6)):
        start = round(chunk_id * chunk_s, 2)
        case = {"case_id": f"chunk_{chunk_id:02d}", "chunk_id": chunk_id, "video_uid": uid, "video": str(video),
                "duration_s": duration, "start_s": start, "end_s": round(min(duration, start + chunk_s), 2)}
        case_dir = window_dir / "cases" / case["case_id"]
        if _completed_json(case_dir / "candidate.json") is None:
            generate_case(client, case, window_dir, prompts, p)
        visual_raw = _completed_json(case_dir / "candidate.json")
        if visual_raw is None:
            raise RuntimeError(f"missing visual candidate after generation: {case_dir}")
        visual = _completed_json(case_dir / "normalized_candidate.json") or normalize_visual(
            visual_raw, chunk_id, float(case["start_s"]), float(case["end_s"]))
        if has_audio:
            audio, audio_path = generate_audio_chunk(client, case, case_dir, prompts["audio_chunk"], retries)
            audio_paths.append(audio_path)
        else:  # exo units hear the take microphone through the ego track; silent takes have no audio
            audio = normalize_audio({"speech": [], "sounds": [], "ambient": []}, chunk_id, float(case["start_s"]),
                                    float(case["end_s"]))
            audio["audio_route"] = route
        chunks.append({"chunk_id": chunk_id, "start_s": case["start_s"], "end_s": case["end_s"],
                       "visual_candidate": visual, "audio": audio, "visual_verified": False})
        S.write_json(window_dir / "chunks" / f"chunk_{chunk_id:02d}.json", chunks[-1])
    if has_audio:
        sequence = _completed_json(window_dir / "audio_sequence_review.json")
        if sequence is None:
            full_audio = window_dir / "media" / "full_audio.wav"
            ffmpeg_audio_chunk(video, 0.0, duration, full_audio)
            raw = model_json_call(
                client, system=prompts["audio_sequence"], media=_audio_part(full_audio), media_ref=str(full_audio),
                text=(f"Video UID: {uid}\nAudio duration: {duration:.2f} seconds.\n"
                      f"Fixed interval size: {chunk_s:.2f} seconds.\n"
                      "Listen independently to the full audio and return the fixed-bin JSON now."),
                trace_base=window_dir / "traces" / "audio_sequence", max_tokens=2600,
                required_keys=("chunks", "global_patterns"), retries=retries)
            sequence = normalize_audio_sequence(raw, duration, chunk_s)
            S.write_json(window_dir / "audio_sequence_review.json", sequence)
        similarity = _completed_json(window_dir / "audio_signal_similarity.json")
        if similarity is None:
            similarity = (compute_audio_signal_similarity(audio_paths) if p["audio_similarity"]
                          else {"status": "not_computed"})
            S.write_json(window_dir / "audio_signal_similarity.json", similarity)
    else:
        sequence = {"chunks": [], "global_patterns": [], "audio_route": route}
        similarity = {"audio_route": route}
    S.write_json(window_dir / "qwen_observations.json", {
        "schema_version": "caption-evidence-1", "window": unit, "video_uid": uid, "duration_s": duration,
        "chunk_seconds": chunk_s, "chunks": chunks, "audio_sequence_review": sequence,
        "audio_signal_similarity": similarity, "visual_verification_status": "pending", "audio_route": route,
        "prompt_set": unit.get("prompt_set") or "ego"})
    result = {"window_uid": uid, "status": "complete", "chunk_count": len(chunks), "window_dir": str(window_dir)}
    S.write_json(window_dir / "qwen_complete.json", result)
    return result


def stage_caption(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    units = _select(_load_units(), args)
    todo = [u for u in units if args.overwrite or not (_out("captions", "windows", u["unit_uid"])
                                                        / "qwen_complete.json").is_file()]
    print(f"[caption] {len(units)} units in this shard, {len(todo)} to caption", flush=True)
    if args.dry_run or not todo:
        return
    client = _client(cfg, "captioner")
    done = failed = 0
    for unit in todo:
        uid = unit["unit_uid"]
        window_dir = _out("captions", "windows", uid)
        fail_path = _out("captions", "failures", f"{uid}.json")
        prior = _completed_json(fail_path) or {"attempts": 0}
        if prior["attempts"] >= int(p["caption_max_attempts"]):
            continue
        if args.overwrite and window_dir.is_dir():
            shutil.rmtree(window_dir)
        try:
            caption_unit(client, unit, p, window_dir)
            done += 1
        except Exception as exc:  # noqa: BLE001 - one bad unit must not stop the shard
            failed += 1
            S.write_json(fail_path, {"attempts": prior["attempts"] + 1, "error_type": type(exc).__name__,
                                     "error": str(exc)[:2000], "traceback": traceback.format_exc()[-6000:]})
        print(f"[caption] {uid} done={done} failed={failed}", flush=True)
    S.write_json(_part(_out("captions", "status", "caption.json"), args.shard, args.num_shards),
                 {"selected": len(units), "completed": done, "failed": failed})


# ======================================================================================================
# Stage 5: deletion-only visual verification
# ======================================================================================================

VISUAL_KEYS = ("scene", "people", "actions", "objects", "scene_changes", "uncertain_observations")
VISUAL_ITEM_REQUIRED_KEYS = {
    "people": ("person", "description"),
    "actions": ("start_offset_s", "end_offset_s", "actor", "description", "visibility", "confidence"),
    "objects": ("name", "state_or_location", "confidence"),
}
DELETION_POLICY = "deletion_only_character_and_token_subsequence_with_ordered_structure"


class DeletionOnlyViolation(ValueError):
    """Raised when an edited caption introduces or rearranges information."""


def _jpath(parent: str, child: str | int) -> str:
    return f"{parent}.{child}" if isinstance(child, str) else f"{parent}[{child}]"


def is_string_deletion(original: str, edited: str) -> bool:
    """Require both character and whole-token order-preserving deletion."""
    cursor = 0
    for character in edited:
        cursor = original.find(character, cursor)
        if cursor < 0:
            return False
        cursor += 1
    original_tokens = re.findall(r"\w+|[^\w\s]", original, flags=re.UNICODE)
    token_cursor = 0
    for token in re.findall(r"\w+|[^\w\s]", edited, flags=re.UNICODE):
        try:
            token_cursor = original_tokens.index(token, token_cursor) + 1
        except ValueError:
            return False
    return True


def deletion_only_errors(original: Any, edited: Any, path: str = "$") -> list[str]:
    """Deterministic errors for additions, rewrites or reordering (empty list = a pure deletion)."""
    if isinstance(original, dict):
        if not isinstance(edited, dict):
            return [f"{path}: expected object, got {type(edited).__name__}"]
        added = sorted(set(edited) - set(original))
        if added:
            return [f"{path}: added keys {added}"]
        errors: list[str] = []
        for key, value in edited.items():
            errors.extend(deletion_only_errors(original[key], value, _jpath(path, key)))
        return errors
    if isinstance(original, list):
        if not isinstance(edited, list):
            return [f"{path}: expected array, got {type(edited).__name__}"]
        original_cursor = 0
        for edited_index, edited_item in enumerate(edited):
            match = None
            for original_index in range(original_cursor, len(original)):
                if not deletion_only_errors(original[original_index], edited_item, _jpath(path, edited_index)):
                    match = original_index
                    break
            if match is None:
                return [f"{_jpath(path, edited_index)}: item was added, rewritten, or reordered"]
            original_cursor = match + 1
        return []
    if isinstance(original, str):
        if not isinstance(edited, str):
            return [f"{path}: expected string, got {type(edited).__name__}"]
        if not is_string_deletion(original, edited):
            return [f"{path}: text contains inserted or reordered characters"]
        return []
    if type(original) is not type(edited) or original != edited:
        return [f"{path}: scalar changed from {original!r} to {edited!r}"]
    return []


def validate_visual_shape(value: Any) -> list[str]:
    """Keep the edited output consumable by `normalize_visual`."""
    if not isinstance(value, dict):
        return ["$: edited visual caption must be an object"]
    errors = [f"$.{key}: required top-level field was deleted" for key in VISUAL_KEYS if key not in value]
    if "scene" in value and not isinstance(value["scene"], str):
        errors.append("$.scene: must remain a string")
    errors += [f"$.{key}: must remain an array" for key in VISUAL_KEYS[1:]
               if key in value and not isinstance(value[key], list)]
    for field, required_keys in VISUAL_ITEM_REQUIRED_KEYS.items():
        items = value.get(field)
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"$.{field}[{index}]: must remain an object")
                continue
            missing = [key for key in required_keys if key not in item]
            if missing:
                errors.append(f"$.{field}[{index}]: retained item is missing required fields {missing}; "
                              "delete the whole unsupported item instead")
    for field in ("scene_changes", "uncertain_observations"):
        items = value.get(field)
        if isinstance(items, list):
            errors += [f"$.{field}[{index}]: must remain a string" for index, item in enumerate(items)
                       if not isinstance(item, str)]
    return errors


def validate_visual_edit(original: Any, edited: Any) -> None:
    errors = validate_visual_shape(edited) + deletion_only_errors(original, edited)
    if errors:
        raise DeletionOnlyViolation("\n".join(errors))


def load_and_validate_visual_edit(original: dict[str, Any], edited_path: Path) -> tuple[dict[str, Any], dict]:
    edited = json.loads(edited_path.read_text(encoding="utf-8"))
    validate_visual_edit(original, edited)
    return edited, {"status": "accepted", "policy": DELETION_POLICY, "edited_path": str(edited_path),
                    "original": original, "edited": edited}


def extract_json_text(text: str) -> str:
    """First complete top-level JSON object in a reply (brace matching that respects strings and escapes)."""
    trimmed = text.strip()
    start = trimmed.find("{")
    if start < 0:
        raise ValueError("verifier response contains no JSON object")
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(trimmed)):
        character = trimmed[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                json_text = trimmed[start:index + 1]
                if not isinstance(json.loads(json_text), dict):
                    raise ValueError("verifier response is not a JSON object")
                return json_text
    raise ValueError("verifier response contains an incomplete JSON object")


def build_verify_prompt(request: dict[str, Any], candidate_text: str, prior_error: str | None = None) -> str:
    retry = (f"\nThe previous output failed the deterministic deletion-only validator:\n{prior_error}\n"
             "Correct only that violation. Preserve every retained number exactly, including decimal notation.\n"
             if prior_error else "")
    return (f"{request['editor_system_prompt']}\n\n"
            "The attached images are chronological, row-major contact sheets sampled at 3 fps from exactly\n"
            f"{float(request['start_s']):.2f}-{float(request['end_s']):.2f} seconds of the source video. They are\n"
            "visual-only evidence. Do not make or verify any audio claim.\n\n"
            f"Case ID: {request['case_id']}\nVideo UID: {request['video_uid']}\n\n"
            "Candidate JSON follows. Copy every retained value exactly, including numeric spelling such as 1.0.\n"
            f"{candidate_text}\n{retry}")


def load_editor_request(path: Path, expected_prompt: str) -> dict[str, Any]:
    """Read one editor request and check it is complete, visual-only and uses the released editor prompt."""
    request = json.loads(path.read_text(encoding="utf-8"))
    for key in ("case_id", "video_uid", "video", "candidate_path", "edited_output_path", "editor_system_prompt"):
        if not isinstance(request.get(key), str) or not request[key].strip():
            raise ValueError(f"{path}: {key} must be a non-empty string")
    for key in ("start_s", "end_s"):
        if not isinstance(request.get(key), (int, float)) or not math.isfinite(float(request[key])):
            raise ValueError(f"{path}: {key} must be a finite number")
    if float(request["end_s"]) <= float(request["start_s"]):
        raise ValueError(f"{path}: empty video interval")
    if request.get("audio_is_forbidden") is not True:
        raise ValueError(f"{path}: audio_is_forbidden must be true")
    if request["editor_system_prompt"].strip() != expected_prompt.strip():
        raise ValueError(f"{path}: embedded editor prompt differs from the verification prompt")
    if not Path(request["video"]).exists() or not Path(request["candidate_path"]).exists():
        raise ValueError(f"{path}: video or candidate path does not exist")
    return request


def contact_sheets(request: dict[str, Any], work_dir: Path) -> list[Path]:
    """Three 5x2 contact sheets sampled at 3 fps from exactly the chunk interval (visual-only evidence)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    start, end = float(request["start_s"]), float(request["end_s"])
    proc = subprocess.run([S.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
                           "-t", str(end - start), "-i", request["video"],
                           "-vf", "fps=3,scale=512:-2:flags=lanczos,tile=5x2:padding=4:margin=4",
                           "-frames:v", "3", "-start_number", "0", "-q:v", "2", str(work_dir / "visual_%02d.jpg")],
                          capture_output=True, text=True, timeout=300)
    images = sorted(path for path in work_dir.glob("visual_*.jpg")
                    if re.fullmatch(r"visual_\d+\.jpg", path.name) and path.stat().st_size > 0)
    if proc.returncode != 0 or not images:
        raise RuntimeError(f"visual evidence extraction failed with exit {proc.returncode}")
    return images


def edit_case(client: Any, request_path: Path, expected_prompt: str, p: dict[str, Any], work_root: Path,
              overwrite: bool) -> str:
    """Deletion-only edit of one chunk candidate; accepted only when the validator passes. Returns the status."""
    request = load_editor_request(request_path, expected_prompt)
    case_dir = request_path.parent
    edited_path, validation_path = Path(request["edited_output_path"]), case_dir / "validation.json"
    if not overwrite and edited_path.exists() and validation_path.exists():
        return "skipped"
    candidate_text = Path(request["candidate_path"]).read_text(encoding="utf-8").strip()
    candidate = json.loads(candidate_text)
    work_dir = work_root / _safe(f"{request['video_uid']}:{request['case_id']}")
    images = contact_sheets(request, work_dir)
    image_parts = [_image_part(path) for path in images]
    prior_error: str | None = None
    for attempt in range(int(p["verify_retries"]) + 1):
        prompt = build_verify_prompt(request, candidate_text, prior_error)
        try:
            reply = client.chat([{"role": "user", "content": [{"type": "text", "text": prompt}, *image_parts]}])
        except Exception as exc:  # noqa: BLE001 - transport failure counts as a failed attempt
            prior_error = f"verifier call failed: {type(exc).__name__}"
            continue
        (work_dir / f"verifier.attempt_{attempt}.txt").write_text(reply or "", encoding="utf-8")
        try:
            edited_text = extract_json_text(reply or "")
            edited = json.loads(edited_text)
            validate_visual_edit(candidate, edited)
        except (ValueError, json.JSONDecodeError) as exc:
            prior_error = f"{type(exc).__name__}: {exc}"
            continue
        tmp = edited_path.with_name(f".{edited_path.name}.{os.getpid()}.tmp")
        tmp.write_text(edited_text + "\n", encoding="utf-8")
        os.replace(tmp, edited_path)
        S.write_json(validation_path, {"status": "accepted", "policy": DELETION_POLICY,
                                       "edited_path": str(edited_path), "original": candidate, "edited": edited})
        S.write_json(case_dir / "edit_audit.json", {
            "status": "edited", "verifier": getattr(client, "model", ""), "attempt": attempt,
            "request_path": str(request_path), "candidate_sha256": _sha256(candidate_text),
            "prompt_sha256": _sha256(prompt),
            "evidence_sha256": [{"path": str(path), "sha256": _sha256(path.read_bytes())} for path in images]})
        if not p["keep_verify_evidence"]:
            shutil.rmtree(work_dir, ignore_errors=True)
        return "completed"
    raise RuntimeError(prior_error or "deletion-only edit failed without an error message")


def finalize_window(window_dir: Path) -> dict[str, Any]:
    """Re-validate every edited chunk of a unit and write verified.json / status.json + the unit summary."""
    case_dirs = sorted(path.parent for path in (window_dir / "cases").glob("*/candidate.json"))
    if not case_dirs:
        raise FileNotFoundError(f"no candidate cases under {window_dir / 'cases'}")
    results = []
    for case_dir in case_dirs:
        candidate = json.loads((case_dir / "candidate.json").read_text(encoding="utf-8"))
        edited, validation = load_and_validate_visual_edit(candidate, case_dir / "edited.json")
        S.write_json(case_dir / "verified.json", edited)
        S.write_json(case_dir / "validation.json", validation)
        result = {"case_id": case_dir.name, "status": "accepted", "changed": candidate != edited,
                  "changed_fields": [key for key in candidate if candidate.get(key) != edited.get(key)],
                  "candidate_path": str(case_dir / "candidate.json"), "edited_path": str(case_dir / "edited.json"),
                  "verified_path": str(case_dir / "verified.json")}
        results.append(result)
        S.write_json(case_dir / "status.json", result)
    summary = {"status": "complete", "case_count": len(results), "accepted_count": len(results),
               "changed_count": sum(r["changed"] for r in results), "results": results}
    S.write_json(window_dir / "deletion_edit_summary.json", summary)
    return summary


def stage_verify(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    root = _out("captions", "windows")
    windows = sorted(d for d in root.glob("*") if (d / "qwen_complete.json").is_file()) if root.is_dir() else []
    windows = _select(windows, args)
    todo = [d for d in windows if args.overwrite or not (d / "deletion_edit_summary.json").is_file()]
    print(f"[verify] {len(windows)} captioned units in this shard, {len(todo)} to verify", flush=True)
    if args.dry_run or not todo:
        return
    client = _client(cfg, "caption_verifier")
    expected_prompt = S.load_prompt(PROMPT_FILES["visual_delete_verify"])
    work_root = _out("captions", "verify_work")
    stats = Counter()
    for window_dir in todo:
        try:
            for request_path in sorted((window_dir / "cases").glob("*/editor_request.json")):
                stats[edit_case(client, request_path, expected_prompt, p, work_root, args.overwrite)] += 1
            finalize_window(window_dir)
            stats["windows_completed"] += 1
            (_out("captions", "verify_failures", f"{window_dir.name}.json")).unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - the unit is retried on the next run
            stats["windows_failed"] += 1
            S.write_json(_out("captions", "verify_failures", f"{window_dir.name}.json"),
                         {"error_type": type(exc).__name__, "error": str(exc)[:3000]})
        print(f"[verify] {window_dir.name} {dict(stats)}", flush=True)
    S.write_json(_part(_out("captions", "status", "verify.json"), args.shard, args.num_shards),
                 {"selected": len(windows), **stats, "verifier": getattr(client, "model", ""),
                  "prompt_sha256": _sha256(expected_prompt)})


# ======================================================================================================
# Stage 6: verified timelines
# ======================================================================================================

def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def parent_time(chunk: dict[str, Any], item: dict[str, Any], field: str) -> float:
    """Absolute time of a normalized item (unit-local seconds), falling back to chunk-local offsets."""
    if field in item:
        return round(float(chunk["unit_start_s"]) + float(item[field]), 3)
    offset_field = "start_offset_s" if field == "start_s" else "end_offset_s"
    return round(float(chunk["parent_start_s"]) + float(item.get(offset_field) or 0.0), 3)


def events_for_chunk(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Scene / action / objects (visual) and speech / sound / ambient (audio) events of one verified chunk."""
    events: list[dict[str, Any]] = []
    visual, audio = chunk.get("visual") or {}, chunk.get("audio") or {}
    provenance = {"caption_unit_uid": chunk["caption_unit_uid"], "chunk_id": chunk["chunk_id"],
                  "verification_task_id": chunk["task_id"]}
    span = {"t": float(chunk["parent_start_s"]), "end_t": float(chunk["parent_end_s"])}
    scene = _text(visual.get("scene"))
    if scene:
        events.append({**span, "channel": "visual", "text": f"Scene: {scene}", "kind": "scene", **provenance})
    for item in visual.get("actions") or []:
        if not isinstance(item, dict) or not _text(item.get("description")):
            continue
        actor, description = _text(item.get("actor")), _text(item.get("description"))
        events.append({"t": parent_time(chunk, item, "start_s"), "end_t": parent_time(chunk, item, "end_s"),
                       "channel": "visual", "text": f"{actor}: {description}" if actor else description,
                       "kind": "action", **provenance})
    objects = [f"{_text(item.get('name'))}: {_text(item.get('state_or_location'))}".rstrip(": ")
               for item in visual.get("objects") or [] if isinstance(item, dict) and _text(item.get("name"))]
    if objects:
        events.append({**span, "channel": "visual", "text": "Objects: " + "; ".join(objects), "kind": "objects",
                       **provenance})
    for item in audio.get("speech") or []:
        if not isinstance(item, dict):
            continue
        transcript = _text(item.get("transcript") or item.get("text"))
        if transcript:
            speaker = _text(item.get("speaker"))
            events.append({"t": parent_time(chunk, item, "start_s"), "end_t": parent_time(chunk, item, "end_s"),
                           "channel": "audio",
                           "text": f"Speech ({speaker}): {transcript}" if speaker else f"Speech: {transcript}",
                           "kind": "speech", **provenance})
    for item in audio.get("sounds") or []:
        if isinstance(item, dict) and _text(item.get("description")):
            events.append({"t": parent_time(chunk, item, "start_s"), "end_t": parent_time(chunk, item, "end_s"),
                           "channel": "audio", "text": _text(item.get("description")), "kind": "sound",
                           **provenance})
    ambient = [_text(item) for item in audio.get("ambient") or [] if _text(item)]
    if ambient:
        events.append({**span, "channel": "audio", "text": "Ambient: " + "; ".join(ambient), "kind": "ambient",
                       **provenance})
    return events


def caption_event(ev: dict[str, Any]) -> dict[str, Any]:
    """Chunk event -> timeline Event (t0/t1/modality are the generator's t/end_t/channel)."""
    extra = {k: ev[k] for k in ("kind", "caption_unit_uid", "chunk_id", "verification_task_id")}
    return S.make_event(ev["t"], ev["end_t"], ev["channel"], ev["text"], "caption", **extra)


def deduplicate(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort by (time, modality, text) and keep the first of equal (modality, text, time rounded to 0.1 s)."""
    output, seen = [], set()
    for event in sorted(events, key=lambda row: (float(row["t0"]), str(row.get("modality") or ""),
                                                 str(row.get("text") or ""))):
        key = (str(event.get("modality") or ""), str(event.get("text") or "").casefold(),
               round(float(event["t0"]), 1))
        if key not in seen:
            output.append(event)
            seen.add(key)
    return output


MALE = re.compile(r"\b(man|male|boy|guy|gentleman|he|his|him)\b", re.I)
FEMALE = re.compile(r"\b(woman|female|girl|lady|she|her|hers)\b", re.I)


def wearer_gender(chunks: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
    """Apparent gender of the visible wearer from verified `people` descriptions (used to pick TTS voices)."""
    m = f = 0
    for chunk in chunks:
        for person in chunk["visual"].get("people") or []:
            if isinstance(person, dict) and person.get("person") == "wearer":
                description = str(person.get("description") or "")
                m += bool(MALE.search(description))
                f += bool(FEMALE.search(description))
    gender = "male" if m >= 2 and m >= 3 * f else "female" if f >= 2 and f >= 3 * m else "unknown"
    return gender, {"male_mentions": m, "female_mentions": f}


def _verified_chunks(unit: dict[str, Any], stats: Counter) -> list[dict[str, Any]]:
    """Chunks of one captioned unit; visual claims survive only with an accepted deletion-only edit."""
    window_dir = _out("captions", "windows", unit["unit_uid"])
    obs = json.loads((window_dir / "qwen_observations.json").read_text(encoding="utf-8"))
    out = []
    for ch in obs["chunks"]:
        cid, s, e = int(ch["chunk_id"]), float(ch["start_s"]), float(ch["end_s"])
        case = window_dir / "cases" / f"chunk_{cid:02d}"
        candidate = json.loads((case / "candidate.json").read_text(encoding="utf-8"))
        edited, why = None, "no_edit"
        if (case / "edited.json").exists():
            try:
                edited, _ = load_and_validate_visual_edit(candidate, case / "edited.json")
                why = "accepted"
            except Exception as exc:  # noqa: BLE001 - deletion-only contract violated
                why = f"invalid:{type(exc).__name__}"
        stats[why.split(":")[0]] += 1
        out.append({"task_id": f"{unit['unit_uid']}:{cid:03d}", "caption_unit_uid": unit["unit_uid"],
                    "chunk_id": cid, "parent_start_s": round(float(unit["start_s"]) + s, 3),
                    "parent_end_s": round(float(unit["start_s"]) + e, 3), "unit_start_s": float(unit["start_s"]),
                    "visual": normalize_visual(edited if edited is not None else {}, cid, s, e),
                    "audio": ch.get("audio") or {}, "verification": why, "audio_route": obs.get("audio_route")})
    return out


def stage_tracks(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    """Assemble verified chunks + in-track native events into one absolute-time timeline per source."""
    sources = {s["source_id"]: s for s in _load_sources()}
    native = _load_native()
    units_path = _out("captions", "units.jsonl")
    units = list(io.read_jsonl(units_path)) if units_path.is_file() else []
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        by_source[unit["source_id"]].append(unit)
    captioned = sorted(by_source)
    if args.limit:
        captioned = captioned[: args.limit]
    print(f"[tracks] {len(captioned)} captioned sources, {len(native)} sources with native events", flush=True)
    if args.dry_run:
        return
    windows = _out("captions", "windows")
    chunks_of: dict[str, list[dict[str, Any]]] = {}
    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"sessions": 0, "missing": 0, "stats": Counter()})
    for sid in captioned:
        src = sources[sid]
        group = groups[(src["dataset"], src.get("view") or "")]
        group["sessions"] += 1
        if any(not (windows / u["unit_uid"] / "qwen_complete.json").is_file() for u in by_source[sid]):
            group["missing"] += 1  # an uncaptioned unit drops the whole timeline
            continue
        chunks_of[sid] = [c for u in sorted(by_source[sid], key=lambda u: u["start_s"])
                          for c in _verified_chunks(u, group["stats"])]
    # One microphone per take: audio events of units that carry audio, shared by every view of the take.
    def key_of(sid: str) -> str:
        return str((sources[sid].get("meta") or {}).get("take_uid") or sid)

    take_audio: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sid, chunks in chunks_of.items():
        for c in chunks:
            if c["audio_route"] == "unit_audio":
                take_audio[key_of(sid)] += [ev for ev in events_for_chunk({**c, "visual": {}})
                                            if ev["channel"] == "audio"]
    gender: dict[str, tuple[str, dict[str, Any]]] = {}
    for view_pass in ("exo", None):  # exo cameras show the wearer; other views are the fallback
        for sid, chunks in chunks_of.items():
            if (view_pass == "exo") != (sources[sid].get("view") == "exo"):
                continue
            if gender.get(key_of(sid), ("unknown",))[0] == "unknown":
                g = wearer_gender(chunks)
                if g[0] != "unknown" or key_of(sid) not in gender:
                    gender[key_of(sid)] = g
    rows, kinds = [], Counter()
    for sid, chunks in sorted(chunks_of.items()):
        src, meta = sources[sid], sources[sid].get("meta") or {}
        duration = float(src.get("duration_s") or 0.0)
        events = [caption_event(ev) for c in chunks for ev in events_for_chunk({**c, "audio": {}})]
        events += [caption_event(ev) for ev in take_audio.get(key_of(sid), []) if float(ev["t"]) <= duration + 0.1]
        events += [ev for ev in native.get(sid, []) if ev.get("in_track") and 0 <= float(ev["t0"]) <= duration]
        events = deduplicate(events)
        if not events:
            continue
        kinds.update(f"{ev['modality']}:{ev.get('kind')}" for ev in events)
        g = gender.get(key_of(sid), ("unknown", {}))
        rows.append({"source_id": sid, "dataset": src["dataset"], "view": src.get("view"), "duration_s": duration,
                     "video_path": src.get("video_path"), "audio_path": src.get("audio_path"), "events": events,
                     "meta": {**{k: meta[k] for k in ("take_uid", "capture_uid", "cam", "scenario", "task")
                                 if k in meta},
                              "verified_chunks": sum(c["verification"] == "accepted" for c in chunks),
                              "chunks": len(chunks), "wearer_gender": g[0], "wearer_gender_evidence": g[1],
                              "audio_route": chunks[0]["audio_route"] if chunks else None,
                              "timeline": "verified_captions"}})
    for sid, events in sorted(native.items()):  # sources with native annotations only
        if sid in by_source or sid not in sources or not events:
            continue
        src = sources[sid]
        rows.append({"source_id": sid, "dataset": src["dataset"], "view": src.get("view"),
                     "duration_s": src.get("duration_s"), "video_path": src.get("video_path"),
                     "audio_path": src.get("audio_path"), "events": deduplicate(events),
                     "meta": {"timeline": "native"}})
    report: dict[str, Any] = {"groups": {}, "event_kinds": dict(kinds), "timelines": len(rows), "refused": []}
    for (dataset, view), g in sorted(groups.items()):
        total = sum(g["stats"].values())
        coverage = g["stats"]["accepted"] / max(1, total)
        report["groups"][f"{dataset}/{view}"] = {"sessions": g["sessions"], "sessions_with_missing_unit": g["missing"],
                                                "chunks": total, "verification": dict(g["stats"]),
                                                "verification_coverage": round(coverage, 4)}
        if coverage < float(p["min_verified_coverage"]):
            report["refused"].append(f"{dataset}/{view}: verified coverage {coverage:.3f} "
                                     f"< {p['min_verified_coverage']}")
        if g["missing"] > float(p["max_missing_unit_share"]) * g["sessions"]:
            report["refused"].append(f"{dataset}/{view}: {g['missing']} sources with a missing caption unit")
    io.write_jsonl(_out("timelines.jsonl"), sorted(rows, key=lambda r: r["source_id"]))
    S.write_json(_out("tracks_report.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "event_kinds"}, indent=1), flush=True)
    done = _out("timelines.done")
    if report["refused"]:
        done.unlink(missing_ok=True)
        raise SystemExit("tracks refused: " + "; ".join(report["refused"]))
    done.write_text("ok\n", encoding="utf-8")


# ======================================================================================================
# Stage 7: speech timelines (who speaks when) from Ego4D audio-visual diarization
# ======================================================================================================

def utterances(clip: dict[str, Any], merge_gap_s: float = 1.0) -> list[dict[str, Any]]:
    """Merge consecutive same-speaker transcription chunks into utterances (sorted by time)."""
    trs = sorted([t for t in clip.get("transcriptions", []) if (t.get("transcription") or "").strip()],
                 key=lambda t: t.get("start_time_sec", 0.0))
    out: list[dict[str, Any]] = []
    for t in trs:
        txt, pid = t["transcription"].strip(), str(t.get("person_id"))
        s, e = t.get("start_time_sec", 0.0), t.get("end_time_sec", 0.0)
        if out and out[-1]["person_id"] == pid and s - out[-1]["end"] <= merge_gap_s:
            out[-1]["text"] = (out[-1]["text"] + " " + txt).strip()
            out[-1]["end"] = e
        else:
            out.append({"person_id": pid, "text": txt, "start": s, "end": e,
                        "video_start_time": t.get("video_start_time")})
    return out


def speech_timelines(avd_dir: Path, merge_gap_s: float = 1.0) -> list[dict[str, Any]]:
    """Per video: real speaker turns in absolute source-video seconds, flagged when the camera wearer speaks."""
    per_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    wearer_of: dict[str, str] = {}
    for split in ("av_train.json", "av_val.json"):
        path = avd_dir / split
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for video in data.get("videos", []):
            vu = video["video_uid"]
            for clip in video.get("clips", []):
                cw = clip.get("camera_wearer") or {}
                wearer = str(cw.get("person_id")) if isinstance(cw, dict) else None
                if wearer is not None:
                    wearer_of[vu] = wearer
                for u in utterances(clip, merge_gap_s):
                    vst = u.get("video_start_time")
                    if vst is None:
                        continue
                    dur = max(0.0, u["end"] - u["start"])  # clip-relative duration
                    per_video[vu].append({"start": round(float(vst), 2), "end": round(float(vst) + dur, 2),
                                          "pid": u["person_id"], "is_wearer": u["person_id"] == wearer})
    rows = []
    for vu, segs in per_video.items():
        segs.sort(key=lambda seg: seg["start"])
        rows.append({"source_id": S.source_id("ego4d", vu), "video_uid": vu, "wearer_pid": wearer_of.get(vu),
                     "segments": segs})
    return rows


def _ego4d_paths(cfg: dict[str, Any]) -> dict[str, Any]:
    section = (cfg.get("sources") or {}).get("ego4d") or {}
    if not section.get("avd_dir"):
        raise KeyError("set sources.ego4d.avd_dir (Ego4D audio-visual diarization annotations)")
    return section


def wearer_voice_intervals(avd_dir: Path) -> dict[str, tuple[float, float]]:
    """Per Ego4D video: the camera wearer's longest clean voice interval over all its AVD clips.

    Same rule as the same-speaker reference of the AVD questions (`choose_reference_interval`): wearer speech that
    overlaps nobody else, at least 1.5 s, cut to at most 10 s; ties go to the earliest interval.
    """
    best: dict[str, tuple[float, float]] = {}
    for split in ("av_train.json", "av_val.json"):
        path = avd_dir / split
        if not path.exists():
            continue
        for video in json.loads(path.read_text(encoding="utf-8")).get("videos", []):
            vu = video["video_uid"]
            for clip in video.get("clips", []):
                cw = clip.get("camera_wearer") or {}
                if not isinstance(cw, dict) or cw.get("person_id") is None:
                    continue
                ref = choose_reference_interval(clip, str(cw["person_id"]), -1e9, -1e9)  # no question to avoid
                if ref and (vu not in best or (ref[1] - ref[0], -ref[0]) > (best[vu][1] - best[vu][0], -best[vu][0])):
                    best[vu] = ref
    return best


def stage_speech(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    out = _out("speech_timeline.jsonl")
    if out.is_file() and not args.overwrite:
        print("[speech] exists, skipped", flush=True)
    else:
        rows = speech_timelines(Path(_ego4d_paths(cfg)["avd_dir"]), float(p["speech_merge_gap_s"]))
        other = sum(1 for r in rows for seg in r["segments"] if not seg["is_wearer"])
        print(f"[speech] {len(rows)} videos, {sum(len(r['segments']) for r in rows)} segments ({other} by other "
              "people)", flush=True)
        if not args.dry_run:
            io.write_jsonl(out, rows)
    if p["wearer_voice_refs"]:
        stage_wearer_voices(cfg, args)


def stage_wearer_voices(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Cut every Ego4D video's camera-wearer voice to `wearer_refs/<uid8>.wav` (16 kHz) + `wearer_refs.jsonl`.

    Speech synthesis (step 5) voices a video's questions with this recording, and the paralinguistic items clone it.
    """
    index = _out("wearer_refs.jsonl")
    if index.is_file() and not args.overwrite:
        print("[speech] wearer voices exist, skipped", flush=True)
        return
    section = _ego4d_paths(cfg)
    intervals = wearer_voice_intervals(Path(section["avd_dir"]))
    video_dir = Path(section.get("video_dir") or "")
    todo = [(vu, iv) for vu, iv in sorted(intervals.items()) if (video_dir / f"{vu}.mp4").is_file()]
    print(f"[speech] wearer voices: {len(intervals)} videos with clean wearer speech, {len(todo)} with a local video",
          flush=True)
    if args.dry_run:
        return
    rows = []
    for vu, (start_s, end_s) in todo:
        wav = _out("wearer_refs", f"{vu[:8]}.wav")
        if not wav.is_file():
            samples = media.extract_audio(str(video_dir / f"{vu}.mp4"), start_s, end_s - start_s, 16000, accurate=True)
            if not samples:
                continue
            media.write_wav(str(wav), samples, 16000)
        rows.append({"video_uid": vu, "start_s": round(start_s, 3), "end_s": round(end_s, 3), "wav": str(wav)})
    io.write_jsonl(index, rows)


# ======================================================================================================
# Stage 8: Ego4D AVD camera-wearer questions (diarization-constrained ASR + causal assistant-directed QA)
# ======================================================================================================
# The raw AVD transcript only proposes question intervals. The transcriber hears an isolated camera-wearer
# interval (cut before the first other-speaker onset) and a clean reference of the same voice and returns the
# verbatim question; a second call sees the causal video (ending before the question) plus the question audio and
# turns human-to-human deixis into an assistant-directed question with a grounded answer, or drops it.
# The released data used Gemini 3.1 Pro for both calls.

OBSERVER_PERSPECTIVE_VIOLATION = re.compile(
    r"\b(?:did\s+you\s+say|what\s+(?:did\s+)?you\s+(?:say|said)|were\s+you\s+saying)\b", re.IGNORECASE)
QUESTION_OPENERS = re.compile(
    r"^(what|where|when|who|why|how|which|whose|can|could|do|did|does|is|are|am|"
    r"will|would|should|shall|may|have|has|was|were)\b", re.IGNORECASE)
VALID_NEED_TYPES = {"identify", "fact", "howto", "verify", "spatial", "sound", "recall", "object"}
VALID_MODALITIES = {"audio", "vision"}


def is_question_seed(text: str) -> bool:
    """Whether a noisy source transcript should propose a review interval."""
    normalized = " ".join(text.strip().split())
    return bool(normalized) and (normalized.endswith("?") or QUESTION_OPENERS.match(normalized) is not None)


def _absolute_time(clip: dict[str, Any], segment: dict[str, Any], field: str) -> float:
    """Full-video timestamp of a clip-relative segment field."""
    video_field = "video_start_time" if field in {"start_time_sec", "start_time"} else "video_end_time"
    value = segment.get(video_field)
    if value is not None:
        return float(value)
    clip_start = clip.get("video_start_sec")
    if clip_start is None:
        raise ValueError(f"clip {clip.get('clip_uid')} has no full-video time base")
    return float(clip_start) + float(segment.get(field) or 0.0)


def _voice_segments(clip: dict[str, Any]) -> Iterable[tuple[str, float, float]]:
    for person in clip.get("persons") or []:
        person_id = str(person.get("person_id"))
        for segment in person.get("voice_segments") or []:
            yield person_id, _absolute_time(clip, segment, "start_time"), _absolute_time(clip, segment, "end_time")


def _speaker_schedule(clip: dict[str, Any], window_start_s: float, window_end_s: float) -> list[dict[str, Any]]:
    """Speaker intervals overlapping the causal window, without any transcript text."""
    schedule = []
    for person_id, start_s, end_s in _voice_segments(clip):
        if not person_id or person_id.startswith("-") or end_s < window_start_s or start_s > window_end_s:
            continue
        schedule.append({"speaker": f"P{person_id}", "start_s": round(max(0.0, start_s - window_start_s), 3),
                         "end_s": round(max(0.0, end_s - window_start_s), 3)})
    return sorted(schedule, key=lambda item: (item["start_s"], item["end_s"]))


def isolate_query_interval(clip: dict[str, Any], wearer_id: str, target_start_s: float, target_end_s: float,
                           min_duration_s: float) -> tuple[float, float, str, str] | None:
    """Camera-wearer-only query interval ending before the first other speaker (None when unusable)."""
    boundaries = []
    for person_id, start_s, end_s in _voice_segments(clip):
        if not person_id or person_id == wearer_id or person_id.startswith("-"):
            continue
        if start_s <= target_start_s < end_s:
            return None
        if target_start_s < start_s < target_end_s:
            boundaries.append((start_s, person_id))
    if boundaries:
        query_end_s, boundary_person_id = min(boundaries)
        policy, boundary_speaker = "cut_at_first_non_p0_speech", f"P{boundary_person_id}"
    else:
        query_end_s, policy, boundary_speaker = target_end_s, "full_p0_diarization_interval", ""
    if query_end_s - target_start_s < min_duration_s:
        return None
    return target_start_s, query_end_s, policy, boundary_speaker


def candidate_from_segment(*, clip: dict[str, Any], segment: dict[str, Any], split: str, video_uid: str,
                           clip_uid: str, video_path: Path, wearer_id: str, pre_s: float,
                           min_query_s: float) -> dict[str, Any] | None:
    """One camera-wearer transcription seed -> a causal question candidate."""
    if str(segment.get("person_id")) != wearer_id:
        return None
    noisy_asr = " ".join(str(segment.get("transcription") or "").split())
    if not is_question_seed(noisy_asr):
        return None
    source_start_s = _absolute_time(clip, segment, "start_time_sec")
    source_end_s = _absolute_time(clip, segment, "end_time_sec")
    isolated = isolate_query_interval(clip, wearer_id, source_start_s, source_end_s, min_query_s)
    if isolated is None:
        return None
    absolute_start_s, absolute_end_s, boundary_policy, boundary_speaker = isolated
    window_start_s = max(0.0, absolute_start_s - pre_s)
    relative_start_s = float(segment.get("start_time_sec") or 0.0)
    suffix = f"{int(round(relative_start_s * 100)):07d}"
    return {
        "id": f"avd_asr_{video_uid[:8]}_{clip_uid[:8]}_{suffix}", "source_anchor_id": f"avd_{video_uid[:8]}_{suffix}",
        "split": split.removeprefix("av_"), "video_uid": video_uid, "clip_uid": clip_uid,
        "video_path": str(video_path), "speaker_id": wearer_id, "speaker_label": "P0",
        "speaker_role": "camera_wearer", "is_wearer": True, "raw_asr_seed_for_recall_only": noisy_asr,
        "clip_relative_start_s": round(relative_start_s, 6),
        "clip_relative_end_s": round(float(segment.get("end_time_sec") or 0.0), 6),
        "source_absolute_start_s": round(source_start_s, 6), "source_absolute_end_s": round(source_end_s, 6),
        "absolute_start_s": round(absolute_start_s, 6), "absolute_end_s": round(absolute_end_s, 6),
        "window_start_s": round(window_start_s, 6), "window_end_s": round(absolute_start_s, 6),
        "query_boundary_policy": boundary_policy, "query_boundary_speaker": boundary_speaker,
        "speaker_schedule": _speaker_schedule(clip, window_start_s, absolute_start_s), "_clip": clip,
    }


def build_source_candidates(avd_dir: Path, video_dir: Path, *, pre_s: float, min_query_s: float,
                            limit: int = 0) -> list[dict[str, Any]]:
    """Camera-wearer question proposals straight from the raw AVD split files."""
    candidates = []
    for split in ("av_train", "av_val"):
        path = avd_dir / f"{split}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for video in payload.get("videos") or []:
            video_uid = str(video.get("video_uid") or "")
            for clip in video.get("clips") or []:
                wearer_id = str((clip.get("camera_wearer") or {}).get("person_id"))
                if not wearer_id or wearer_id == "None":
                    continue
                for segment in clip.get("transcriptions") or []:
                    candidate = candidate_from_segment(
                        clip=clip, segment=segment, split=split, video_uid=video_uid,
                        clip_uid=str(clip.get("clip_uid") or ""), video_path=video_dir / f"{video_uid}.mp4",
                        wearer_id=wearer_id, pre_s=pre_s, min_query_s=min_query_s)
                    if candidate is not None:
                        candidates.append(candidate)
                        if limit and len(candidates) >= limit:
                            return candidates
    return candidates


def _overlaps(start_s: float, end_s: float, other_start_s: float, other_end_s: float, margin_s: float) -> bool:
    return start_s < other_end_s + margin_s and other_start_s < end_s + margin_s


def choose_reference_interval(clip: dict[str, Any], wearer_id: str, target_start_s: float,
                              target_end_s: float) -> tuple[float, float] | None:
    """Longest clean (non-overlapping, >= 1.5 s, capped at 10 s) wearer interval for same-voice conditioning."""
    others, wearer_segments = [], []
    for person_id, start_s, end_s in _voice_segments(clip):
        (wearer_segments if person_id == wearer_id else others).append((start_s, end_s))
    clean = []
    for start_s, end_s in wearer_segments:
        duration_s = end_s - start_s
        if duration_s < 1.5 or _overlaps(start_s, end_s, target_start_s, target_end_s, 0.25):
            continue
        if any(_overlaps(start_s, end_s, other_start, other_end, 0.2) for other_start, other_end in others):
            continue
        clean.append((min(duration_s, 10.0), start_s, min(end_s, start_s + 10.0)))
    if not clean:
        return None
    _duration_s, start_s, end_s = max(clean, key=lambda value: (value[0], -value[1]))
    return start_s, end_s


def _ffmpeg_or_raise(args: list[str], out: Path) -> None:
    if not S.run_ffmpeg(args, out):
        raise RuntimeError(f"ffmpeg failed for {out}")


def materialize_request(candidate: dict[str, Any], work_dir: Path, fps: int, width: int) -> dict[str, Any]:
    """Cut the causal video, the isolated question audio and the same-speaker reference audio."""
    row = dict(candidate)
    clip = row.pop("_clip")
    video_window = work_dir / "media" / f"{row['id']}.mp4"
    query_audio = work_dir / "query_audio" / f"{row['id']}.wav"
    query_start_s = float(row["absolute_start_s"])
    _ffmpeg_or_raise(["-ss", f"{float(row['window_start_s']):.6f}", "-i", row["video_path"],
                      "-t", f"{float(row['window_end_s']) - float(row['window_start_s']):.6f}",
                      "-vf", f"fps={fps},scale={width}:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
                      "-c:a", "aac", "-b:a", "96k"], video_window)
    _ffmpeg_or_raise(["-ss", f"{query_start_s:.6f}", "-i", row["video_path"],
                      "-t", f"{float(row['absolute_end_s']) - query_start_s:.6f}", "-vn", "-ac", "1", "-ar", "16000"],
                     query_audio)
    reference = choose_reference_interval(clip, str(row["speaker_id"]), query_start_s, float(row["absolute_end_s"]))
    if reference is None:
        reference_audio, reference_policy = query_audio, "target_p0_audio_fallback"
        reference_interval = [query_start_s, float(row["absolute_end_s"])]
    else:
        ref_start, ref_end = reference
        reference_audio = work_dir / "speaker_references" / (
            f"{row['video_uid'][:8]}_{row['clip_uid'][:8]}_p{row['speaker_id']}_"
            f"{int(round(ref_start * 1000)):010d}_{int(round(ref_end * 1000)):010d}.wav")
        _ffmpeg_or_raise(["-ss", f"{ref_start:.6f}", "-i", row["video_path"], "-t", f"{ref_end - ref_start:.6f}",
                          "-vn", "-ac", "1", "-ar", "16000"], reference_audio)
        reference_policy, reference_interval = "non_overlapping_p0_voice_segment", [ref_start, ref_end]
    row.update({"causal_video_path": str(video_window.resolve()), "query_audio_path": str(query_audio.resolve()),
                "speaker_reference_audio_path": str(Path(reference_audio).resolve()),
                "speaker_reference_policy": reference_policy,
                "speaker_reference_interval_s": [round(value, 6) for value in reference_interval],
                "video_attachment_fps": fps})
    return row


def asr_prompt(request: dict[str, Any]) -> str:
    """Diarization-constrained transcription request (no transcript, no video)."""
    payload = {
        "video_uid": request["video_uid"], "clip_uid": request["clip_uid"],
        "camera_wearer": {"speaker": "P0", "person_id": request["speaker_id"]},
        "isolated_query": {"full_video_start_s": request["absolute_start_s"],
                           "full_video_end_s": request["absolute_end_s"],
                           "boundary_policy": request["query_boundary_policy"],
                           "boundary_speaker": request["query_boundary_speaker"]},
        "important": "No source transcript or causal video is included. Transcribe only the attached WAV.",
    }
    return S.load_prompt("step1_avd_asr") + "\nINPUT:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def qa_prompt(request: dict[str, Any], transcript: str) -> str:
    """Causal QA request with the fixed camera-wearer transcript."""
    payload = {
        "video_uid": request["video_uid"], "clip_uid": request["clip_uid"],
        "camera_wearer": {"speaker": "P0", "person_id": request["speaker_id"]},
        "causal_context": {"full_video_start_s": request["window_start_s"],
                           "full_video_end_s": request["window_end_s"], "ends_before_query": True},
        "fixed_p0_question_transcript": transcript,
        "query_boundary_policy": request["query_boundary_policy"],
        "speaker_intervals_without_transcript": request["speaker_schedule"],
    }
    return S.load_prompt("step1_avd_qa") + "\nINPUT:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """First JSON object of a possibly fenced reply."""
    cleaned = re.sub(r"```(?:json)?", "", text.strip(), flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            value, _end = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def normalize_gender(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"female", "woman", "girl", "f", "feminine"}:
        return "female"
    if text in {"male", "man", "boy", "m", "masculine"}:
        return "male"
    if text in {"nonbinary", "non_binary", "nb", "gender_nonconforming"}:
        return "nonbinary"
    return "unknown"


def _confidence(payload: dict[str, Any]) -> float:
    try:
        return max(0.0, min(1.0, float(payload.get("confidence") or 0.0)))
    except (TypeError, ValueError):
        return 0.0


def normalize_asr_result(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("ASR output did not contain a JSON object")
    transcript = " ".join(str(payload.get("transcript") or "").split())
    return {"transcript": transcript, "excluded_speech": " ".join(str(payload.get("excluded_speech") or "").split()),
            "is_question": bool(payload.get("is_question")) and bool(transcript), "confidence": _confidence(payload),
            "reason": str(payload.get("reason") or "")[:1000]}


def normalize_result(payload: dict[str, Any] | None, transcript: str) -> dict[str, Any]:
    """Validate one QA result; a kept speech question that attributes earlier human speech to 'you' is an error."""
    if not isinstance(payload, dict):
        raise ValueError("QA output did not contain a JSON object")
    keep = bool(payload.get("keep"))
    question = " ".join(str(payload.get("question") or "").split())
    answer = " ".join(str(payload.get("answer") or "").split())
    if keep and (not transcript or not question or not answer):
        raise ValueError("kept output requires a transcript, question, and answer")
    need_type = str(payload.get("need_type") or "sound").strip().lower()
    if need_type not in VALID_NEED_TYPES:
        need_type = "sound" if "say" in transcript.lower() else "object"
    if keep and need_type in {"sound", "recall"} and OBSERVER_PERSPECTIVE_VIOLATION.search(question):
        raise ValueError("assistant-directed speech question attributes prior human speech to 'you'")
    modalities = [str(v).strip().lower() for v in payload.get("required_modality") or []
                  if str(v).strip().lower() in VALID_MODALITIES]
    if keep and not modalities:
        modalities = ["audio"] if need_type in {"sound", "recall"} else ["vision"]
    return {"keep": keep, "p0_transcript": transcript, "question": question if keep else "",
            "answer": answer if keep else "", "need_type": need_type,
            "required_modality": list(dict.fromkeys(modalities)),
            "speaker_gender_presentation": normalize_gender(payload.get("speaker_gender_presentation")),
            "overlapping_speech": [], "confidence": _confidence(payload),
            "reason": str(payload.get("reason") or "")[:1000]}


def generate_one(client: Any, request: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
    """Transcription call, then (only for questions) the causal QA call; one auditable response row."""
    prompt_asr = asr_prompt(request)
    last_error: Exception | None = None
    for attempt in range(int(a["retries"]) + 1):
        try:
            raw_asr = client.chat([{"role": "user", "content": [
                {"type": "text", "text": prompt_asr},
                {"type": "text", "text": "Attachment 1: clean P0 voice reference:"},
                _audio_part(request["speaker_reference_audio_path"]),
                {"type": "text", "text": "Attachment 2: query interval to transcribe:"},
                _audio_part(request["query_audio_path"])]}],
                max_tokens=int(a["asr_max_tokens"]), temperature=0.0, top_p=1.0)
            parsed_asr = parse_json_object(raw_asr)
            if parsed_asr is None:
                raise ValueError(f"ASR output did not contain a JSON object: {raw_asr[:1000]!r}")
            asr = normalize_asr_result(parsed_asr)
            transcript = str(asr["transcript"])
            prompt = qa_prompt(request, transcript)
            raw_qa = ""
            if asr["is_question"]:
                raw_qa = client.chat([{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "text", "text": "Causal context video ending before the P0 question:"},
                    _video_part(request["causal_video_path"]),
                    {"type": "text", "text": "Isolated P0 question audio:"},
                    _audio_part(request["query_audio_path"])]}],
                    max_tokens=int(a["max_tokens"]), temperature=float(a["temperature"]), top_p=float(a["top_p"]))
                result = normalize_result(parse_json_object(raw_qa), transcript)
            else:
                result = {"keep": False, "p0_transcript": transcript, "question": "", "answer": "",
                          "need_type": "sound", "required_modality": [], "speaker_gender_presentation": "unknown",
                          "overlapping_speech": [], "confidence": asr["confidence"],
                          "reason": f"ASR did not identify a question: {asr['reason']}"}
            output = {"id": request["id"], "status": "ok", "asr": asr, "result": result,
                      "model": getattr(client, "model", ""), "asr_prompt_sha256": _sha256(prompt_asr),
                      "prompt_sha256": _sha256(prompt)}
            if a["store_raw_response"]:
                output.update(raw_asr_response=raw_asr, raw_response=raw_qa)
            return output
        except Exception as error:  # noqa: BLE001 - parse/validation failures are retried
            last_error = error
            if attempt < int(a["retries"]):
                time.sleep(float(a["retry_sleep_s"]) * (attempt + 1))
    return {"id": request["id"], "status": "error", "error": repr(last_error), "model": getattr(client, "model", "")}


def conversation_id(video_uid: str, clip_uid: str, speaker_id: str) -> str:
    """Stable conversation id scoped to one clip-local camera-wearer identity."""
    return "avd_p0_" + hashlib.sha256(f"{video_uid}\0{clip_uid}\0P{speaker_id}".encode()).hexdigest()[:8]


def assemble_dataset(requests: Sequence[dict[str, Any]],
                     responses: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict]:
    """Kept results -> camera-wearer QA rows (one conversation per clip and wearer), reference bank, stats."""
    response_by_id = {str(row.get("id") or ""): row for row in responses}
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    dropped = Counter()
    for request in requests:
        response = response_by_id.get(str(request["id"]))
        if response is None or response.get("status") != "ok":
            dropped["missing_or_error"] += 1
            continue
        result = response.get("result") if isinstance(response.get("result"), dict) else {}
        if not result.get("keep"):
            dropped["model_drop"] += 1
            continue
        key = (str(request["video_uid"]), str(request["clip_uid"]), str(request["speaker_id"]))
        grouped[key].append({"request": request, "response": response, "result": result})
    rows, references = [], []
    for (video_uid, clip_uid, speaker_id), items in sorted(grouped.items()):
        items.sort(key=lambda item: float(item["request"]["absolute_start_s"]))
        conv_id = conversation_id(video_uid, clip_uid, speaker_id)
        reference_request = max(items, key=lambda item: (
            item["request"]["speaker_reference_policy"] == "non_overlapping_p0_voice_segment",
            float(item["request"]["speaker_reference_interval_s"][1])
            - float(item["request"]["speaker_reference_interval_s"][0])))["request"]
        reference_path = str(reference_request["speaker_reference_audio_path"])
        reference_policy = str(reference_request["speaker_reference_policy"])
        reference_interval = reference_request["speaker_reference_interval_s"]
        votes = Counter(str(item["result"].get("speaker_gender_presentation") or "unknown") for item in items
                        if str(item["result"].get("speaker_gender_presentation") or "unknown") != "unknown")
        stream_uid = f"{video_uid}:{clip_uid}:P{speaker_id}"
        references.append({
            "bank_rank": len(references) + 1, "bank_wav": reference_path, "source_wav": reference_path,
            "video_uid": video_uid, "clip_uid": clip_uid, "conversation_stream_id": stream_uid,
            "original_video_path": str(items[0]["request"]["video_path"]), "person_id": speaker_id,
            "speaker_role": "camera_wearer", "reference_gender": votes.most_common(1)[0][0] if votes else "unknown",
            "reference_gender_source": "llm_audio_presentation", "reference_language": "english",
            "reference_language_source": "dataset_language", "reference_interval_s": reference_interval,
            "provenance": reference_policy})
        previous_time_s: float | None = None
        for turn_index, item in enumerate(items):
            request, response, result = item["request"], item["response"], item["result"]
            inject_time_s = round(float(request["absolute_start_s"]), 3)
            changed = result["question"].casefold() != result["p0_transcript"].casefold()
            flags = ["raw_avd_regenerated", "clip_scoped_p0", "absolute_video_time", "future_reply_excluded"]
            if changed:
                flags += ["assistant_perspective_rewritten", "tts_regeneration_required"]
            asr = response.get("asr") or {}
            rows.append({
                "id": request["id"], "source": "ego4d_avd", "decision_type": "reactive",
                "need_type": result["need_type"], "gold_response_type": "answer",
                "gt_source": "llm_regenerated_from_raw_avd", "question_text": result["question"],
                "gold_answer": result["answer"], "video_path": request["video_path"],
                "audio_path": request["video_path"], "inject_time_s": inject_time_s,
                "evidence_window_s": [round(float(request["window_start_s"]), 3), inject_time_s],
                "required_modality": result["required_modality"], "lang": "en",
                "query_audio_path": "" if changed else request["query_audio_path"],
                "original_query_audio_path": request["query_audio_path"],
                "speaker_reference_audio_path": reference_path, "speaker_reference_person_id": speaker_id,
                "speaker_reference_role": "camera_wearer", "speaker_reference_policy": reference_policy,
                "speaker_reference_interval_s": reference_interval, "conversation_id": conv_id,
                "conversation_turn_index": turn_index, "conversation_round_count": len(items),
                "conversation_parent_id": str(items[0]["request"]["id"]), "is_followup": turn_index > 0,
                "followup_type": "temporal_followup" if turn_index > 0 else "primary_question",
                "depends_on_sample_ids": [entry["request"]["id"] for entry in items[:turn_index]],
                "previous_turn_time_s": previous_time_s,
                "new_stream_window_s": [previous_time_s if previous_time_s is not None else 0.0, inject_time_s],
                "past_context_used": "", "new_stream_used": "Causal stream context before the P0 question.",
                "original_question_text": result["p0_transcript"], "question_text_changed_from_source": changed,
                "conversation_quality_flags": flags, "track": "reactive_long" if len(items) > 1 else "single",
                "quality_tier": "regenerated_avd_asr", "naturalized": changed,
                "meta": {
                    "video_uid": video_uid, "clip_uid": clip_uid, "conversation_stream_id": stream_uid,
                    "person_id": speaker_id, "speaker_id": "P0", "speaker_role": "camera_wearer", "is_wearer": True,
                    "speaker_gender_presentation": result["speaker_gender_presentation"],
                    "speaker_gender_source": "llm_audio_presentation",
                    "source_anchor_id": request["source_anchor_id"],
                    **{k: request[k] for k in ("clip_relative_start_s", "clip_relative_end_s",
                                               "source_absolute_start_s", "source_absolute_end_s",
                                               "absolute_start_s", "absolute_end_s", "query_boundary_policy",
                                               "query_boundary_speaker", "raw_asr_seed_for_recall_only")},
                    "p0_transcript": result["p0_transcript"], "assistant_question": result["question"],
                    "overlapping_speech": result.get("overlapping_speech", []),
                    "asr_regeneration": {
                        "model": response.get("model"), "asr_prompt_sha256": response.get("asr_prompt_sha256"),
                        "asr_confidence": asr.get("confidence"), "asr_reason": asr.get("reason"),
                        "asr_excluded_speech": asr.get("excluded_speech"),
                        "qa_prompt_sha256": response.get("prompt_sha256"), "qa_confidence": result["confidence"],
                        "qa_reason": result["reason"], "causal_video_path": request["causal_video_path"],
                        "causal_cutoff_s": request["window_end_s"]},
                    "rewrite": {"status": "accepted" if changed else "fallback_original",
                                "tts_text": result["question"], "emotion": "neutral",
                                "original_question_text": result["p0_transcript"], "perspective_normalized": changed,
                                "reason": result["reason"]},
                },
            })
            previous_time_s = inject_time_s
    stats = {"request_count": len(requests), "response_count": len(responses), "row_count": len(rows),
             "conversation_count": len(grouped), "dropped": dict(dropped),
             "by_need_type": dict(Counter(row["need_type"] for row in rows)),
             "by_required_modality": dict(Counter("+".join(row["required_modality"]) for row in rows))}
    bank = {"schema": "avd_p0_reference_bank",
            "policy": {"real_audio_only": True, "voice_design_allowed": False,
                       "selection": "same_video_same_clip_same_person_camera_wearer_p0"},
            "selected_count": len(references), "references": references}
    return rows, bank, stats


def stage_avd(cfg: dict[str, Any], p: dict[str, Any], args: argparse.Namespace) -> None:
    """prepare -> generate -> assemble (each resumable; prepare and generate are sharded)."""
    a, paths_cfg = p["avd"], _ego4d_paths(cfg)
    work = _out("avd")
    steps = ("prepare", "generate", "assemble") if args.avd_step == "all" else (args.avd_step,)
    requests_path, responses_path = work / "requests.jsonl", work / "responses.jsonl"
    if "prepare" in steps:
        part = _part(requests_path, args.shard, args.num_shards)
        if part.is_file() and not args.overwrite:
            print(f"[avd] {part.name} exists, skipped prepare", flush=True)
        else:
            if not paths_cfg.get("video_dir"):
                raise KeyError("set sources.ego4d.video_dir (full-length Ego4D videos, <video_uid>.mp4)")
            candidates = build_source_candidates(Path(paths_cfg["avd_dir"]), Path(paths_cfg["video_dir"]),
                                                 pre_s=float(a["pre_s"]), min_query_s=float(a["min_query_s"]))
            candidates = _select(candidates, args)
            print(f"[avd] prepare {len(candidates)} candidates in this shard", flush=True)
            if not args.dry_run:
                io.write_jsonl(part, [materialize_request(c, work, int(a["fps"]), int(a["frame_width"]))
                                      for c in candidates])
    if "generate" in steps:
        requests = _select(_read_parts(requests_path), args)
        print(f"[avd] generate over {len(requests)} requests in this shard", flush=True)
        if not args.dry_run and requests:
            client = _client(cfg, "avd_transcriber")
            out = _part(responses_path, args.shard, args.num_shards)
            if args.overwrite and out.exists():
                out.unlink()
            io.resumable_map(requests, "id", out, lambda request: generate_one(client, request, a))
    if "assemble" in steps and not args.dry_run:
        rows, bank, stats = assemble_dataset(_read_parts(requests_path), _read_parts(responses_path))
        io.write_jsonl(work / "qa_rows.jsonl", rows)
        S.write_json(work / "reference_bank.json", bank)
        S.write_json(work / "assemble_report.json", stats)
        print(f"[avd] assembled {stats['row_count']} rows in {stats['conversation_count']} conversations", flush=True)


# ======================================================================================================
# CLI
# ======================================================================================================

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    ap.add_argument("--avd_step", choices=("prepare", "generate", "assemble", "all"), default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="truncate work lists (smoke tests)")
    ap.add_argument("--dry_run", action="store_true", help="print planned work; no model/ffmpeg calls, no writes")
    ap.add_argument("--overwrite", action="store_true", help="redo work whose outputs exist")
    args = ap.parse_args(argv)
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        raise SystemExit("--shard must be in [0, --num_shards)")
    cfg = config_lib.load(args.config)
    p = _params(cfg)
    runners = {
        "index": lambda: stage_index(cfg, args),
        "units": lambda: stage_units(cfg, p, args),
        "materialize": lambda: stage_materialize(cfg, p, args),
        "caption": lambda: stage_caption(cfg, p, args),
        "verify": lambda: stage_verify(cfg, p, args),
        "tracks": lambda: stage_tracks(cfg, p, args),
        "speech": lambda: stage_speech(cfg, p, args),
        "avd": lambda: stage_avd(cfg, p, args),
    }
    for stage in (STAGES if args.stage == "all" else (args.stage,)):
        if stage == "speech" and args.stage == "all" and "ego4d" not in S.enabled(cfg):
            continue
        if stage == "avd" and args.stage == "all" and "ego4d" not in S.enabled(cfg):
            continue
        print(f"== step 1: {stage}", flush=True)
        runners[stage]()


if __name__ == "__main__":
    main()
