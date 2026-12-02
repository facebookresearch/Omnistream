#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export: model inputs, decontamination, video-disjoint split, OmniStream-Instruct, census and OmniStream-Bench.

Paper: the model inputs of the six-step pipeline, "Statistics" (source and task-family tables) and the OmniStream-Bench
paragraph; Appendix "Data verification" (Splits).

Input: the verified conversations of step 6 (`export.inputs.conversations`). Each carries its Source record
(`source`), turns with the placement of the spoken request on the source timeline (`mix: {start_s, end_s}`, plus
`tts_wav`, `gain_db`, optionally `mix.volume`) and `mixed_media`: the step-5 rendering of the conversation's span with
the requests mixed into the scene audio, whose t=0 is source time `mixed_media_start_s`. Without `mixed_media`,
clips are mixed while rendering (`media.render_mix`, step-5 parameters from `conv["mix_params"]`; the main request of
each turn and its earlier `context_mix` requests).

Stage 1, render (resumable, shardable with --shard/--num_shards; cache `rendered*.jsonl`, clips under `clips/`):
  * per-question windows: [max(0, min(t - 90 s, evidence start)), end of the spoken request + 0.5 s]; the window
    reaches back to the evidence start up to 240 s (else the turn gets no window), as far as the mixed span reaches
    (else `evidence_clipped`); proactive / silent decisions end 1.0 / 0.5 s after the decision moment (and >= 0.5 s
    after a spoken request); 2 fps, 640x360 letterbox, h264 crf 28; the clip must contain the whole request (0.3 s
    slack) or the turn gets no window;
  * multi-turn conversations: one interleaved chunk per spoken turn, [max(previous chunk end, request end + 0.35 s -
    30 s), request end + 0.35 s] (starting at least 0.15 s before the request), a new group after 12 turns or a gap
    of > 300 s, 384x216 at min(2, 16 / duration) fps, crf 32; a group with a failed chunk is dropped.
Stage 2, assemble (one process, after every shard finished):
  * video-disjoint split: a conversation is held out when its source video is listed in `heldout_video_uids`
    (raw video UID = the native id of the source, its Ego-Exo4D take, or the video file stem); non-train sources
    are excluded;
  * OmniStream-Bench single-turn: the held-out reactive turns whose question was not rewritten in step 3 (step 3
    skipped), gold/silver tier, one window each (repeat-then-answer prompt);
  * OmniStream-Bench multi-turn: held-out multi-turn conversations as interleaved prefixes trimmed to the last 4
    chunks, the longest prefix per conversation (scored with model-predicted history at evaluation time);
  * LeakIndex (omnistream/leakindex.py) over the evaluation benchmarks and OmniStream-Bench: a training turn whose
    request hits the question gates (8-gram, exact, 5-gram containment, TF-IDF >= 0.9) or whose answer shares an
    8-gram truncates its conversation there; benchmark media basenames or UUIDs drop the conversation;
  * `omnistream_instruct.jsonl` (one conversation per line), training views `views/single_turn.jsonl` (one window
    row per turn), `views/interleaved.jsonl` (prefix rows, last 4 chunks), `views/audio_only.jsonl`; per-backbone
    layouts and targets are built by sft/; `census.json` (source and task-family tables), `report.json`.

Usage:
    python -m data_gen.export --config configs/data/omnistream_instruct.yaml [--limit N] [--dry_run]
        [--shard i --num_shards n]   # shards render only; a final run without --num_shards assembles
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterator

from omnistream import config as config_lib
from omnistream import io, paths
from data_gen import sources as S
from data_gen import verify as V
from omnistream.leakindex import SPEC_FILE, LeakIndex

STEP = "export"
SILENT = S.SILENT
VID_TAG, AUD_TAG = "<video>", "<audio>"
# Single-turn rows (training windows and OmniStream-Bench): the repeat-then-answer streaming prompt.
REPEAT_SYSTEM = (
    "You are a proactive real-time assistant watching and listening to a video stream. The user "
    "may ask several spoken questions at different times over the stream.\n"
    "Respond in exactly two lines:\n"
    "HEARD: <write the MOST RECENT spoken question you hear in the audio, verbatim; or '(none)' if "
    "no question was asked>\n"
    "ANSWER: <if you heard a question, answer ONLY that most-recent question concisely using what you "
    "saw and heard; else if a salient event warrants a remark, give it; otherwise write exactly "
    "'<no need to response>'>"
)
# Interleaved multi-turn rows: system prompt and per-turn instruction.
CONVQA_SYSTEM = (
    "You are a helpful first-person AI assistant answering spoken questions in an "
    "egocentric audio-video stream. The current question is spoken in the video "
    "audio near the end of each user clip. Answer directly and concisely using "
    "only information available up to the current turn."
)
TURN_INSTRUCTION = "Answer the spoken question in the video."
# The held-out list names CaptainCook4D recordings `cc4d_<recording>`.
HELDOUT_PREFIX = {"captaincook4d": "cc4d_"}

# Defaults of the `export:` config section; unknown keys are an error (`leakindex.benchmarks` is free-form).
DEFAULTS: dict[str, Any] = {
    # Step-6 output, relative to ${OMNISTREAM_WORKSPACE}/data (globs allowed).
    "inputs": {"conversations": ["step6_verification/verified.jsonl"]},
    # True when the conversations were decontaminated before (the rebuild of a released collection).
    "skip_decontamination": False,
    # Raw source-video UIDs of the OmniStream-Bench held-out split (repository-relative path).
    "heldout_video_uids": "data_gen/splits/heldout_video_uids.json",
    # Per-question window: `window_s` before the question, extended back to the evidence start up to `max_window_s`.
    "window_s": 90.0,
    "max_window_s": 240.0,
    "question_end_margin_s": 0.5,
    "decision_tail_s": {"proactive": 1.0, "silent": 0.5},
    "cover_slack_s": 0.3,
    "fps": 2,
    "width": 640,
    "height": 360,
    "crf": 28,
    "preset": "fast",
    # Interleaved chunks of multi-turn conversations.
    "multiturn": {"context_s": 30.0, "max_turns": 12, "max_chunks": 4, "max_gap_s": 300.0, "min_turns": 1,
                  "pre_question_margin_s": 0.15, "question_end_margin_s": 0.35, "target_frames": 16,
                  "width": 384, "height": 216, "crf": 32, "preset": "veryfast"},
    # Quality tiers eligible for OmniStream-Bench (train_only turns never enter the benchmark).
    "bench_tiers": ["gold", "silver"],
    "leakindex": {"benchmarks": {}, "near_dup_threshold": 0.9},
    # Optional short blank clip on the first user turn of audio-only rows (trainers that always run the vision tower).
    "audio_only_blank_video": "",
    "workers": 8,
}
FREE_FORM = {"benchmarks"}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """`export:` merged over DEFAULTS (nested; unknown keys raise)."""
    def walk(defaults: dict[str, Any], given: Any, where: str) -> dict[str, Any]:
        out = S.merged(defaults, given, where)
        for key, value in defaults.items():
            if key not in FREE_FORM and isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = walk(value, (given or {}).get(key), f"{where}.{key}")
        return out

    return walk(DEFAULTS, cfg.get("export"), "export")


def safe_name(text: str) -> str:
    """Compact filesystem-safe, globally unique name for `text`."""
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{clean[:80]}_{digest}" if clean else digest


# ======================================================================================================================
# Split
# ======================================================================================================================

def video_keys(conv: dict[str, Any]) -> set[str]:
    """Raw video UIDs a held-out list may use for this conversation's source."""
    src = conv.get("source") or {}
    meta = src.get("meta") or {}
    sid = str(conv.get("source_id") or src.get("source_id") or "")
    native = str(meta.get("native_id") or (sid.split(":")[1] if ":" in sid else sid))
    keys = {native, sid.split(":", 1)[-1], str(meta.get("take_uid") or ""), str(meta.get("video_uid") or "")}
    if src.get("video_path"):
        keys.add(Path(src["video_path"]).stem)
    prefix = HELDOUT_PREFIX.get(str(src.get("dataset") or ""))
    if prefix:
        keys.add(prefix + native)
    return {k.split(":", 1)[-1] for k in keys if k}


def raw_video_uid(conv: dict[str, Any]) -> str:
    src = conv.get("source") or {}
    meta = src.get("meta") or {}
    sid = str(conv.get("source_id") or "")
    return str(meta.get("take_uid") or meta.get("native_id") or sid.split(":", 1)[-1])


def load_heldout(opts: dict[str, Any]) -> set[str]:
    path = Path(opts["heldout_video_uids"])
    path = path if path.is_absolute() else paths.repo() / path
    return set(json.loads(path.read_text(encoding="utf-8"))["uids"])


def is_video(conv: dict[str, Any]) -> bool:
    return conv.get("kind") != "audio_only" and (conv.get("source") or {}).get("view") != "audio_only"


# ======================================================================================================================
# Plans (pure arithmetic) and rendering
# ======================================================================================================================

def _span(turn: dict[str, Any]) -> tuple[float, float] | None:
    mix = turn.get("mix") or {}
    if mix.get("start_s") is None or mix.get("end_s") is None:
        return None
    return float(mix["start_s"]), float(mix["end_s"])


def window_plan(conv: dict[str, Any], turn: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    """Per-question window of one turn: {status: planned, start_s, end_s, covered_s} or {status: <reason>}."""
    mode = turn.get("mode") or "reactive"
    t = float(turn.get("question_time_s") or 0.0)
    span = _span(turn)
    if mode == "reactive" and span is None:
        return {"status": "unmixed"}
    start, inside = V.window_start(t, turn.get("evidence"), opts["window_s"], opts["max_window_s"])
    if not inside:
        return {"status": "evidence_outside_clip"}
    clipped = start < media_offset(conv)  # the mixed span starts later (its context before the first request)
    start = max(start, media_offset(conv))
    margin = opts["question_end_margin_s"]
    if mode == "reactive":
        end, covered = span[1] + margin, span[1]
    else:
        ans = float(turn["answer_window"][0]) if mode == "proactive" and turn.get("answer_window") else t
        tail = opts["decision_tail_s"][mode]
        end = max(ans + tail, span[1] + margin) if span else ans + tail
        covered = max(ans, span[1]) if span else ans
    duration = float((conv.get("source") or {}).get("duration_s") or 0.0)
    if duration:
        if covered > duration + 0.05:
            return {"status": "outside_video"}
        end = min(end, duration)
    return {"status": "planned", "start_s": round(start, 3), "end_s": round(end, 3),
            "covered_s": round(covered - start, 3), **({"evidence_clipped": True} if clipped else {})}


def chunk_groups(conv: dict[str, Any], mt: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Interleaved chunk plans of a multi-turn conversation (the spoken reactive prefix of its turns)."""
    chunks, prev_end = [], 0.0
    for k, turn in enumerate(conv["turns"]):
        span = _span(turn)
        if (turn.get("mode") or "reactive") != "reactive" or span is None:
            break  # later turns may depend on this one
        q_start, q_end = span
        clip_end = q_end + mt["question_end_margin_s"]
        clip_start = max(prev_end, clip_end - mt["context_s"])
        if clip_start > q_start:
            clip_start = max(0.0, q_start - mt["pre_question_margin_s"])
        clip_start = max(0.0, clip_start)
        if clip_end <= clip_start + 0.05:
            clip_start = max(0.0, q_start - mt["pre_question_margin_s"])
        prev_end = max(prev_end, clip_end)
        chunks.append({"turn": k, "start_s": round(clip_start, 3), "end_s": round(clip_end, 3),
                       "question_start_s": q_start, "question_end_s": q_end})
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    prev_clip_end = None
    for ch in sorted(chunks, key=lambda c: c["question_end_s"]):
        too_long = len(current) >= mt["max_turns"]
        gap = prev_clip_end is not None and ch["question_start_s"] - prev_clip_end > mt["max_gap_s"]
        if current and (too_long or gap):
            if len(current) >= mt["min_turns"]:
                groups.append(current)
            current = []
        current.append(ch)
        prev_clip_end = ch["end_s"]
    if len(current) >= mt["min_turns"]:
        groups.append(current)
    return groups


def plan_conversation(conv: dict[str, Any], opts: dict[str, Any]) -> dict[str, Any]:
    if not is_video(conv):
        return {"windows": [], "groups": []}
    windows = [{"turn": k, **window_plan(conv, t, opts)} for k, t in enumerate(conv["turns"])]
    groups = chunk_groups(conv, opts["multiturn"]) if conv.get("kind") == "multi" else []
    return {"windows": windows, "groups": groups}


def media_offset(conv: dict[str, Any]) -> float:
    """Source time of t=0 of the conversation's mixed media (0 when clips are mixed from the source)."""
    if not conv.get("mixed_media"):
        return 0.0
    return float(conv.get("mixed_media_start_s") or 0.0)


def media_inputs(conv: dict[str, Any], start: float, end: float) -> tuple[str, str, list[tuple], float]:
    """(video, scene audio, requests, time offset) for `media.render_mix` over [start, end] of the source."""
    src = conv.get("source") or {}
    mixed = conv.get("mixed_media")
    if mixed:
        return mixed, mixed, [], media_offset(conv)
    requests = []
    for t in conv["turns"]:
        for ctx in t.get("context_mix") or []:  # earlier unanswered requests spoken before this turn's request
            if ctx.get("tts_wav") and ctx.get("start_s") is not None and start <= ctx["start_s"] <= ctx["end_s"] <= end:
                requests.append((ctx["tts_wav"], float(ctx["start_s"]), float(ctx["end_s"]) - float(ctx["start_s"]),
                                 float(ctx.get("volume") or 1.4)))
        span, mix = _span(t), t.get("mix") or {}
        if t.get("tts_wav") and span and span[0] >= start and span[1] <= end:
            volume = mix.get("volume") or (10 ** (float(t["gain_db"]) / 20.0) if t.get("gain_db") is not None
                                           else 1.4)
            requests.append((t["tts_wav"], span[0], span[1] - span[0], float(volume)))
    return src.get("video_path") or "", src.get("audio_path") or src.get("video_path") or "", sorted(
        requests, key=lambda r: r[1]), 0.0


def render(conv: dict[str, Any], start: float, end: float, covered: float, out: Path, enc: dict[str, Any],
           slack: float) -> dict[str, Any]:
    """Render (or reuse) one clip; ok only when it covers `covered` seconds (the end of the request)."""
    from omnistream import media

    def clip_dur() -> float:
        return float(media.probe(str(out)).get("duration_s") or 0.0) if out.is_file() else 0.0

    info = {"clip": str(out), "start_s": start, "end_s": end}
    if out.is_file() and out.stat().st_size > 1024:
        d = clip_dur()
        if d + slack >= covered:
            return {**info, "status": "ok", "clip_dur": round(d, 3)}
    video, background, requests, offset = media_inputs(conv, start, end)
    if not video:
        return {**info, "status": "no_video"}
    err = media.render_mix(video, background or None, [(w, s - offset, d, v) for w, s, d, v in requests],
                           start - offset, end - offset, str(out), mix=conv.get("mix_params"), width=enc["width"],
                           height=enc["height"], fps=enc["fps"], crf=enc["crf"], preset=enc["preset"])
    if err:
        return {**info, "status": "render_failed", "error": err[-200:]}
    d = clip_dur()
    return {**info, "status": "ok" if d + slack >= covered else "truncated", "clip_dur": round(d, 3)}


def render_conversation(conv: dict[str, Any], plan: dict[str, Any], opts: dict[str, Any], work: Path
                        ) -> dict[str, Any]:
    cid = conv["conv_id"]
    win_dir, chunk_dir = work / "clips" / "windows", work / "clips" / "chunks"
    enc = {k: opts[k] for k in ("fps", "width", "height", "crf", "preset")}
    windows = []
    for w in plan["windows"]:
        if w["status"] != "planned":
            windows.append(w)
            continue
        out = win_dir / f"{safe_name(cid)}_t{w['turn']:02d}.mp4"
        windows.append({"turn": w["turn"], **render(conv, w["start_s"], w["end_s"], w["covered_s"], out, enc,
                                                    opts["cover_slack_s"])})
    mt = opts["multiturn"]
    groups = []
    for gi, group in enumerate(plan["groups"]):
        gid = cid if len(plan["groups"]) == 1 else f"{cid}__g{gi}"
        chunks = []
        for ch in group:
            dur = max(0.2, ch["end_s"] - ch["start_s"])
            fps = min(2.0, max(0.1, mt["target_frames"] / dur))
            out = chunk_dir / (f"{safe_name(gid)}_turn{ch['turn']:03d}_{int(round(ch['start_s'] * 100)):08d}_"
                               f"{int(round(ch['end_s'] * 100)):08d}.mp4")
            r = render(conv, ch["start_s"], ch["end_s"], ch["question_end_s"] - ch["start_s"], out,
                       {"fps": round(fps, 3), **{k: mt[k] for k in ("width", "height", "crf", "preset")}},
                       opts["cover_slack_s"])
            chunks.append({**ch, **r})
        groups.append({"conversation_id": gid, "turns": [c["turn"] for c in chunks], "chunks": chunks,
                       "status": "ok" if all(c["status"] == "ok" for c in chunks) else "chunk_failed"})
    return {"conv_id": cid, "windows": windows, "groups": groups}


# ======================================================================================================================
# Rows
# ======================================================================================================================

def single_turn_row(conv: dict[str, Any], k: int, win: dict[str, Any], window_s: float) -> dict[str, Any]:
    """One per-question window in the evaluation contract (also the single-turn training row)."""
    t, src = conv["turns"][k], conv.get("source") or {}
    mode = t.get("mode") or "reactive"
    return {
        "messages": [{"role": "system", "content": REPEAT_SYSTEM}, {"role": "user", "content": VID_TAG},
                     {"role": "assistant", "content": SILENT if mode == "silent" else str(t.get("answer") or "")}],
        "videos": [win["clip"]], "audios": [], "sample_type": mode, "family": t.get("skill") or mode,
        "task_family": t.get("task_family"), "video_uid": raw_video_uid(conv),
        "t": round(float(t.get("question_time_s") or 0.0), 3), "_use_audio_in_video": True,
        "id": f"{conv['conv_id']}:t{k}", "conv_id": conv["conv_id"], "turn": k, "src": src.get("dataset"),
        "view": src.get("view"), "need": t.get("skill"), "question_text": t.get("question"),
        "spoken_text": t.get("spoken_text") or t.get("question"), "prompt_variant": "repeat", "window_s": window_s,
        "clip_interval_s": [win["start_s"], win["end_s"]], "quality": t.get("quality"),
    }


def convqa_sample(conv: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
    """One multi-turn sample: an interleaved chunk + spoken-question turn per user turn, references as answers."""
    src = conv.get("source") or {}
    msgs: list[dict[str, Any]] = [{"role": "system", "content": CONVQA_SYSTEM}]
    meta = []
    for ch in group["chunks"]:
        t = conv["turns"][ch["turn"]]
        msgs.append({"role": "user", "content": " ".join(
            [VID_TAG, f"[t={int(round(ch['question_end_s']))}s]", TURN_INSTRUCTION]).strip()})
        msgs.append({"role": "assistant", "content": str(t.get("answer") or "").strip()})
        meta.append({"turn_id": f"{conv['conv_id']}:t{ch['turn']}", "question": t.get("question"),
                     "spoken_text": t.get("spoken_text") or t.get("question"), "reference": t.get("answer"),
                     "source": src.get("dataset"), "need_type": t.get("skill"), "decision_type": t.get("mode"),
                     "task_family": t.get("task_family"), "video_uid": raw_video_uid(conv),
                     "question_start_s": ch["question_start_s"], "question_end_s": ch["question_end_s"],
                     "clip_interval_s": [ch["start_s"], ch["end_s"]]})
    n = len(group["chunks"])
    return {"messages": msgs, "videos": [ch["clip"] for ch in group["chunks"]], "audios": [],
            "sample_type": "convqa_muxed", "task": "stream_egocentric_convqa_muxed_audio_question",
            "conversation_id": group["conversation_id"], "conv_id": conv["conv_id"],
            "video_uid": raw_video_uid(conv), "video_path": src.get("video_path"), "source": src.get("dataset"),
            "sources": [src.get("dataset")], "view": src.get("view"), "required_modality": "audio_in_video",
            "need_types": [m["need_type"] for m in meta], "turn_ids": [m["turn_id"] for m in meta],
            "turn_times": [m["question_end_s"] for m in meta],
            "video_intervals": [m["clip_interval_s"] for m in meta], "questions": [m["question"] for m in meta],
            "references": [m["reference"] for m in meta], "turn_video_ranges": [[i, i + 1] for i in range(n)],
            "turn_audio_ranges": [[0, 0] for _ in range(n)], "turn_metadata": meta}


def _media_counts(messages: list[dict[str, Any]]) -> tuple[int, int]:
    text = "".join(str(m.get("content") or "") for m in messages)
    return text.count(VID_TAG), text.count(AUD_TAG)


def expand_conversation(sample: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """One reference-history training prefix per assistant turn (only the last assistant turn is supervised)."""
    videos, audios = list(sample.get("videos") or []), list(sample.get("audios") or [])
    turn_index = 0
    for i, message in enumerate(sample["messages"]):
        if message.get("role") != "assistant":
            continue
        prefix = sample["messages"][: i + 1]
        n_vid, n_aud = _media_counts(prefix)
        if n_vid > len(videos) or n_aud > len(audios):
            raise ValueError(f"media tags exceed paths: videos={n_vid}/{len(videos)}, audios={n_aud}/{len(audios)}")
        row = {k: v for k, v in sample.items() if k not in ("messages", "videos", "audios")}
        row.update({"messages": prefix, "videos": videos[:n_vid], "audios": audios[:n_aud],
                    "interleaved_turn_index": turn_index, "supervise_last_assistant_only": True})
        yield row
        turn_index += 1


def trim_oldest_turn(sample: dict[str, Any]) -> dict[str, Any] | None:
    """Remove the oldest complete user/assistant turn (and its media), keeping system messages."""
    messages = list(sample["messages"])
    first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if first_user is None:
        return None
    first_assistant = next((i for i in range(first_user + 1, len(messages))
                            if messages[i].get("role") == "assistant"), None)
    if first_assistant is None or first_assistant == len(messages) - 1:
        return None
    n_vid, n_aud = _media_counts(messages[first_user:first_assistant + 1])
    trimmed = dict(sample)
    trimmed["messages"] = messages[:first_user] + messages[first_assistant + 1:]
    trimmed["videos"] = list(sample.get("videos") or [])[n_vid:]
    trimmed["audios"] = list(sample.get("audios") or [])[n_aud:]
    trimmed["interleaved_window_start"] = int(sample.get("interleaved_window_start", 0)) + 1
    return trimmed


def interleaved_rows(conv: dict[str, Any], rec: dict[str, Any], max_chunks: int) -> list[dict[str, Any]]:
    """Prefix rows of every rendered group, each trimmed to the last `max_chunks` chunks."""
    rows = []
    for group in rec.get("groups") or []:
        if group["status"] != "ok":
            continue
        for row in expand_conversation(convqa_sample(conv, group)):
            while len(row.get("videos", [])) > max_chunks:
                row = trim_oldest_turn(row)
            rows.append(row)
    return rows


def cut_groups(rec: dict[str, Any], n: int) -> dict[str, Any]:
    """Rendered groups limited to the first `n` turns of their conversation (truncated conversations)."""
    groups = []
    for g in rec.get("groups") or []:
        chunks = [ch for ch in g["chunks"] if ch["turn"] < n]
        if chunks:
            groups.append({**g, "chunks": chunks,
                           "status": "ok" if all(ch["status"] == "ok" for ch in chunks) else "chunk_failed"})
    return {"groups": groups}


def longest_prefix(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per conversation_id the first row with the most assistant turns, sorted by conversation_id."""
    best: dict[str, tuple[int, dict[str, Any]]] = {}
    for r in rows:
        n = sum(m.get("role") == "assistant" for m in r.get("messages", []))
        old = best.get(r["conversation_id"])
        if old is None or n > old[0]:
            best[r["conversation_id"]] = (n, r)
    return [best[cid][1] for cid in sorted(best)]


def audio_only_rows(conv: dict[str, Any], blank_video: str) -> list[dict[str, Any]]:
    """Prefix rows of an audio-only conversation: one `<audio>` (TTS of the user turn) per user turn."""
    turns = []
    for t in conv["turns"]:
        if not t.get("tts_wav"):
            break
        turns.append(t)
    system = str((conv.get("meta") or {}).get("system") or "").strip()
    rows = []
    for k in range(len(turns)):
        msgs = [{"role": "system", "content": system}] if system else []
        for j in range(k + 1):
            msgs.append({"role": "user", "content": VID_TAG + AUD_TAG if j == 0 and blank_video else AUD_TAG})
            msgs.append({"role": "assistant", "content": str(turns[j].get("answer") or "")})
        row = {"messages": msgs, "audios": [t["tts_wav"] for t in turns[:k + 1]], "conv_id": conv["conv_id"],
               "turn": k, "task_family": turns[k].get("task_family"), "supervise_last_assistant_only": True}
        if blank_video:
            row["videos"] = [blank_video]
        rows.append(row)
    return rows


# ======================================================================================================================
# Decontamination
# ======================================================================================================================

def user_texts(turn: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(str(x) for x in (turn.get("question"), turn.get("question_written"),
                                               turn.get("spoken_text")) if x))


def clip_paths(rec: dict[str, Any] | None) -> list[str]:
    rec = rec or {}
    return [w["clip"] for w in rec.get("windows", []) if w.get("clip")] + [
        c["clip"] for g in rec.get("groups", []) for c in g["chunks"] if c.get("clip")]


def decontaminate(convs: list[dict[str, Any]], rendered: dict[str, Any], idx: LeakIndex
                  ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Drop conversations with benchmark media / UUIDs; truncate each at its first leaking turn."""
    texts, owners = [], []
    for ci, c in enumerate(convs):
        for k, t in enumerate(c["turns"]):
            for u in user_texts(t):
                texts.append(u)
                owners.append((ci, k))
    sims: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
    for owner, (s, _) in zip(owners, idx.near_dup(texts)):
        sims[owner].append(s)
    kept, stats = [], collections.Counter()
    for ci, c in enumerate(convs):
        src = c.get("source") or {}
        media = [src.get("video_path") or "", src.get("audio_path") or "", c.get("mixed_media") or ""] + \
            clip_paths(rendered.get(c["conv_id"]))
        if idx.media_hits(media):
            stats["leak_basename"] += 1
            continue
        if idx.uuid_hits([c.get("source_id") or ""] + media + [str(t.get(f) or "") for t in c["turns"]
                                                             for f in ("question", "spoken_text", "answer")]):
            stats["leak_uuid"] += 1
            continue
        cut = None
        for k, t in enumerate(c["turns"]):
            reason = idx.turn_reason(user_texts(t), str(t.get("answer") or ""), sims.get((ci, k), []))
            if reason:
                stats[reason] += 1
                cut = k
                break
        if cut == 0:
            stats["conversations_dropped"] += 1
            continue
        if cut is not None:
            stats["conversations_truncated"] += 1
            c = {**c, "turns": c["turns"][:cut]}
        kept.append(c)
    return kept, dict(stats)


# ======================================================================================================================
# Collection and census
# ======================================================================================================================

# Source names and view letters of the paper's source table
# (E ego, X exo, T third-person, A audio only, -- not assigned).
SOURCE_NAMES = {"captaincook4d": "CaptainCook4D", "ego4d": "Ego4D", "egoexo4d": "Ego-Exo4D", "hd_epic": "HD-EPIC",
                "holoassist": "HoloAssist", "perception_test": "Perception Test", "ami": "AMI",
                "paralinguistic": "Ego4D", "audio_only": "Synthetic spoken dialogues"}
VIEW_LABELS = {"ego": "E", "exo": "X", "third_person": "T", "audio_only": "A"}


def domain_of(conv: dict[str, Any]) -> str:
    return "audio_visual" if is_video(conv) else "audio_only"


def census_view(conv: dict[str, Any]) -> str:
    """Source-table view; Ego4D clips with added ambient sounds (paralinguistic items) are not assigned a view."""
    src = conv.get("source") or {}
    if src.get("dataset") == "paralinguistic":
        return "--"
    return VIEW_LABELS.get("audio_only" if not is_video(conv) else str(src.get("view")), "--")


def video_key(conv: dict[str, Any]) -> str | None:
    """Unique source recording: Ego-Exo4D take (per view row), paralinguistic item (variants merged), native id."""
    if not is_video(conv):
        return None
    src = conv.get("source") or {}
    meta = src.get("meta") or {}
    return str(meta.get("take_uid") or meta.get("item_id") or meta.get("native_id") or raw_video_uid(conv))


def polarity(answer: str) -> str:
    """yes | no for answers to yes/no questions, else open."""
    a = (answer or "").strip().lower()
    return "yes" if a.startswith("yes") else "no" if a.startswith("no") else "open"


AUDIO_ONLY_FIELDS = ("type", "spec", "ambient", "answer_key", "must_account_for", "requirements", "category")
TURN_FIELDS = ("checks", "current_text", "final_intent")


def collection_record(conv: dict[str, Any], rec: dict[str, Any] | None) -> dict[str, Any]:
    """One OmniStream-Instruct conversation (the record sft/mixture.py and sft/targets.py read)."""
    src, meta = conv.get("source") or {}, conv.get("meta") or {}
    rec = rec or {}
    windows = {w["turn"]: w for w in rec.get("windows", []) if w.get("status") == "ok"}
    chunks = {c["turn"]: c for g in rec.get("groups", []) if g["status"] == "ok" for c in g["chunks"]}
    video = is_video(conv)
    turns = []
    for k, t in enumerate(conv["turns"]):
        span, win, ch, tm = _span(t), windows.get(k), chunks.get(k), t.get("meta") or {}
        spoken = bool(span or t.get("tts_wav"))
        turn = {
            "qa_id": t.get("qa_id"), "task_family": t.get("task_family"), "skill": t.get("skill"),
            "mode": t.get("mode") or "reactive",
            # transcript of the spoken request (empty for a decision turn without one); never typed text
            "question": str(t.get("spoken_text") or t.get("question") or "") if spoken else "", "typed": False,
            "question_text": t.get("question"), "question_written": t.get("question_written") or t.get("question"),
            "answer": t.get("answer"), "polarity": tm.get("polarity") or polarity(str(t.get("answer") or "")),
            "question_time_s": t.get("question_time_s"), "evidence": t.get("evidence"),
            "depends_on": t.get("depends_on") or [],
            "speech": {"wav": t.get("tts_wav"), "start_s": span[0] if span else None,
                       "end_s": span[1] if span else None, "gain_db": t.get("gain_db"), "style": t.get("style"),
                       "emotion": t.get("emotion")},
            "window_video": win["clip"] if win else None,
            "window": [win["start_s"], win["end_s"]] if win else None,
            "segment_video": ch["clip"] if ch else None,
            "segment": [ch["start_s"], ch["end_s"]] if ch else None,
            "audio": None if video else t.get("tts_wav"),
            "score": t.get("score"), "quality": t.get("quality"), "keep": True, "meta": tm}
        facts = t.get("facts") or tm.get("facts")
        if facts:
            turn["facts"] = facts
        if t.get("evidence_text") or tm.get("evidence_text"):
            turn["evidence_text"] = t.get("evidence_text") or tm["evidence_text"]
        for key in TURN_FIELDS:
            if t.get(key) is not None or tm.get(key) is not None:
                turn[key] = t.get(key) if t.get(key) is not None else tm[key]
        turns.append(turn)
    out = {"conv_id": conv["conv_id"], "source_id": conv.get("source_id"), "kind": conv.get("kind"),
           "dataset": src.get("dataset"), "view": src.get("view"),
           "task_family": conv.get("task_family") or (turns[0]["task_family"] if turns else None),
           "source_name": SOURCE_NAMES.get(str(src.get("dataset")), str(src.get("dataset"))),
           "census_view": census_view(conv), "video_key": video_key(conv), "domain": domain_of(conv),
           "source_video": src.get("video_path"), "mixed_media": conv.get("mixed_media"),
           "voice_id": conv.get("voice_id"), "quality": conv.get("quality"), "keep": True}
    perspective = conv.get("perspective") or meta.get("perspective")
    if perspective:
        out["perspective"] = perspective
    if not video:
        for key in AUDIO_ONLY_FIELDS:
            value = conv.get(key) if conv.get(key) is not None else meta.get(key)
            if value is not None:
                out[key] = value
        out.setdefault("type", turns[0]["skill"] if turns else None)
    out.update(meta=meta, turns=turns)
    return out


def census(collection: list[dict[str, Any]], training_rows: dict[str, int]) -> dict[str, Any]:
    """Source and task-family tables over the collection (conversations before turn-prefix expansion)."""
    from data_gen import tasks

    by_source: dict[tuple[str, str], dict[str, Any]] = collections.defaultdict(
        lambda: {"videos": set(), "conversations": 0, "turns": 0})
    rows, modes, domains = collections.Counter(), collections.Counter(), collections.Counter()
    for c in collection:
        cell = by_source[(c["source_name"], c["census_view"])]
        cell["conversations"] += 1
        cell["turns"] += len(c["turns"])
        if c.get("video_key"):
            cell["videos"].add(c["video_key"])
        domains[c["domain"]] += len(c["turns"])
        for t in c["turns"]:
            mode = t.get("mode") or "reactive"
            fam = t.get("task_family") or ""
            if fam in tasks.FAMILIES:
                rows[(tasks.FAMILIES[fam]["domain"], tasks.table1_row(fam, mode))] += 1
            else:
                rows[(c["domain"], f"unmapped:{fam}")] += 1
            modes[mode] += 1
    total = sum(domains.values())

    def share(n: int) -> float:
        return round(100.0 * n / total, 2) if total else 0.0

    sources = [{"source": s, "view": v, "videos": len(x["videos"]), "conversations": x["conversations"],
                "turns": x["turns"]} for (s, v), x in sorted(by_source.items())]
    return {
        "definition": "OmniStream-Instruct training collection after decontamination; one conversation per input "
                      "before turn-prefix expansion; videos = unique source recordings per (source, view) row "
                      "(Ego-Exo4D takes counted in both view rows, paralinguistic variants merged).",
        "totals": {"conversations": len(collection), "turns": total,
                   "audio_visual_turns": domains["audio_visual"], "audio_only_turns": domains["audio_only"],
                   "videos": sum(x["videos"] for x in sources), "training_rows": training_rows},
        "sources": sources,
        "task_families": [{"domain": d, "family": f, "turns": n, "share": share(n)}
                          for (d, f), n in sorted(rows.items(), key=lambda kv: (kv[0][0] != "audio_visual", -kv[1]))],
        "interaction_modes": [{"mode": m, "turns": modes[m], "share": share(modes[m])} for m in tasks.MODES],
    }


# ======================================================================================================================
# Driver
# ======================================================================================================================

def assemble(convs: list[dict[str, Any]], rendered: dict[str, Any], opts: dict[str, Any], work: Path,
             smoke: bool) -> dict[str, Any]:
    uids = load_heldout(opts)
    report: dict[str, Any] = {"conversations_in": len(convs)}
    split = collections.Counter()
    train, held = [], []
    for c in convs:
        if (c.get("source") or {}).get("split", "train") != "train":
            split["excluded_non_train_split"] += 1
        elif is_video(c) and video_keys(c) & uids:
            held.append(c)
        else:
            train.append(c)
    split.update(train=len(train), heldout=len(held),
                 heldout_videos=len({raw_video_uid(c) for c in held}))
    report["split"] = dict(split)

    """
    Step 1: OmniStream-Bench (single-turn windows of standalone turns; multi-turn longest prefixes)
    """
    bench_single = []
    for c in held:
        wins = {w["turn"]: w for w in (rendered.get(c["conv_id"]) or {}).get("windows", []) if w.get("status") == "ok"}
        for k, t in enumerate(c["turns"]):
            standalone = (t.get("question") or "") == (t.get("question_written") or t.get("question") or "")
            if (t.get("mode") or "reactive") == "reactive" and standalone and t.get("quality") in opts["bench_tiers"] \
                    and k in wins:
                bench_single.append(single_turn_row(c, k, wins[k], opts["window_s"]))
    mt = opts["multiturn"]
    multi_rows = []
    for c in held:  # the prefix of benchmark-tier turns of every held-out multi-turn conversation
        if c.get("kind") == "multi":
            n = next((k for k, t in enumerate(c["turns"]) if t.get("quality") not in opts["bench_tiers"]),
                     len(c["turns"]))
            multi_rows += interleaved_rows(c, cut_groups(rendered.get(c["conv_id"]) or {}, n), mt["max_chunks"])
    bench_multi = longest_prefix(multi_rows)
    bench_dir = work / "bench"
    io.write_jsonl(bench_dir / "omnistream_bench_single_turn.jsonl", bench_single)
    io.write_jsonl(bench_dir / "omnistream_bench_multi_turn.jsonl", bench_multi)
    report["bench"] = {"single_turn_rows": len(bench_single),
                       "single_turn_videos": len({r["video_uid"] for r in bench_single}),
                       "multi_turn_conversations": len(bench_multi),
                       "multi_turn_scored_turns": sum(sum(m["role"] == "assistant" for m in r["messages"])
                                                      for r in bench_multi)}

    """
    Step 2: LeakIndex over the evaluation benchmarks + OmniStream-Bench; decontaminate the training conversations
    """
    lk = opts["leakindex"]
    if opts["skip_decontamination"]:
        kept = train
        report["leakindex"] = {"skipped": "the conversations were decontaminated before the release"}
    else:
        kept = _decontaminate(train, rendered, lk, bench_dir, work, smoke, report)

    """
    Step 3: collection, training views, census
    """
    return _write_collection(kept, rendered, opts, mt, work, report, smoke)


def _decontaminate(train: list[dict[str, Any]], rendered: dict[str, Any], lk: dict[str, Any], bench_dir: Path,
                   work: Path, smoke: bool, report: dict[str, Any]) -> list[dict[str, Any]]:
    benchmarks, missing = {}, []
    for name, path in (lk["benchmarks"] or {}).items():
        if Path(path).is_file():
            benchmarks[name] = str(path)
        else:
            missing.append(f"{name}: {path}")
    if not smoke and (missing or not benchmarks):
        raise SystemExit("export.leakindex.benchmarks: " + ("missing manifests " + "; ".join(missing) if missing
                                                             else "no evaluation benchmark configured"))
    benchmarks["heldout"] = str(bench_dir / "omnistream_bench_single_turn.jsonl")
    benchmarks["heldout_multiturn"] = str(bench_dir / "omnistream_bench_multi_turn.jsonl")
    S.write_json(work / SPEC_FILE, {"benchmarks": benchmarks, "near_dup_threshold": lk["near_dup_threshold"]})
    idx = LeakIndex.build(benchmarks, lk["near_dup_threshold"])
    kept, leak = decontaminate(train, rendered, idx)
    report["leakindex"] = {**idx.report(), "missing_manifests_skipped": missing, "gate": leak}
    return kept


def _write_collection(kept: list[dict[str, Any]], rendered: dict[str, Any], opts: dict[str, Any], mt: dict[str, Any],
                      work: Path, report: dict[str, Any], smoke: bool) -> dict[str, Any]:
    collection = []
    for c in kept:
        rec = rendered.get(c["conv_id"]) or {}
        collection.append(collection_record(c, {**rec, **cut_groups(rec, len(c["turns"]))}))
    single_rows, inter_rows, ao_rows = [], [], []
    for c in kept:
        rec = rendered.get(c["conv_id"]) or {}
        if not is_video(c):
            ao_rows += audio_only_rows(c, opts["audio_only_blank_video"])
            continue
        wins = {w["turn"]: w for w in rec.get("windows", []) if w.get("status") == "ok"}
        single_rows += [single_turn_row(c, k, wins[k], opts["window_s"]) for k in range(len(c["turns"])) if k in wins]
        if c.get("kind") == "multi":  # groups cut back to the turns that survived decontamination
            inter_rows += interleaved_rows(c, cut_groups(rec, len(c["turns"])), mt["max_chunks"])
    io.write_jsonl(work / "omnistream_instruct.jsonl", collection)
    io.write_jsonl(work / "views" / "single_turn.jsonl", single_rows)
    io.write_jsonl(work / "views" / "interleaved.jsonl", inter_rows)
    io.write_jsonl(work / "views" / "audio_only.jsonl", ao_rows)
    training_rows = {"single_turn": len(single_rows), "interleaved": len(inter_rows), "audio_only": len(ao_rows)}
    tables = census(collection, training_rows)
    S.write_json(work / "census.json", tables)
    windows = [w for r in rendered.values() for w in r.get("windows", [])]
    report["render"] = {"windows": dict(collections.Counter(w["status"] for w in windows)),
                        "groups": dict(collections.Counter(g["status"] for r in rendered.values()
                                                           for g in r.get("groups", [])))}
    report["collection"] = {"conversations": len(collection), **tables["totals"]}
    report["smoke"] = smoke
    S.write_json(work / "report.json", report)
    print(json.dumps(report, indent=1))
    return report


def run(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    opts = settings(cfg)
    convs = [c for c in V.workspace_rows(opts["inputs"]["conversations"]) if c.get("conv_id") and c.get("turns")]
    convs = io.shard(convs, args.shard, args.num_shards)
    convs = convs[: args.limit] if args.limit else convs
    plans = {c["conv_id"]: plan_conversation(c, opts) for c in convs}
    if args.dry_run:
        uids = load_heldout(opts)
        summary = {"step": STEP, "dry_run": True, "conversations": len(convs),
                   "heldout_conversations": sum(is_video(c) and bool(video_keys(c) & uids) for c in convs),
                   "windows": dict(collections.Counter(w["status"] for p in plans.values() for w in p["windows"])),
                   "chunk_groups": sum(len(p["groups"]) for p in plans.values()),
                   "chunks": sum(len(g) for p in plans.values() for g in p["groups"])}
        print(json.dumps(summary, indent=1))
        return summary
    work = paths.data_dir(STEP)
    rendered = V.resumable_results(convs, "conv_id", work, "rendered",
                                   lambda c: render_conversation(c, plans[c["conv_id"]], opts, work),
                                   shard=args.shard, num_shards=args.num_shards, workers=opts["workers"])
    if args.num_shards > 1:
        done = {"step": STEP, "shard": args.shard, "num_shards": args.num_shards,
                "rendered": sum(c["conv_id"] in rendered for c in convs), "conversations": len(convs)}
        print(json.dumps(done))
        return done
    return assemble(convs, rendered, opts, work, smoke=bool(args.limit))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N conversations (smoke test)")
    ap.add_argument("--dry_run", action="store_true", help="plan clips and the split without rendering or writing")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(config_lib.load(args.config), args)


if __name__ == "__main__":
    main()
