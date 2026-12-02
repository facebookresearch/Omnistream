#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 5: speech synthesis (Qwen3-TTS-12Hz-1.7B-Base) and scene mixing of every spoken request.

Voices (one per source video, or per take for synchronized camera views; one per dialogue for audio-only
conversations): a recording of the asking speaker when one exists (a source or question speaker reference, e.g. the
camera wearer's own question audio), else a voice-bank recording from the same video, else a
voice from the 102-speaker bank whose gender matches the visible speaker (`meta.visual_gender` / `wearer_gender`, or
labelled by a VLM from four frames at the question times), else a voice in the target language. Choices are stable
hashes of the video, so reruns keep the same voice.

Synthesis: voice cloning of each request's `spoken_text` (step 4); batch 16 then a batch-4 retry pass; at most 300
new tokens per request (400 for audio-only turns). Pre-mix checks: >= 0.5 s, <= 0.75 s per word (babble tail),
transcript WER <= 0.20 (Qwen3-Omni ASR) and a slot that fits. A request failing them is synthesized once more with
its first fallback wording that is predicted to fit (marker-free rewrite, then the original question).

Mixing (per conversation): each request starts at its time (`request_time_s`, default the question time; earlier
`context_requests` at their own times) or ends there (`meta.question_anchor: end`), and must lie inside the video,
at least 0.25 s after the previous request; the first turn with a request that cannot be placed cuts the
conversation (later turns depend on it). Gain: the request's active speech level is set 3 dB above the
active scene level in the 20 s window around it, clamped to [-6, +7.5] dB and to a volume factor in [0.65, 2.4]
(1.4 when the scene level cannot be measured). The requests are laid on a silent track with 15 ms fades, the scene
audio is ducked by a sidechain compressor keyed on that track (threshold 0.01, ratio 10, attack 5 ms, release
250 ms), the sum is peak limited at 0.95 and the conversation's span is rendered in the training clip format
(640x360, 2 fps). Each request must end up >= 1 dB louder than the second before it, otherwise the conversation is
cut there and re-rendered. Audio-only turns: 0.8-29.5 s, 1.0-5.5 words/s, not silent; ambient-memory dialogues get
their ambient cue mixed under the stated turn; any failing turn drops the dialogue.

Output `${OMNISTREAM_WORKSPACE}/data/step5_speech_mixing/conversations.jsonl`: conversations with `voice_id`,
`mixed_media` (the rendered span), `mixed_media_start_s` (source time of media t = 0) and `mix_params`; per turn
`tts_wav`, `gain_db`, `mix: {start_s, end_s, volume}` (source time) and `spoken_text` = the synthesized wording.

Stages (`--stage`): bank (build the voice bank from real recordings), gender (VLM labels; sharded), voices,
tts (GPU; sharded; run again after `asr` for the fallback wordings), asr (GPU; sharded), mix (CPU; sharded),
finalize. `all` runs them in order for a single process.

Usage:
    python -m data_gen.step5_speech_mixing --config configs/data/omnistream_instruct.yaml [--stage all]
        [--shard 0 --num_shards 1] [--limit N] [--dry_run]
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

from omnistream import config as config_lib
from data_gen import tts
from omnistream import io, media, paths
from data_gen import verify as V
from data_gen.sources import merged

STEP = "step5_speech_mixing"

# Defaults of the `step5:` section (paper step 5); unknown keys are an error.
DEFAULTS: dict[str, Any] = {
    "input": "step4_spoken_rewrite/conversations.jsonl",  # relative to ${OMNISTREAM_WORKSPACE}/data
    # Voice bank construction from real speech recordings (`--stage bank`): a directory of wavs or a JSONL of
    # {wav, source_id, video_path, ...}; `count` voices by k-center selection, then the `extra` banks are appended.
    "voice_bank": {"sources": "", "video_dirs": {"ego4d": "", "teleego": ""}, "candidates": "", "count": 100,
                   "extra": []},
    "voices": {"reference_labels": "", "male_f0_max_hz": 155.0, "female_f0_min_hz": 185.0,
               "own_video_voice": True},
    "visual_gender": {"enabled": True, "llm": "vlm", "frames": 4, "frame_width": 640, "max_tokens": 180,
                      "workers": 16},
    "synthesis": {"batch_size": 16, "retry_batch_size": 4, "max_new_tokens": 300, "max_new_tokens_audio_only": 400},
    "asr": {"enabled": True, "model": "", "batch_size": 32, "max_new_tokens": 96},
    "gates": {"min_request_s": 0.5, "max_s_per_word": 0.75, "max_wer": 0.20, "audible_min_db": 1.0,
              "fit_margin_s": 0.15},
    "placement": {"margin_s": 0.25, "context_s": 90.0, "max_context_s": 240.0, "tail_s": 1.0},
    "calibration": {"window_s": 20.0, "samples_per_video": 0, "sample_rate": 16000, "min_active_ratio": 0.02,
                    "target_offset_db": 3.0, "gain_db_bounds": [-6.0, 7.5], "volume_bounds": [0.65, 2.4],
                    "default_volume": 1.4},
    "mixing": {"background_volume": 1.0, "duck_threshold": 0.01, "duck_ratio": 10.0, "duck_attack_ms": 5.0,
               "duck_release_ms": 250.0, "limiter_limit": 0.95, "mix_gain": 1.0, "fade_ms": 15.0},
    "render": {"width": 640, "height": 360, "fps": 2, "crf": 28, "preset": "fast", "audio_bitrate": "128k",
               "sample_rate": 48000},
    "audio_only": {"min_s": 0.8, "max_s": 29.5, "min_words_per_s": 1.0, "max_words_per_s": 5.5, "min_rms": 0.001,
                   "ambient_lead_s": 1.0, "ambient_tail_s": 0.6, "ambient_relative_rms": 0.35},
    "workers": 8,
}
TTS_DEFAULTS = {"model": "", "voice_bank": "", "device": "cuda:0"}


def settings(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(`step5:` merged over DEFAULTS, `tts:` merged over TTS_DEFAULTS); unknown keys raise."""
    def walk(defaults: dict[str, Any], given: Any, where: str) -> dict[str, Any]:
        out = merged(defaults, given, where)
        for key, value in defaults.items():
            if isinstance(value, dict) and value and isinstance(out.get(key), dict):
                out[key] = walk(value, (given or {}).get(key), f"{where}.{key}")
        return out

    return walk(DEFAULTS, cfg.get("step5"), "step5"), merged(TTS_DEFAULTS, cfg.get("tts"), "tts")


# ================================================================================================================
# Plan: requests and their wordings
# ================================================================================================================

def _h(*parts: Any, n: int = 16) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:n]


def voice_key(conv: dict[str, Any]) -> str:
    """Voice unit: the take (all camera views of one recording), the source video, or the audio-only dialogue."""
    if conv.get("kind") == "audio_only":
        return f"dialogue:{conv['conv_id']}"
    meta = conv.get("meta") or {}
    return f"take:{meta['take_uid']}" if meta.get("take_uid") else f"video:{conv['source_id']}"


def requests_of(conv: dict[str, Any]) -> list[dict[str, Any]]:
    """Spoken requests of one conversation in time order: each turn's request (`spoken_text`, spoken at
    `request_time_s`, default the question time) preceded by its unanswered `context_requests`."""
    out = []
    audio_only = conv.get("kind") == "audio_only"
    anchor_end = (conv.get("meta") or {}).get("question_anchor") == "end"
    for j, turn in enumerate(conv["turns"]):
        lang = tts.target_language((turn.get("meta") or {}).get("lang") or "en")
        base = {"conv_id": conv["conv_id"], "turn": j, "audio_only": audio_only, "language": lang}
        for i, ctx in enumerate(turn.get("context_requests") or []):
            out.append({**base, "req_id": f"{conv['conv_id']}#{j}c{i}", "kind": "context",
                        "time_s": float(ctx["time_s"]), "anchor_end": False, "texts": [str(ctx["question"])]})
        text = str(turn.get("spoken_text") or "").strip()
        if text:
            texts = [text] + [t for t in (turn.get("rewrite") or {}).get("fallback_texts") or [] if t and t != text]
            out.append({**base, "req_id": f"{conv['conv_id']}#{j}", "kind": "main", "texts": texts,
                        "time_s": float(turn.get("request_time_s", turn.get("question_time_s")) or 0.0),
                        "anchor_end": anchor_end})
    return out


def wav_path(work: Path, req: dict[str, Any], variant: int, text: str) -> str:
    tts_id = f"{_h(req['req_id'])}_v{variant}_{_h(text, n=8)}"
    return str(work / "wavs" / tts_id[:2] / f"{tts_id}.wav")


def slot_room(conv: dict[str, Any], req: dict[str, Any], video_s: float, margin: float) -> float:
    """Seconds available to a request before it would collide with a neighbour or leave the video (approximate:
    the neighbours are taken at their nominal times)."""
    reqs = requests_of(conv)
    k = next(i for i, r in enumerate(reqs) if r["req_id"] == req["req_id"])
    t = req["time_s"]
    if req["anchor_end"]:
        lo = float((conv.get("meta") or {}).get("clip_start_s") or 0.0) if k == 0 else reqs[k - 1]["time_s"] + margin
        return t - lo
    hi = min([video_s or 1e9] + [r["time_s"] - margin for r in reqs[k + 1:k + 2]])
    return hi - t


def gate_reasons(duration: float, text: str, transcript: str | None, st: dict[str, Any]) -> list[str]:
    """Pre-mix checks of one synthesized request."""
    g, reasons = st["gates"], []
    if duration < g["min_request_s"]:
        reasons.append("tts_missing_or_short")
    elif duration / max(1, tts.count_words(text)) > g["max_s_per_word"]:
        reasons.append("tts_duration_outlier")
    if duration >= g["min_request_s"] and st["asr"]["enabled"]:
        if transcript is None:
            reasons.append("asr_missing")
        elif tts.wer(text, transcript) > g["max_wer"]:
            reasons.append("asr_wer")
    return reasons


def fallback_text(req: dict[str, Any], duration: float, room: float, st: dict[str, Any]) -> str | None:
    """Second wording for a failed request: the first fallback predicted to fit its slot, else the shortest."""
    cands = req["texts"][1:]
    if not cands:
        return None
    rate = duration / max(1, tts.count_words(req["texts"][0])) if duration >= st["gates"]["min_request_s"] else 0.33
    fit = [c for c in cands if rate * tts.count_words(c) <= room - st["gates"]["fit_margin_s"]]
    pick = fit[0] if fit else min(cands, key=tts.count_words)
    return pick[:1].upper() + pick[1:]


class Plan:
    """Conversations, requests, voices and transcripts of one run; computes wordings and their wav paths."""

    def __init__(self, convs: list[dict[str, Any]], work: Path, st: dict[str, Any]) -> None:
        self.convs, self.work, self.st = convs, work, st
        self.by_conv = {c["conv_id"]: c for c in convs}
        self.requests = [r for c in convs for r in requests_of(c)]
        self.transcripts = {wav: r["asr"] for wav, r in V.cached_results(work, "asr", "wav").items()}
        self._durations: dict[str, float] = {}

    def duration(self, wav: str) -> float:
        if wav not in self._durations:
            self._durations[wav] = media.wav_info(wav)[0] if os.path.isfile(wav) else 0.0
        return self._durations[wav]

    def video_seconds(self, conv: dict[str, Any]) -> float:
        return float((conv.get("meta") or {}).get("duration_s") or 0.0)

    def variants(self, req: dict[str, Any]) -> list[tuple[int, str, str]]:
        """[(variant, text, wav)]: the first wording, plus the fallback once the first one failed its checks."""
        conv = self.by_conv[req["conv_id"]]
        text0 = req["texts"][0]
        wav0 = wav_path(self.work, req, 0, text0)
        out = [(0, text0, wav0)]
        if req["audio_only"] or not os.path.isfile(wav0):
            return out
        dur = self.duration(wav0)
        reasons = gate_reasons(dur, text0, self.transcripts.get(wav0), self.st)
        room = slot_room(conv, req, self.video_seconds(conv), self.st["placement"]["margin_s"])
        if dur >= self.st["gates"]["min_request_s"] and dur > room:
            reasons.append("no_fit")
        if reasons == ["asr_missing"] or not reasons:
            return out  # passed, or waiting for its transcript
        text1 = fallback_text(req, dur, room, self.st)
        if text1:
            out.append((1, text1, wav_path(self.work, req, 1, text1)))
        return out

    def due(self) -> list[tuple[dict[str, Any], int, str, str]]:
        """Wordings whose wav is still missing."""
        return [(req, v, text, wav) for req in self.requests for v, text, wav in self.variants(req)
                if not os.path.isfile(wav)]


# ================================================================================================================
# Voices
# ================================================================================================================

def _in_shard(key: str, num_shards: int, shard: int) -> bool:
    if num_shards <= 1:
        return True
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % num_shards == shard


def _labels(path: str) -> dict[str, dict[str, Any]]:
    """Manual reference labels: JSONL/JSON rows {key|bank_wav, gender, language}."""
    if not path:
        return {}
    rows = list(io.read_jsonl(path)) if path.endswith(".jsonl") else json.load(open(path))
    rows = rows.get("labels", rows) if isinstance(rows, dict) else rows
    out = {}
    for row in rows:
        for key in (row.get("key"), row.get("bank_wav"), os.path.basename(str(row.get("bank_wav") or ""))):
            if key:
                out[str(key)] = {"gender": row.get("reference_gender") or row.get("gender"),
                                 "language": row.get("reference_language") or row.get("language")}
    return out


def load_voice_bank(st: dict[str, Any], tcfg: dict[str, Any]) -> list[dict[str, Any]]:
    path = tcfg["voice_bank"] or str(paths.workspace() / "data" / "voice_bank" / "voice_bank.json")
    return tts.load_bank(path, _labels(st["voices"]["reference_labels"]), st["voices"]["male_f0_max_hz"],
                         st["voices"]["female_f0_min_hz"])


def voice_groups(convs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for conv in convs:
        if requests_of(conv):
            groups[voice_key(conv)].append(conv)
    return groups


def same_speaker(convs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A recording of the asking speaker: an explicit speaker reference of the source or of a question (e.g. the
    camera wearer's own voice in Ego4D conversations), or the wearer's original question audio."""
    for conv in convs:
        cands = [(conv.get("meta") or {}).get("speaker_reference_audio")]
        for turn in conv["turns"]:
            meta = turn.get("meta") or {}
            cands.append(meta.get("speaker_reference_audio_path"))
            if meta.get("is_wearer") is True:
                cands.append(meta.get("original_query_audio_path") or meta.get("query_audio_path"))
        for path in cands:
            if path and os.path.isfile(path):
                return {"bank_wav": path, "provenance": "same_speaker", "reference_gender": tts.UNKNOWN,
                        "reference_language": tts.UNKNOWN}
    return None


def wearer_voices() -> dict[str, str]:
    """Camera-wearer voice per Ego4D video cut by step 1 (`wearer_refs.jsonl`), keyed by the first 8 uid characters."""
    path = paths.workspace() / "data" / "step1_annotation" / "wearer_refs.jsonl"
    if not path.is_file():
        return {}
    return {str(r["video_uid"])[:8]: r["wav"] for r in io.read_jsonl(path) if os.path.isfile(r["wav"])}


def own_voice(convs: list[dict[str, Any]], voices: dict[str, str]) -> dict[str, Any] | None:
    """The camera wearer's own voice for conversations on an Ego4D video (Ego4D and paralinguistic scenes)."""
    for conv in convs:
        meta = conv.get("meta") or {}
        uid = str(meta.get("scene_video_uid") or "")
        if not uid and str(conv.get("source_id") or "").startswith("ego4d:"):
            uid = str(conv["source_id"]).split(":", 1)[1]
        wav = voices.get(uid[:8]) if uid else None
        if wav:
            return {"bank_wav": wav, "provenance": "own_video_wearer", "reference_gender": tts.UNKNOWN,
                    "reference_language": tts.UNKNOWN}
    return None


def video_keys(convs: list[dict[str, Any]]) -> list[str]:
    keys = []
    for conv in convs:
        meta = conv.get("meta") or {}
        keys += [conv["source_id"], meta.get("video_path") or "", meta.get("take_uid") or ""]
    return [k for k in keys if k]


def meta_gender(convs: list[dict[str, Any]]) -> str:
    for conv in convs:
        meta = conv.get("meta") or {}
        for key in ("visual_gender", "wearer_gender", "perceived_gender"):
            gender = tts.normalize_gender(meta.get(key))
            if gender != tts.UNKNOWN:
                return gender
    return tts.UNKNOWN


def needs_vlm(key: str, convs: list[dict[str, Any]], bank: list[dict[str, Any]],
              voices: dict[str, str] | None = None) -> bool:
    return (not key.startswith("dialogue:") and same_speaker(convs) is None and own_voice(convs, voices or {}) is None
            and not tts.same_video_references(bank, video_keys(convs)) and meta_gender(convs) == tts.UNKNOWN)


def sample_times(times: Iterable[float], count: int) -> list[float]:
    """Evenly spread question times (unique, rounded to 0.01 s) for the gender frames."""
    times = sorted({round(max(0.0, float(t)), 2) for t in times})
    if not times:
        return [0.0]
    if len(times) <= count:
        return times
    if count <= 1:
        return [times[len(times) // 2]]
    step = (len(times) - 1) / float(count - 1)
    return [times[round(i * step)] for i in range(count)]


def run_gender(cfg: dict[str, Any], st: dict[str, Any], tcfg: dict[str, Any], convs: list[dict[str, Any]],
               work: Path, shard: int, num_shards: int, dry_run: bool, client: Any = None) -> None:
    spec = st["visual_gender"]
    if not spec["enabled"]:
        return
    try:
        bank = load_voice_bank(st, tcfg)
    except FileNotFoundError as error:
        if not dry_run:
            raise
        print(f"[gender] voice bank missing ({error}); run --stage bank first", flush=True)
        return
    done = V.cached_results(work, "visual_gender", "voice_key")
    groups = voice_groups(convs)
    wearers = wearer_voices() if st["voices"]["own_video_voice"] else {}
    todo = [k for k in sorted(groups) if _in_shard(k, num_shards, shard) and k not in done
            and needs_vlm(k, groups[k], bank, wearers)]
    print(f"[gender] {len(groups)} voice keys, {len(todo)} to label in this shard", flush=True)
    if dry_run or not todo:
        return
    if client is None:
        from omnistream import llm
        client = llm.client(cfg["llm"][spec["llm"]])

    def one(row: dict[str, Any]) -> dict[str, Any]:
        key = row["voice_key"]
        members = groups[key]
        # frames from a view that shows the speaker (a fixed camera before a head-mounted one)
        meta = min((c.get("meta") or {} for c in members), key=lambda m: m.get("view") not in ("exo", "third_person"))
        video = meta.get("gender_video_path") or meta.get("video_path") or ""
        times = sample_times((t["question_time_s"] for c in members for t in c["turns"]), spec["frames"])
        frames = []
        for t in times:
            jpg = str(work / "frames" / _h(key, n=2) / f"{_h(key, f'{t:.2f}')}.jpg")
            if video and media.extract_frame(video, t, jpg, spec["frame_width"]):
                frames.append(jpg)
        context = {"video_key": key, "source": meta.get("dataset"), "video_path": video, "row_count":
                   sum(len(requests_of(c)) for c in members),
                   "example_ids": [t.get("qa_id") for c in members for t in c["turns"]][:5]}
        label = tts.label_visual_gender(client, frames, context, spec["max_tokens"]) if frames else \
            {"visual_gender": tts.UNKNOWN, "confidence": 0.0, "reason": "no frames", "raw": ""}
        return {"voice_key": key, **label, "frames": frames, "label_source": f"vlm:{getattr(client, 'model', '')}"}

    # endpoint failures are not recorded and are retried by the next run
    V.resumable_results([{"voice_key": k} for k in todo], "voice_key", work, "visual_gender", one, shard,
                        num_shards, spec["workers"])


def run_voices(st: dict[str, Any], tcfg: dict[str, Any], convs: list[dict[str, Any]], work: Path,
               dry_run: bool) -> dict[str, dict[str, Any]]:
    """Assign one voice per voice key; writes voices.jsonl."""
    try:
        bank = load_voice_bank(st, tcfg)
    except FileNotFoundError as error:
        if not dry_run:
            raise
        print(f"[voices] voice bank missing ({error}); run --stage bank first", flush=True)
        return {}
    labels = V.cached_results(work, "visual_gender", "voice_key")
    wearers = wearer_voices() if st["voices"]["own_video_voice"] else {}
    voices = {}
    for key, members in sorted(voice_groups(convs).items()):
        speaker = same_speaker(members)
        own = None if key.startswith("dialogue:") else own_voice(members, wearers)
        same_video = [] if key.startswith("dialogue:") else tts.same_video_references(bank, video_keys(members))
        gender, source = meta_gender(members), "dataset_meta"
        if gender == tts.UNKNOWN and key in labels:
            gender, source = tts.normalize_gender(labels[key].get("visual_gender")), labels[key].get("label_source")
        language = next((r["language"] for c in members for r in requests_of(c)), "english")
        ref, pool, policy = tts.assign_voice(bank, key, language, gender, gender != tts.UNKNOWN, same_video, speaker,
                                             own)
        voices[key] = {"voice_key": key, "voice_id": tts.voice_id(ref), "voice_wav": ref["bank_wav"], "pool": pool,
                       "policy": policy, "visual_gender": gender, "visual_gender_source": source if gender !=
                       tts.UNKNOWN else "unlabeled"}
    print(f"[voices] {len(voices)} voice keys; policies "
          f"{dict(collections.Counter(v['policy'].split('_pool')[0] for v in voices.values()))}", flush=True)
    if not dry_run:
        io.write_jsonl(work / "voices.jsonl", voices.values())
    return voices


def load_voices(work: Path) -> dict[str, dict[str, Any]]:
    path = work / "voices.jsonl"
    if not path.exists():
        raise RuntimeError("voices.jsonl is missing; run --stage voices first")
    return {v["voice_key"]: v for v in io.read_jsonl(path)}


# ================================================================================================================
# Synthesis and transcription
# ================================================================================================================

def run_tts(st: dict[str, Any], tcfg: dict[str, Any], plan: Plan, voices: dict[str, dict[str, Any]], work: Path,
            shard: int, num_shards: int, dry_run: bool, synthesizer: Any = None) -> None:
    rows = []
    for req, variant, text, wav in plan.due():
        conv = plan.by_conv[req["conv_id"]]
        rows.append({"req_id": req["req_id"], "variant": variant, "text": text, "wav": wav,
                     "language": req["language"], "voice_key": voice_key(conv),
                     "voice_wav": voices[voice_key(conv)]["voice_wav"], "audio_only": req["audio_only"]})
    mine = tts.balanced_shards(rows, num_shards, "voice_key")[shard] if rows else []
    mine.sort(key=lambda r: (r["voice_key"], r["req_id"], r["variant"]))
    print(f"[tts] {len(rows)} wordings to synthesize, {len(mine)} in this shard", flush=True)
    if dry_run or not mine:
        return
    if synthesizer is None:
        synthesizer = tts.Synthesizer(tcfg["model"], tcfg["device"])
    syn = st["synthesis"]
    reports = []
    for audio_only in (False, True):
        group = [r for r in mine if r["audio_only"] == audio_only]
        limit = syn["max_new_tokens_audio_only"] if audio_only else syn["max_new_tokens"]
        for batch_size in (syn["batch_size"], syn["retry_batch_size"]):  # main pass, then a retry pass
            todo = [r for r in group if not os.path.isfile(r["wav"])]
            if todo:
                reports += synthesizer.synthesize(todo, batch_size=batch_size, max_new_tokens=limit)
    out = work / f"tts_reports{V.shard_tag(shard, num_shards)}.jsonl"
    with open(out, "a", encoding="utf-8") as handle:
        for rep in reports:
            handle.write(json.dumps(rep, ensure_ascii=False) + "\n")


def run_asr(st: dict[str, Any], plan: Plan, voices: dict[str, dict[str, Any]], work: Path, shard: int,
            num_shards: int, dry_run: bool, transcriber: Any = None) -> None:
    if not st["asr"]["enabled"]:
        return
    rows = [{"wav": wav, "voice_key": voice_key(plan.by_conv[req["conv_id"]])}
            for req in plan.requests if not req["audio_only"] for _, _, wav in plan.variants(req)
            if os.path.isfile(wav) and wav not in plan.transcripts]
    mine = tts.balanced_shards(rows, num_shards, "voice_key")[shard] if rows else []
    print(f"[asr] {len(rows)} wavs without transcript, {len(mine)} in this shard", flush=True)
    if dry_run or not mine:
        return
    if transcriber is None:
        if not st["asr"]["model"]:
            raise RuntimeError("set step5.asr.model (Qwen3-Omni-30B-A3B-Instruct) or step5.asr.enabled: false")
        transcriber = tts.Transcriber(st["asr"]["model"])
    out = work / f"asr{V.shard_tag(shard, num_shards)}.jsonl"
    size = st["asr"]["batch_size"]
    for start in range(0, len(mine), size):
        chunk = mine[start:start + size]
        texts = transcriber.transcribe([r["wav"] for r in chunk], size, st["asr"]["max_new_tokens"])
        with open(out, "a", encoding="utf-8") as handle:
            for r, text in zip(chunk, texts):
                handle.write(json.dumps({"wav": r["wav"], "asr": text}, ensure_ascii=False) + "\n")
                plan.transcripts[r["wav"]] = text


# ================================================================================================================
# Mixing
# ================================================================================================================

def place(plan: Plan, conv: dict[str, Any], video_s: float) -> tuple[list[dict[str, Any]], int, str]:
    """Choose a passing wording per request and place it; returns (placed requests, kept turns, cut reason).

    A request starts at its time (or ends there when anchored at the end), at least `margin_s` after the previous
    request and inside the video; the first turn with a request that cannot be placed cuts the conversation.
    """
    st, margin = plan.st, plan.st["placement"]["margin_s"]
    clip_start = float((conv.get("meta") or {}).get("clip_start_s") or 0.0)
    by_turn: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for req in requests_of(conv):
        by_turn[req["turn"]].append(req)
    placed: list[dict[str, Any]] = []
    prev_end = None
    for j in range(len(conv["turns"])):
        for req in by_turn.get(j, []):
            reasons_all = []
            for variant, text, wav in plan.variants(req):
                dur = plan.duration(wav)
                reasons = gate_reasons(dur, text, plan.transcripts.get(wav), st)
                start = req["time_s"] - dur if req["anchor_end"] else req["time_s"]
                lo = (clip_start if req["anchor_end"] else 0.0) if prev_end is None else prev_end + margin
                if not reasons and start < lo - 1e-6:
                    reasons.append("overlaps_previous_request" if prev_end is not None else "starts_before_clip")
                if not reasons and start + dur > video_s + 0.05:
                    reasons.append("exceeds_video")
                if not reasons:
                    placed.append({"turn": j, "kind": req["kind"], "variant": variant, "text": text, "wav": wav,
                                   "start_s": round(start, 3), "end_s": round(start + dur, 3),
                                   "duration_s": round(dur, 3),
                                   "wer": None if wav not in plan.transcripts else round(
                                       tts.wer(text, plan.transcripts[wav]), 3)})
                    prev_end = start + dur
                    break
                reasons_all.append(reasons[0])
            else:
                return [p for p in placed if p["turn"] < j], j, reasons_all[-1] if reasons_all else "no_synthesis"
    return placed, len(conv["turns"]), ""


def calibrate(placed: list[dict[str, Any]], background: str | None, st: dict[str, Any]) -> None:
    """Per-request volume: speech level `target_offset_db` over the scene level around the request."""
    c = st["calibration"]
    scene: dict[int, Any] = {}
    if background:
        if c["samples_per_video"] > 0:  # one scene level per video: median of evenly spread windows
            spread = sorted(placed, key=lambda p: p["start_s"])
            if len(spread) > c["samples_per_video"]:
                step = (len(spread) - 1) / float(max(1, c["samples_per_video"] - 1))
                spread = [spread[round(i * step)] for i in range(c["samples_per_video"])]
            levels = sorted(x for x in (media.scene_level_dbfs(background, p["start_s"], c["window_s"],
                                                               c["sample_rate"], c["min_active_ratio"])[0]
                                        for p in spread) if x is not None)
            level = levels[len(levels) // 2] if levels else None
            scene = {p["turn"]: level for p in placed}
        else:
            scene = {p["turn"]: media.scene_level_dbfs(background, p["start_s"], c["window_s"], c["sample_rate"],
                                                       c["min_active_ratio"])[0] for p in placed}
    for p in placed:
        try:
            samples, rate = media.read_wav(p["wav"])
            speech = media.active_rms_dbfs(samples, rate)[0]
        except (OSError, EOFError, ValueError):
            speech = None
        volume, status, gain = media.request_volume(scene.get(p["turn"]), speech, c["target_offset_db"],
                                                    c["gain_db_bounds"], c["volume_bounds"], c["default_volume"])
        p.update({"volume": round(volume, 6), "calibration": status, "scene_dbfs": scene.get(p["turn"]),
                  "speech_dbfs": speech, "gain_db": None if gain is None else round(gain, 2),
                  "applied_gain_db": round(20.0 * math.log10(volume), 2)})


def media_span(turns: list[dict[str, Any]], placed: list[dict[str, Any]], meta: dict[str, Any], video_s: float,
               p: dict[str, Any]) -> tuple[float, float]:
    """Source span of the rendered media: every turn's context window (`context_s` before the question, reaching back
    to its evidence start up to `max_context_s`) through the last request / decision moment + `tail_s`."""
    starts = [r["start_s"] - p["context_s"] for r in placed]
    ends = [r["end_s"] for r in placed]
    for t in turns:
        q = float(t["question_time_s"])
        evidence = t.get("evidence") if isinstance(t.get("evidence"), (list, tuple)) and t.get("evidence") else [q]
        starts.append(max(q - p["max_context_s"], min(q - p["context_s"], float(evidence[0]))))
        window = t.get("answer_window") or [q, q]
        ends.append(max(q, float(window[0]) if t.get("mode") == "proactive" else q))
    start = max(0.0, min(starts))
    if meta.get("clip_start_s") is not None:
        start = min(start, float(meta["clip_start_s"]))
    return start, min(video_s, max(ends) + p["tail_s"])


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")[:150] or "conv"


def mix_video(plan: Plan, conv: dict[str, Any]) -> dict[str, Any]:
    st, meta = plan.st, conv.get("meta") or {}
    result: dict[str, Any] = {"conv_id": conv["conv_id"], "requests": [], "kept_turns": 0}
    video = meta.get("video_path") or ""
    if not video or not os.path.isfile(video):
        return {**result, "status": "dropped", "reason": "missing_video"}
    info = media.probe(video)
    video_s = info["duration_s"] or float(meta.get("duration_s") or 0.0)
    conv = {**conv, "meta": {**meta, "duration_s": video_s}}
    background = meta.get("audio_path") if meta.get("audio_path") and os.path.isfile(meta["audio_path"]) else \
        (video if info["has_audio"] else None)
    placed, kept, reason = place(plan, conv, video_s)
    out = str(plan.work / "media" / _safe(str(meta.get("dataset") or "video")) / f"{_safe(conv['conv_id'])}.mp4")
    while True:
        if kept == 0:
            return {**result, "status": "dropped", "reason": reason}
        calibrate(placed, background, st)
        span_start, span_end = media_span(conv["turns"][:kept], placed, meta, video_s, st["placement"])
        err = media.render_mix(video, background, [(p["wav"], p["start_s"], p["duration_s"], p["volume"])
                                                   for p in placed], span_start, span_end, out, mix=st["mixing"],
                               **st["render"])
        if err:
            return {**result, "status": "dropped", "reason": "render_failed", "error": err}

        def background_db() -> float | None:
            samples = media.extract_audio(background, span_start, span_end - span_start, 48000) if background else []
            return media.rms_db(samples) if samples else None

        margins = media.audibility_margins(out, [(p["start_s"] - span_start, p["end_s"] - span_start)
                                                 for p in placed], background_db)
        low = [k for k, m in enumerate(margins) if m < st["gates"]["audible_min_db"]]
        for p, m in zip(placed, margins):
            p["audible_margin_db"] = m
        if not low:
            break
        kept, reason = placed[low[0]]["turn"], "request_not_audible"
        placed = [p for p in placed if p["turn"] < kept]
    status = "ok" if kept == len(conv["turns"]) else "truncated"
    return {**result, "status": status, "reason": reason, "kept_turns": kept, "requests": placed,
            "mixed_media": out, "mixed_media_start_s": round(span_start, 3), "mixed_media_end_s": round(span_end, 3)}


def mix_audio_only(plan: Plan, conv: dict[str, Any]) -> dict[str, Any]:
    a = plan.st["audio_only"]
    result: dict[str, Any] = {"conv_id": conv["conv_id"], "requests": [], "kept_turns": 0}
    ambient = (conv.get("meta") or {}).get("ambient") or {}
    placed = []
    for req in requests_of(conv):
        _, text, wav = plan.variants(req)[0]
        duration, rms = media.wav_info(wav) if os.path.isfile(wav) else (0.0, 0.0)
        rate = tts.count_words(text) / duration if duration else 0.0
        why = ("missing_wav" if duration <= 0 else "duration" if not a["min_s"] <= duration <= a["max_s"] else
               "silent" if rms <= a["min_rms"] else
               "speaking_rate" if not a["min_words_per_s"] <= rate <= a["max_words_per_s"] else "")
        if not why and ambient and int(ambient.get("turn", -1)) == req["turn"] and ambient.get("wav"):
            from data_gen.sources.audio_only import mix_ambient

            mixed = str(plan.work / "wavs_ambient" / f"{Path(wav).stem}_amb.wav")
            mix = {"lead_s": a["ambient_lead_s"], "tail_s": a["ambient_tail_s"],
                   "relative_rms": a["ambient_relative_rms"], **(ambient.get("mix") or {})}
            try:
                os.makedirs(os.path.dirname(mixed), exist_ok=True)
                duration = mix_ambient(wav, ambient["wav"], mixed, mix["lead_s"], mix["tail_s"], mix["relative_rms"])
                wav = mixed
                why = "ambient_duration" if duration > a["max_s"] else ""
            except (OSError, ValueError, RuntimeError):
                why = "ambient_unreadable"
        if why:
            return {**result, "status": "dropped", "reason": why}
        placed.append({"turn": req["turn"], "variant": 0, "text": text, "wav": wav, "duration_s": round(duration, 3)})
    return {**result, "status": "ok", "reason": "", "kept_turns": len(conv["turns"]), "requests": placed,
            "mixed_media": None}


def run_mix(st: dict[str, Any], plan: Plan, voices: dict[str, dict[str, Any]], work: Path, shard: int,
            num_shards: int, dry_run: bool) -> None:
    done = V.cached_results(work, "mix", "conv_id")
    convs = plan.convs[shard::num_shards] if num_shards > 1 else plan.convs
    todo = [c for c in convs if c["conv_id"] not in done]
    print(f"[mix] {len(convs)} conversations in this shard, {len(todo)} to mix", flush=True)
    if dry_run:
        return

    def one(row: dict[str, Any]) -> dict[str, Any]:
        conv = plan.by_conv[row["conv_id"]]
        try:
            res = mix_audio_only(plan, conv) if conv.get("kind") == "audio_only" else mix_video(plan, conv)
        except Exception as error:  # noqa: BLE001 - one bad source must not stop the shard
            res = {"conv_id": conv["conv_id"], "status": "dropped", "reason": f"error:{error!r}"[:300],
                   "requests": [], "kept_turns": 0}
        voice = voices.get(voice_key(conv)) if requests_of(conv) else None
        return {**res, "voice_id": voice["voice_id"] if voice else None}

    V.resumable_results([{"conv_id": c["conv_id"]} for c in todo], "conv_id", work, "mix", one, shard, num_shards,
                        st["workers"])


def finalize(convs: list[dict[str, Any]], work: Path, mix_params: dict[str, Any] | None = None) -> dict[str, Any]:
    results = V.cached_results(work, "mix", "conv_id")
    out, stats = [], collections.Counter()
    for conv in convs:
        res = results.get(conv["conv_id"])
        if res is None:
            stats["not_mixed"] += 1
            continue
        stats[res["status"] if res["status"] != "dropped" else f"dropped:{res.get('reason')}"] += 1
        if res["status"] == "dropped":
            continue
        conv = {**conv, "turns": [dict(t) for t in conv["turns"][:res["kept_turns"]]]}
        conv["voice_id"] = res.get("voice_id")
        conv["mixed_media"] = res.get("mixed_media")
        if res.get("mixed_media"):
            conv["mixed_media_start_s"] = res["mixed_media_start_s"]  # source time of media t = 0
            conv["mix_params"] = mix_params
        for p in res["requests"]:
            turn = conv["turns"][p["turn"]]
            if p.get("kind") == "context":
                turn.setdefault("context_mix", []).append({"text": p["text"], "tts_wav": p["wav"],
                                                           "start_s": p["start_s"], "end_s": p["end_s"],
                                                           "volume": p.get("volume")})
                continue
            turn["tts_wav"] = p["wav"]
            turn["gain_db"] = p.get("applied_gain_db")
            if "start_s" in p:
                turn["mix"] = {"start_s": p["start_s"], "end_s": p["end_s"], "volume": p.get("volume")}
            turn["spoken_text"] = p["text"]
            turn["speech"] = {k: p.get(k) for k in ("variant", "duration_s", "wer", "calibration", "scene_dbfs",
                                                    "speech_dbfs", "gain_db", "volume", "audible_margin_db") if k in p}
        out.append(conv)
    io.write_jsonl(work / "conversations.jsonl", out)
    report = {"conversations_in": len(convs), "conversations_out": len(out),
              "turns_out": sum(len(c["turns"]) for c in out), "status": dict(stats)}
    (work / "conversations.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return report


def run_bank(st: dict[str, Any], tcfg: dict[str, Any], dry_run: bool) -> None:
    """Build the voice bank: cut the listed reference clips (`voice_bank.sources`), or select `count` voices from
    `voice_bank.candidates` (skipped when the configured bank already exists)."""
    spec = st["voice_bank"]
    target = tcfg["voice_bank"] or str(paths.workspace() / "data" / "voice_bank" / "voice_bank.json")
    if spec["sources"]:
        out = tts.cut_voice_bank(spec["sources"], spec["video_dirs"], str(paths.data_dir("voice_bank")), dry_run)
        if out and os.path.realpath(out) != os.path.realpath(target):
            print(f"[bank] wrote {out}; point tts.voice_bank at it", flush=True)
        return
    if os.path.isfile(target) or not spec["candidates"]:
        print(f"[bank] using {target}" if os.path.isfile(target) else "[bank] no candidates configured", flush=True)
        return
    src = spec["candidates"]
    cands = list(io.read_jsonl(src)) if src.endswith(".jsonl") else \
        [{"wav": p} for p in sorted(glob.glob(os.path.join(src, "*.wav")))]
    print(f"[bank] {len(cands)} candidate recordings -> {spec['count']} voices (+ {len(spec['extra'])} banks)",
          flush=True)
    if dry_run:
        return
    out = tts.build_bank(cands, str(paths.data_dir("voice_bank")), spec["count"], spec["extra"])
    if os.path.realpath(out) != os.path.realpath(target):
        print(f"[bank] wrote {out}; point tts.voice_bank at it", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "bank", "gender", "voices", "tts", "asr", "mix", "finalize"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N conversations")
    ap.add_argument("--dry_run", action="store_true", help="print counts; no models, no media, no outputs")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.num_shards:
        ap.error("--shard must be in [0, --num_shards)")
    cfg = config_lib.load(a.config)
    st, tcfg = settings(cfg)
    work = paths.data_dir(STEP)
    stages = ["bank", "gender", "voices", "tts", "asr", "tts", "asr", "mix", "finalize"] if a.stage == "all" \
        else [a.stage]
    # The bank stage needs no conversations, so it can run before step 4 has written them.
    convs = list(io.read_jsonl(paths.workspace() / "data" / st["input"])) if stages != ["bank"] else []
    convs = convs[: a.limit] if a.limit else convs
    for stage in stages:
        if stage == "bank":
            run_bank(st, tcfg, a.dry_run)
        elif stage == "gender":
            run_gender(cfg, st, tcfg, convs, work, a.shard, a.num_shards, a.dry_run)
        elif stage == "voices":
            if a.stage == "all" and a.num_shards > 1:
                print("[voices] run --stage voices once after every gender shard finished", flush=True)
                return
            run_voices(st, tcfg, convs, work, a.dry_run)
        elif stage in ("tts", "asr", "mix"):
            if a.dry_run and not (work / "voices.jsonl").exists():
                print(f"[{stage}] needs voices.jsonl", flush=True)
                continue
            plan, voices = Plan(convs, work, st), load_voices(work)
            {"tts": lambda: run_tts(st, tcfg, plan, voices, work, a.shard, a.num_shards, a.dry_run),
             "asr": lambda: run_asr(st, plan, voices, work, a.shard, a.num_shards, a.dry_run),
             "mix": lambda: run_mix(st, plan, voices, work, a.shard, a.num_shards, a.dry_run)}[stage]()
        elif stage == "finalize":
            if a.num_shards > 1 and a.stage == "all":
                print("[finalize] run --stage finalize once every mix shard finished", flush=True)
            elif not a.dry_run:
                finalize(convs, work, st["mixing"])


if __name__ == "__main__":
    main()
