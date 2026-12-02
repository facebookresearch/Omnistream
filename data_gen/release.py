#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Annotation-only release of OmniStream-Instruct and the rebuild of its media from the public datasets.

    python -m data_gen.release write   --config configs/data/omnistream_instruct.yaml [--out DIR]
    python -m data_gen.release rebuild --config configs/data/omnistream_instruct.yaml --annotations DIR [--stage all]

`write` takes the conversations of the finished pipeline (step 6, cut to the turns the export kept, plus the held-out
conversations behind OmniStream-Bench) and writes to DIR:
  * `omnistream_instruct.jsonl`: text, times, labels and references, no media. Every path becomes a reference:
    `@<dataset>.<key>/<path>` is a file under the folder that `sources.<dataset>.<key>` names in the data config,
    `@workspace/<path>` a file the rebuild writes again. Synthesized speech and mixed media are dropped; each
    conversation keeps the wording, time and duration of its spoken requests and its voice (`voice_ref`): the camera
    wearer's voice of an Ego4D video (`own_video`), a bank voice (`bank`, cut list
    `data_gen/splits/voice_bank_sources.jsonl`) or an interval of an Ego4D video (`same_speaker`). Ambient sounds keep
    their Clotho file name, paralinguistic items their design and scene.
  * `wearer_voices.jsonl`: the interval each camera-wearer voice is cut from (Ego4D video uid, start, end).

`rebuild` regenerates the media from the public datasets and exports the result, stage by stage:
  prepare   voices, paralinguistic clips (CosyVoice), Clotho clips and the step-5 inputs
  tts       Qwen3-TTS takes of every spoken request with its recorded wording and voice (GPU; --shard/--num_shards)
  asr       transcripts of the takes when step5.asr is enabled (GPU; sharded)
  mix       each request keeps its first take that passes the checks (duration within `release.max_stretch` of the
            recorded duration, the step-5 WER gate), time-scaled to the recorded duration; step 5 mixes it into the
            scene at its recorded time (CPU; sharded)
  finalize  the rebuilt conversations, `data/rebuild/conversations.jsonl`
  export    render + assemble as `data_gen/export.py` does (sharded render); the decontamination ran before the release
`--stage all` runs every stage in one process, with `release.attempts` rounds of tts + asr. The export writes
`data/export/`, so the rebuild runs in a workspace of its own.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Iterable

from data_gen import export, tts
from data_gen import step5_speech_mixing as step5
from data_gen import verify as V
from data_gen.sources import Context, merged, paralinguistic, run_ffmpeg
from omnistream import config as config_lib
from omnistream import io, media, paths

ANNOTATIONS = "omnistream_instruct.jsonl"
WEARER_VOICES = "wearer_voices.jsonl"
SCHEMA = "omnistream_instruct_annotations/v1"
DATA_KEYS = ("video_dir", "root", "media_dir", "annotations", "clips_dir", "clotho_dir")
REFERENCE = re.compile(r"^@(workspace|[\w-]+\.(?:" + "|".join(DATA_KEYS) + r"))/")
DROPPED = ("tts_wav", "mixed_media", "mixed_media_start_s")  # generated media; the rebuild writes them again
STAGES = ("prepare", "tts", "asr", "mix", "finalize", "export")
DEFAULTS = {
    "attempts": 3,       # TTS takes per spoken request; when none passes, the one closest to the recorded duration
    "max_stretch": 0.2,  # largest relative change of duration a take may need to fit its recorded duration
}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """`release:` merged over DEFAULTS (unknown keys raise)."""
    return merged(DEFAULTS, cfg.get("release"), "release")


# ================================================================================================================
# Path references
# ================================================================================================================

def data_roots(cfg: dict[str, Any]) -> list[tuple[str, str, Path]]:
    """(dataset, config key, folder) for every data folder named in `sources:`."""
    out = []
    for dataset, section in (cfg.get("sources") or {}).items():
        for key in DATA_KEYS:
            value = (section or {}).get(key)
            if value and not any(ch in str(value) for ch in "*?"):
                out.append((dataset, key, Path(value).resolve()))
    return out


def encode_path(value: str, roots: list[tuple[str, str, Path]], workspace: Path) -> str:
    """An absolute path as `@<dataset>.<key>/<relative path>` (deepest matching folder) or `@workspace/<path>`."""
    path = Path(value).resolve()
    best = None
    for dataset, key, base in roots:
        try:
            rel = path.relative_to(base)
        except ValueError:
            continue
        if best is None or len(base.parts) > len(best[2].parts):
            best = (dataset, key, base, rel)
    if best is not None:
        return f"@{best[0]}.{best[1]}/{best[3].as_posix()}"
    try:
        return f"@workspace/{path.relative_to(workspace.resolve()).as_posix()}"
    except ValueError as error:
        raise ValueError(f"{value} is under no data folder of the config and not in the workspace") from error


def decode_path(value: str, cfg: dict[str, Any], workspace: Path) -> str:
    """The path a reference names under this config's data folders and this workspace."""
    head, _, rel = value[1:].partition("/")
    if head == "workspace":
        return str(workspace / rel)
    dataset, _, key = head.partition(".")
    base = ((cfg.get("sources") or {}).get(dataset) or {}).get(key)
    if not base:
        raise KeyError(f"{value}: set sources.{dataset}.{key} in the data config")
    return str(Path(base) / rel)


def map_strings(obj: Any, fn) -> Any:
    if isinstance(obj, dict):
        return {k: map_strings(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [map_strings(v, fn) for v in obj]
    return fn(obj) if isinstance(obj, str) else obj


def strip_media(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_media(v) for k, v in obj.items() if k not in DROPPED}
    if isinstance(obj, list):
        return [strip_media(v) for v in obj]
    return obj


# ================================================================================================================
# write
# ================================================================================================================

def voice_indexes(workspace: Path) -> dict[str, dict[str, Any]]:
    """Real path of every voice wav the pipeline used -> its public description."""
    index: dict[str, dict[str, Any]] = {}
    own = workspace / "data" / "step1_annotation" / "wearer_refs.jsonl"
    for row in io.read_jsonl(own) if own.is_file() else []:
        index[os.path.realpath(row["wav"])] = {"kind": "own_video", "video_uid": row["video_uid"]}
    bank = workspace / "data" / "voice_bank" / "voice_bank.json"
    if bank.is_file():
        for ref in json.loads(bank.read_text(encoding="utf-8")).get("references") or []:
            index[os.path.realpath(ref["bank_wav"])] = {"kind": "bank", "bank_rank": int(ref["bank_rank"])}
    avd = workspace / "data" / "step1_annotation" / "avd"
    for path in sorted(avd.glob("requests*.jsonl")) if avd.is_dir() else []:
        for row in io.read_jsonl(path):
            vu = row.get("video_uid")
            if row.get("speaker_reference_audio_path") and row.get("speaker_reference_interval_s"):
                start, end = row["speaker_reference_interval_s"][:2]
                index[os.path.realpath(row["speaker_reference_audio_path"])] = {
                    "kind": "same_speaker", "video_uid": vu, "start_s": float(start), "end_s": float(end)}
            if row.get("query_audio_path") and row.get("absolute_start_s") is not None:
                index[os.path.realpath(row["query_audio_path"])] = {
                    "kind": "same_speaker", "video_uid": vu, "start_s": float(row["absolute_start_s"]),
                    "end_s": float(row["absolute_end_s"])}
    return index


def audio_only_ambient_index(workspace: Path) -> dict[str, str]:
    """Real path of every ambient-bank wav -> its Clotho file name."""
    path = workspace / "data" / "step2_qa" / "audio_only" / "ambient" / "ambient_bank.jsonl"
    return {os.path.realpath(r["wav"]): r["source_file"] for r in io.read_jsonl(path)} if path.is_file() else {}


def paralinguistic_context(cfg: dict[str, Any]) -> Context:
    return Context(cfg, paralinguistic.DATASET, paths.data_dir("step2_qa") / paralinguistic.DATASET)


def released_conversations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Step-6 conversations cut to the turns the export kept, plus the held-out conversations (OmniStream-Bench)."""
    opts = export.settings(cfg)
    convs = [c for c in V.workspace_rows(opts["inputs"]["conversations"]) if c.get("conv_id") and c.get("turns")]
    collection = paths.workspace() / "data" / "export" / "omnistream_instruct.jsonl"
    if not collection.is_file():
        raise FileNotFoundError(f"{collection} is missing: run the export first")
    kept = {r["conv_id"]: len(r["turns"]) for r in io.read_jsonl(collection)}
    heldout = export.load_heldout(opts)
    out = []
    for c in convs:
        if (c.get("source") or {}).get("split", "train") != "train":
            continue
        if export.is_video(c) and export.video_keys(c) & heldout:
            out.append({**c, "release_split": "heldout"})
        elif c["conv_id"] in kept:
            out.append({**c, "turns": c["turns"][: kept[c["conv_id"]]], "release_split": "train"})
    return out


def write(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    workspace = paths.workspace()
    roots = data_roots(cfg)
    voices = {v["voice_key"]: v for v in io.read_jsonl(workspace / "data" / step5.STEP / "voices.jsonl")}
    index = voice_indexes(workspace)
    ambient = audio_only_ambient_index(workspace)
    section = (cfg.get("sources") or {}).get(paralinguistic.DATASET) or {}
    scenes = paralinguistic.scenes_by_clip(paralinguistic_context(cfg)) if section.get("scenes") else {}
    rows, kinds = [], collections.Counter()
    for conv in released_conversations(cfg):
        row = strip_media(copy.deepcopy(conv))
        key = step5.voice_key(conv)
        if key in voices:
            voice = index.get(os.path.realpath(voices[key]["voice_wav"]))
            if voice is None:
                raise ValueError(f"{conv['conv_id']}: voice {voices[key]['voice_wav']} has no public source")
            row["voice_ref"] = {**voice, "policy": voices[key]["policy"]}
            kinds[voice["kind"]] += 1
        amb = (row.get("meta") or {}).get("ambient")
        if isinstance(amb, dict) and amb.get("wav"):
            clip = ambient.get(os.path.realpath(amb.pop("wav")))
            if clip is None:
                raise ValueError(f"{conv['conv_id']}: ambient clip has no Clotho source")
            amb["clotho_file"] = clip
        item = ((conv.get("source") or {}).get("meta") or {}).get("item_id")
        if conv["source"].get("dataset") == paralinguistic.DATASET and item:
            record = paralinguistic.media_root() / "items" / f"{item}.json"
            if record.is_file():
                design = strip_media(json.loads(record.read_text(encoding="utf-8")))
                if design.get("scene_clip") in scenes:
                    design["scene_row"] = scenes[design["scene_clip"]]
                row.setdefault("meta", {})["design"] = design
        rows.append(map_strings(row, lambda s: encode_path(s, roots, workspace) if os.path.isabs(s) else s))
    out_dir.mkdir(parents=True, exist_ok=True)
    io.write_jsonl(out_dir / ANNOTATIONS, rows)
    wearer_index = workspace / "data" / "step1_annotation" / "wearer_refs.jsonl"
    wearers = [{k: r[k] for k in ("video_uid", "start_s", "end_s")} for r in io.read_jsonl(wearer_index)] \
        if wearer_index.is_file() else []
    io.write_jsonl(out_dir / WEARER_VOICES, wearers)
    report = {"schema": SCHEMA, "conversations": len(rows),
              "splits": dict(collections.Counter(r["release_split"] for r in rows)), "voices": dict(kinds),
              "wearer_voices": len(wearers)}
    (out_dir / "release_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return report


# ================================================================================================================
# rebuild: voices, paralinguistic and ambient clips, step-5 inputs
# ================================================================================================================

def decode_row(row: dict[str, Any], cfg: dict[str, Any], workspace: Path) -> dict[str, Any]:
    return map_strings(row, lambda s: decode_path(s, cfg, workspace) if REFERENCE.match(s) else s)


def cut_interval(video: str, start_s: float, end_s: float, out: Path) -> str | None:
    """The step-1 cut of same-speaker audio (16 kHz mono)."""
    args = ["-ss", f"{start_s:.6f}", "-i", video, "-t", f"{end_s - start_s:.6f}", "-vn", "-ac", "1", "-ar", "16000"]
    return str(out) if run_ffmpeg(args, out) else None


def cut_wearer_voices(index: Path, video_dir: Path, out_dir: Path, dry_run: bool) -> dict[str, str]:
    """Cut the released camera-wearer voices as step 1 does (16 kHz, sample-exact); first 8 uid characters -> wav."""
    rows = list(io.read_jsonl(index)) if index.is_file() else []
    print(f"[rebuild] camera-wearer voices: {len(rows)}", flush=True)
    out = {}
    for r in [] if dry_run else rows:
        wav = out_dir / f"{r['video_uid'][:8]}.wav"
        if not wav.is_file():
            samples = media.extract_audio(str(video_dir / f"{r['video_uid']}.mp4"), float(r["start_s"]),
                                          float(r["end_s"]) - float(r["start_s"]), 16000, accurate=True)
            if not samples:
                continue
            media.write_wav(str(wav), samples, 16000)
        out[r["video_uid"][:8]] = str(wav)
    return out


def resolve_voices(cfg: dict[str, Any], convs: list[dict[str, Any]], ann_dir: Path, work: Path,
                   dry_run: bool) -> dict[str, dict[str, Any]]:
    """Step-5 voice rows (voice key -> voice wav) of the released voices, cut from the public datasets."""
    kinds = collections.Counter(c["voice_ref"]["kind"] for c in convs if c.get("voice_ref"))
    print(f"[rebuild] voices of the conversations: {dict(kinds)}", flush=True)
    ego4d = Path(((cfg.get("sources") or {}).get("ego4d") or {}).get("video_dir") or "")
    own = cut_wearer_voices(ann_dir / WEARER_VOICES, ego4d, work / "wearer_refs", dry_run)
    bank: dict[int, str] = {}
    if kinds["bank"]:
        st, _ = step5.settings(cfg)
        out = tts.cut_voice_bank(st["voice_bank"]["sources"], st["voice_bank"]["video_dirs"],
                                 str(work / "voice_bank"), dry_run)
        if out:
            bank = {int(r["bank_rank"]): r["bank_wav"] for r in json.loads(Path(out).read_text())["references"]}
    voices: dict[str, dict[str, Any]] = {}
    for c in convs:
        ref, key = c.get("voice_ref"), step5.voice_key(c)
        if not ref or key in voices or dry_run:
            continue
        if ref["kind"] == "own_video":
            wav = own.get(str(ref["video_uid"])[:8])
        elif ref["kind"] == "bank":
            wav = bank.get(int(ref["bank_rank"]))
        else:
            name = f"{ref['video_uid'][:8]}_{float(ref['start_s']):.3f}_{float(ref['end_s']):.3f}.wav"
            wav = cut_interval(str(ego4d / f"{ref['video_uid']}.mp4"), float(ref["start_s"]), float(ref["end_s"]),
                               work / "same_speaker" / name)
        if not wav:
            raise FileNotFoundError(f"{c['conv_id']}: voice {ref} could not be cut")
        voices[key] = {"voice_key": key, "voice_id": c.get("voice_id") or tts.voice_id({"bank_wav": wav}),
                       "voice_wav": wav, "policy": ref.get("policy")}
    return voices


def rebuild_paralinguistic(cfg: dict[str, Any], convs: list[dict[str, Any]], work: Path, dry_run: bool) -> None:
    """Render the paralinguistic clips again from their released designs (scene clip, wearer voice, sounds)."""
    items = {}
    for c in convs:
        design = (c.get("meta") or {}).get("design")
        if c["source"].get("dataset") == paralinguistic.DATASET and design:
            items[design["item_id"]] = design
    todo = [it for it in items.values() if paralinguistic.render_status(it) != "rendered"]
    print(f"[rebuild] paralinguistic: {len(items)} items, {len(todo)} to render", flush=True)
    if not todo or dry_run:
        return
    cfg = copy.deepcopy(cfg)
    section = cfg.setdefault("sources", {}).setdefault(paralinguistic.DATASET, {})
    section["refs_dir"] = str(work / "wearer_refs")
    section["clips_dir"] = section.get("clips_dir") or str(paralinguistic.media_root() / "scene_clips")
    ctx = paralinguistic_context(cfg)
    paralinguistic.cut_scene_clips(ctx, [it["scene_row"] for it in todo if it.get("scene_row")])
    paralinguistic.render(ctx, todo)


def extract_clotho(clotho_dir: str, names: set[str], out_dir: Path, dry_run: bool) -> dict[str, str]:
    """Clotho file name -> wav under `out_dir`, extracted from the Clotho train parquet as the ambient bank was (mono,
    original rate)."""
    target = {name: out_dir / f"{Path(name).stem}.wav" for name in names}
    todo = {name for name, wav in target.items() if not wav.is_file()}
    print(f"[rebuild] ambient: {len(names)} Clotho clips, {len(todo)} to extract", flush=True)
    if todo and not dry_run:
        import io as bytes_io

        import numpy as np
        import pyarrow.parquet as pq
        import soundfile as sf

        for path in sorted(Path(clotho_dir).glob("train-*.parquet")):
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                for r in pf.read_row_group(rg, columns=["file_name", "audio"]).to_pylist():
                    if r["file_name"] not in todo:
                        continue
                    wav, sr = sf.read(bytes_io.BytesIO(r["audio"]["bytes"]))
                    wav = wav.mean(axis=1) if wav.ndim == 2 else wav
                    target[r["file_name"]].parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(target[r["file_name"]]), np.asarray(wav, dtype=np.float32), sr)
    return {name: str(wav) for name, wav in target.items() if wav.is_file()}


def rebuild_ambient(cfg: dict[str, Any], convs: list[dict[str, Any]], work: Path, dry_run: bool) -> dict[str, str]:
    """Clotho file name -> wav for the ambient sounds of the audio-only turns."""
    wanted = {c["meta"]["ambient"]["clotho_file"] for c in convs
              if isinstance((c.get("meta") or {}).get("ambient"), dict) and c["meta"]["ambient"].get("clotho_file")}
    clotho = ((cfg.get("sources") or {}).get("audio_only") or {}).get("clotho_dir") or ""
    return extract_clotho(clotho, wanted, work / "ambient_clips", dry_run)


def step5_input(conv: dict[str, Any], ambient: dict[str, str]) -> dict[str, Any]:
    """A released conversation as step-5 input: the recorded request durations (`rebuild_targets`, by request id)
    and the ambient clip of audio-only turns."""
    conv = copy.deepcopy(conv)
    targets = {}
    for j, turn in enumerate(conv["turns"]):
        placed = turn.pop("context_mix", None) or []  # step 5 places the context requests again
        for i, (req, ctx) in enumerate(zip(turn.get("context_requests") or [], placed)):
            if ctx.get("end_s") is not None and str(ctx.get("text")) == str(req["question"]):
                targets[f"{conv['conv_id']}#{j}c{i}"] = round(float(ctx["end_s"]) - float(ctx["start_s"]), 3)
        span = turn.get("mix") or {}
        if span.get("start_s") is not None and span.get("end_s") is not None:
            seconds = (turn.get("speech") or {}).get("duration_s") or float(span["end_s"]) - float(span["start_s"])
            targets[f"{conv['conv_id']}#{j}"] = round(float(seconds), 3)
    amb = (conv.get("meta") or {}).get("ambient")
    if isinstance(amb, dict) and amb.get("clotho_file") in ambient:
        amb["wav"] = ambient[amb["clotho_file"]]
    conv["rebuild_targets"] = targets
    return conv


def prepare(cfg: dict[str, Any], ann_dir: Path, work: Path, dry_run: bool) -> None:
    workspace = paths.workspace()
    convs = [decode_row(r, cfg, workspace) for r in io.read_jsonl(ann_dir / ANNOTATIONS)]
    missing = sorted({p for c in convs for p in (c["source"].get("video_path"), c["source"].get("audio_path"))
                      if p and not str(p).startswith(str(workspace)) and not os.path.isfile(p)})
    print(f"[rebuild] {len(convs)} conversations; {len(missing)} source files missing"
          + (f", e.g. {missing[0]}" if missing else ""), flush=True)
    voices = resolve_voices(cfg, convs, ann_dir, work, dry_run)
    rebuild_paralinguistic(cfg, convs, work, dry_run)
    ambient = rebuild_ambient(cfg, convs, work, dry_run)
    if not dry_run:
        io.write_jsonl(work / "input.jsonl", [step5_input(c, ambient) for c in convs])
        io.write_jsonl(work / "voices.jsonl", voices.values())


# ================================================================================================================
# rebuild: speech
# ================================================================================================================

def speech_rows(convs: list[dict[str, Any]], voices: dict[str, dict[str, Any]], work: Path) -> list[dict[str, Any]]:
    """One row per spoken request: recorded wording and voice, recorded duration (`target_s`, None for audio-only
    requests) and the wav path step 5 reads (`wav`)."""
    rows = []
    for conv in convs:
        key = step5.voice_key(conv)
        if key not in voices:
            continue
        targets = conv.get("rebuild_targets") or {}
        for req in step5.requests_of(conv):
            text = req["texts"][0]
            rows.append({"req_id": req["req_id"], "text": text, "language": req["language"], "voice_key": key,
                         "voice_wav": voices[key]["voice_wav"], "audio_only": req["audio_only"],
                         "target_s": targets.get(req["req_id"]), "wav": step5.wav_path(work, req, 0, text)})
    return rows


def shard_rows(rows: list[dict[str, Any]], shard: int, num_shards: int) -> list[dict[str, Any]]:
    return tts.balanced_shards(rows, num_shards, "voice_key")[shard] if num_shards > 1 else rows


def take_path(row: dict[str, Any], k: int) -> str:
    wav = Path(row["wav"])  # <work>/wavs/<xx>/<id>.wav -> <work>/takes/<xx>/<id>_t<k>.wav
    return str(wav.parents[2] / "takes" / wav.parent.name / f"{wav.stem}_t{k}.wav")


def take_transcripts(work: Path) -> dict[str, str]:
    return {wav: r["asr"] for wav, r in V.cached_results(work, "take_asr", "wav").items()}


def take_verdict(row: dict[str, Any], take: str, st: dict[str, Any], transcripts: dict[str, str],
                 opts: dict[str, Any]) -> str:
    """"ok", "asr" (its transcript is still missing) or "no" for one take of a spoken request."""
    duration, rms = media.wav_info(take)
    if row["audio_only"]:  # the step-5 checks of audio-only requests
        a = st["audio_only"]
        rate = tts.count_words(row["text"]) / duration if duration else 0.0
        good = (a["min_s"] <= duration <= a["max_s"] and rms > a["min_rms"]
                and a["min_words_per_s"] <= rate <= a["max_words_per_s"])
        return "ok" if good else "no"
    target = row["target_s"] or duration
    if duration < st["gates"]["min_request_s"] or abs(duration / target - 1.0) > opts["max_stretch"]:
        return "no"
    if not st["asr"]["enabled"]:
        return "ok"
    if take not in transcripts:
        return "asr"
    return "ok" if tts.wer(row["text"], transcripts[take]) <= st["gates"]["max_wer"] else "no"


def judge(row: dict[str, Any], st: dict[str, Any], transcripts: dict[str, str], opts: dict[str, Any],
          final: bool = False) -> tuple[str, Any]:
    """Next step for one request: ("done", take), ("asr", None), ("tts", index of the next take) or, when every
    take failed (or `final`), ("best", the take closest to the recorded duration or None)."""
    takes = [take_path(row, k) for k in range(opts["attempts"])]
    have = [t for t in takes if os.path.isfile(t)]
    verdicts = [take_verdict(row, t, st, transcripts, opts) for t in have]
    if "ok" in verdicts:
        return "done", have[verdicts.index("ok")]
    if not final and "asr" in verdicts:
        return "asr", None
    missing = [k for k, t in enumerate(takes) if not os.path.isfile(t)]
    if not final and missing:
        return "tts", missing[0]
    if not have or row["target_s"] is None:
        return "best", have[0] if have else None
    return "best", min(have, key=lambda t: abs(media.wav_info(t)[0] / row["target_s"] - 1.0))


def fit_duration(src: str, target_s: float, out: str) -> None:
    """Write `src` time-scaled to `target_s` seconds (ffmpeg `atempo` keeps the pitch), cut or padded to the exact
    number of samples (mono PCM16 at the rate of `src`)."""
    with wave.open(src, "rb") as handle:
        rate, frames = handle.getframerate(), handle.getnframes()
    n = max(1, round(target_s * rate))
    factor, chain = frames / n, []
    while factor > 2.0:
        chain.append("atempo=2.0")
        factor /= 2.0
    while factor < 0.5:
        chain.append("atempo=0.5")
        factor /= 0.5
    chain.append(f"atempo={factor:.6f}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp.{os.getpid()}.wav"
    try:
        subprocess.run([media.ffmpeg(), "-y", "-v", "error", "-i", src, "-af", ",".join(chain), "-ac", "1", "-ar",
                        str(rate), "-c:a", "pcm_s16le", tmp], check=True)
        with wave.open(tmp, "rb") as handle:
            data = handle.readframes(handle.getnframes())
        data = data[: 2 * n] + b"\0" * max(0, 2 * n - len(data))
        with wave.open(tmp, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(data)
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run_tts(cfg: dict[str, Any], rows: list[dict[str, Any]], work: Path, opts: dict[str, Any], shard: int,
            num_shards: int, dry_run: bool, synthesizer: Any = None) -> None:
    """Synthesize the next take of every request that has no passing take yet."""
    st, tcfg = step5.settings(cfg)
    transcripts = take_transcripts(work)
    todo = []
    for row in shard_rows(rows, shard, num_shards):
        action, k = ("fitted", None) if os.path.isfile(row["wav"]) else judge(row, st, transcripts, opts)
        if action == "tts":
            todo.append({**row, "wav": take_path(row, k)})
    print(f"[tts] {len(todo)} takes to synthesize in this shard", flush=True)
    if dry_run or not todo:
        return
    synthesizer = synthesizer or tts.Synthesizer(tcfg["model"], tcfg["device"])
    syn = st["synthesis"]
    todo.sort(key=lambda r: (r["voice_key"], r["req_id"]))
    for audio_only in (False, True):
        group = [r for r in todo if r["audio_only"] == audio_only]
        limit = syn["max_new_tokens_audio_only"] if audio_only else syn["max_new_tokens"]
        for batch_size in (syn["batch_size"], syn["retry_batch_size"]):  # main pass, then a retry pass
            left = [r for r in group if not os.path.isfile(r["wav"])]
            if left:
                synthesizer.synthesize(left, batch_size=batch_size, max_new_tokens=limit)


def run_asr(cfg: dict[str, Any], rows: list[dict[str, Any]], work: Path, opts: dict[str, Any], shard: int,
            num_shards: int, dry_run: bool, transcriber: Any = None) -> None:
    """Transcribe the takes the WER gate still waits for (step5.asr)."""
    st, _ = step5.settings(cfg)
    if not st["asr"]["enabled"]:
        print("[asr] step5.asr.enabled is false: no transcripts", flush=True)
        return
    transcripts = take_transcripts(work)
    todo = [t for row in shard_rows(rows, shard, num_shards) if not os.path.isfile(row["wav"])
            for t in (take_path(row, k) for k in range(opts["attempts"]))
            if os.path.isfile(t) and take_verdict(row, t, st, transcripts, opts) == "asr"]
    print(f"[asr] {len(todo)} takes to transcribe in this shard", flush=True)
    if dry_run or not todo:
        return
    if transcriber is None:
        if not st["asr"]["model"]:
            raise RuntimeError("set step5.asr.model (Qwen3-Omni-30B-A3B-Instruct) or step5.asr.enabled: false")
        transcriber = tts.Transcriber(st["asr"]["model"])
    out = work / f"take_asr{V.shard_tag(shard, num_shards)}.jsonl"
    size = st["asr"]["batch_size"]
    for start in range(0, len(todo), size):
        chunk = todo[start:start + size]
        texts = transcriber.transcribe(chunk, size, st["asr"]["max_new_tokens"])
        with open(out, "a", encoding="utf-8") as handle:
            for wav, text in zip(chunk, texts):
                handle.write(json.dumps({"wav": wav, "asr": text}, ensure_ascii=False) + "\n")


def run_mix(cfg: dict[str, Any], convs: list[dict[str, Any]], voices: dict[str, dict[str, Any]], work: Path,
            opts: dict[str, Any], shard: int, num_shards: int, dry_run: bool) -> None:
    """Fit the chosen take of every request to its recorded duration, then mix with step 5."""
    st, _ = step5.settings(cfg)
    transcripts = take_transcripts(work)
    mine = convs[shard::num_shards] if num_shards > 1 else convs  # the conversations step5.run_mix takes below
    counts: collections.Counter = collections.Counter()
    for row in speech_rows(mine, voices, work):
        if os.path.isfile(row["wav"]):
            counts["fitted"] += 1
            continue
        action, take = judge(row, st, transcripts, opts, final=True)
        counts[action if take else "no_take"] += 1
        if take and not dry_run:
            if row["target_s"] is None:  # audio-only requests are not placed on a timeline
                os.makedirs(os.path.dirname(row["wav"]), exist_ok=True)
                shutil.copyfile(take, row["wav"])
            else:
                fit_duration(take, row["target_s"], row["wav"])
    print(f"[mix] spoken requests: {dict(counts)}", flush=True)
    mix_st = {**st, "asr": {**st["asr"], "enabled": False}}  # the takes passed the WER gate above
    step5.run_mix(mix_st, step5.Plan(convs, work, mix_st), voices, work, shard, num_shards, dry_run)


# ================================================================================================================
# rebuild: stages
# ================================================================================================================

def run_export(cfg: dict[str, Any], dry_run: bool, shard: int, num_shards: int) -> None:
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("export", {})["inputs"] = {"conversations": ["rebuild/conversations.jsonl"]}
    cfg["export"]["skip_decontamination"] = True
    export.run(cfg, argparse.Namespace(limit=0, dry_run=dry_run, shard=shard, num_shards=num_shards, overwrite=False))


def rebuild(cfg: dict[str, Any], ann_dir: Path, stage: str = "all", shard: int = 0, num_shards: int = 1,
            dry_run: bool = False, synthesizer: Any = None, transcriber: Any = None) -> None:
    opts = settings(cfg)
    work = paths.data_dir("rebuild")
    if stage == "all":
        if num_shards > 1:
            raise ValueError("--stage all runs in one process; run the stages one by one to shard them")
        stages = ["prepare"] + ["tts", "asr"] * opts["attempts"] + ["mix", "finalize", "export"]
    else:
        stages = [stage]
    for name in stages:
        if name == "prepare":
            prepare(cfg, ann_dir, work, dry_run)
            continue
        if name == "export":
            run_export(cfg, dry_run, shard, num_shards)
            continue
        if not (work / "input.jsonl").is_file():
            print(f"[{name}] {work / 'input.jsonl'} is missing: run --stage prepare first", flush=True)
            return
        convs = list(io.read_jsonl(work / "input.jsonl"))
        voices = step5.load_voices(work)
        if name == "tts":
            run_tts(cfg, speech_rows(convs, voices, work), work, opts, shard, num_shards, dry_run, synthesizer)
        elif name == "asr":
            run_asr(cfg, speech_rows(convs, voices, work), work, opts, shard, num_shards, dry_run, transcriber)
        elif name == "mix":
            run_mix(cfg, convs, voices, work, opts, shard, num_shards, dry_run)
        elif name == "finalize" and not dry_run:
            step5.finalize(convs, work, step5.settings(cfg)[0]["mixing"])


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["write", "rebuild"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="", help="write: output folder (default ${OMNISTREAM_WORKSPACE}/release)")
    ap.add_argument("--annotations", default="", help="rebuild: folder holding omnistream_instruct.jsonl")
    ap.add_argument("--stage", default="all", choices=["all", *STAGES], help="rebuild: stage to run")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--dry_run", action="store_true", help="print counts; no models, no media, no outputs")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, --num_shards)")
    cfg = config_lib.load(args.config)
    if args.command == "write":
        write(cfg, Path(args.out) if args.out else paths.workspace() / "release")
        return 0
    if not args.annotations:
        ap.error("rebuild needs --annotations")
    rebuild(cfg, Path(args.annotations), args.stage, args.shard, args.num_shards, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
