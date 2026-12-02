# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HD-EPIC adapter: kitchen egocentric video with native VQA labels and native sound annotations.

Native annotations (the public `hd-epic-annotations` repository):
  * `vqa-benchmark/*.json`               multiple-choice VQA, each with the exact `correct_idx`; the file name is the
                                         task, mapped to a skill (spatial / object / temporal / count / howto)
  * `audio-annotations/HD_EPIC_Sounds.csv` sound events (class + start/stop timestamps)
  * `youtube-links/HD_EPIC_YouTube_URLs.csv` recording id -> public video URL and duration

Step 1 turns sound events into audio timeline events. Step 2 (`Rules`) emits one reactive question per
single-video VQA item at the end of the recording, one sound-recognition question per distinct sound class at its
stop time, recall / verify questions over the ordered sound history, and silent decisions in quiet gaps.
"""

from __future__ import annotations

import csv
import functools
import glob
import json
import os
from pathlib import Path

from data_gen.sources import RuleSet, make_event, make_qa, make_source, silent_from_injects, source_id

DATASET = "hd_epic"
VIEWS = ("ego",)
SOURCE_DEFAULTS = {
    "root": "",          # annotation repository root (vqa-benchmark/, audio-annotations/, youtube-links/)
    "video_dir": "",     # downloaded recordings, <video_id>.mp4
}
DOWNLOAD = {"method": "git", "source": "https://github.com/hd-epic/hd-epic-annotations",
            "note": "videos from the public YouTube URLs listed in youtube-links/HD_EPIC_YouTube_URLs.csv"}

# Caps per recording keep the large native pool balanced (the pool builder rebalances further).
MAX_PER_NEED_PER_CLIP = 25
MAX_SOUND_PER_CLIP = 30


def _hms(ts: str) -> float:
    """`HH:MM:SS.mmm` -> seconds (0.0 on parse failure)."""
    try:
        h, m, s = ts.strip().split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except (ValueError, AttributeError):
        return 0.0


def _classify(stem: str) -> tuple[str, str]:
    """VQA task file stem -> (capability bucket, skill)."""
    if "counting" in stem:
        need = "count"
    elif "localization" in stem:
        need = "temporal"
    elif "gaze" in stem or "location" in stem:
        need = "spatial"
    elif "how_recognition" in stem:
        need = "howto"
    else:
        need = "object"
    if stem.startswith("3d_perception") or "gaze" in stem or "location" in stem:
        cap = "spatial"
    elif "localization" in stem:
        cap = "temporal"
    else:
        cap = "object"
    return cap, need


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _youtube(root: Path) -> dict[str, tuple[str, float]]:
    path = root / "youtube-links" / "HD_EPIC_YouTube_URLs.csv"
    out = {}
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["video_id"]] = (r["youtube_url"], float(r.get("duration") or 0.0))
    return out


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _sounds(root: Path) -> dict[str, list[dict]]:
    path = root / "audio-annotations" / "HD_EPIC_Sounds.csv"
    out: dict[str, list[dict]] = {}
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.setdefault(r["video_id"], []).append({
                    "class": r.get("class", ""), "class_id": r.get("class_id", ""),
                    "start": _hms(r.get("start_timestamp", "")), "stop": _hms(r.get("stop_timestamp", ""))})
    return out


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _vqa(root: Path) -> dict[str, list[dict]]:
    """recording id -> single-video VQA items {qid, question, gold, cap, need, task, choices, correct_idx}."""
    out: dict[str, list[dict]] = {}
    for fp in sorted(glob.glob(os.path.join(root, "vqa-benchmark", "*.json"))):
        stem = os.path.splitext(os.path.basename(fp))[0]
        cap, need = _classify(stem)
        with open(fp, encoding="utf-8") as f:
            data = json.load(f)
        for qid, e in data.items():
            inp = e.get("inputs", {})
            if len([k for k in inp if k.startswith("video")]) != 1:
                continue  # single-video questions only (unambiguous timeline)
            vid = inp.get("video 1", {}).get("id")
            choices, idx = e.get("choices") or [], e.get("correct_idx")
            if not vid or idx is None or idx >= len(choices):
                continue
            out.setdefault(vid, []).append({"qid": qid, "question": e.get("question", ""), "gold": choices[idx],
                                            "cap": cap, "need": need, "task": stem, "choices": choices,
                                            "correct_idx": idx})
    return out


def sources(ctx) -> list[dict]:
    root = ctx.root()
    yt = _youtube(root)
    ids = sorted(set(yt) | set(_sounds(root)) | set(_vqa(root)))
    out = []
    for vid in ids:
        video = Path(ctx.source["video_dir"]) / f"{vid}.mp4" if ctx.source["video_dir"] else None
        url, duration = yt.get(vid, ("", 0.0))
        out.append(make_source(DATASET, vid, view="ego", video_path=str(video) if video else None,
                               audio_path=str(video) if video else None, duration_s=duration,
                               meta={"youtube_url": url, "participant": vid.split("-")[0]}))
    return out


def native_events(ctx, src: dict) -> list[dict]:
    """Native sound events as audio timeline events."""
    events = [make_event(e["start"], e["stop"] if e["stop"] > 0 else e["start"], "audio", e["class"], "native",
                         kind="sound", class_id=e["class_id"])
              for e in _sounds(ctx.root()).get(src["meta"]["native_id"], []) if e["class"]]
    return sorted(events, key=lambda e: e["t0"])


class Rules(RuleSet):
    """HD-EPIC annotation rules (native VQA, sound recognition, sound-history recall/verify, silent gaps)."""

    name = "hd_epic"
    capabilities = ("sound", "spatial", "object", "temporal", "count", "howto", "when_to_answer", "recall", "verify")

    def __init__(self, yt: dict, vqa: dict, sounds: dict) -> None:
        self._yt, self._vqa, self._sounds = yt, vqa, sounds

    @classmethod
    def from_ctx(cls, ctx) -> "Rules":
        root = ctx.root()
        return cls(_youtube(root), _vqa(root), _sounds(root))

    def clips(self, capability: str) -> list[str]:
        if capability == "sound":
            return sorted(self._sounds)
        if capability == "when_to_answer":
            return sorted(v for v, ev in self._sounds.items() if silent_from_injects([e["start"] for e in ev]))
        if capability in ("count", "howto"):
            return sorted(v for v, items in self._vqa.items() if any(it["need"] == capability for it in items))
        if capability in ("recall", "verify"):
            return sorted(v for v, ev in self._sounds.items() if len({e["class"] for e in ev if e["class"]}) >= 2)
        return sorted(v for v, items in self._vqa.items() if any(it["cap"] == capability for it in items))

    def emit(self, clip_id: str) -> list[dict]:
        url, end = self._yt.get(clip_id, ("", 0.0))  # whole-recording VQA questions are asked at the end
        sid = source_id(DATASET, clip_id)
        out: list[dict] = []

        def qa(uid, skill, mode, gt, t, question="", answer="", meta=None, modality="visual"):
            out.append(make_qa(DATASET, uid=uid, source_id=sid, skill=skill, mode=mode, question=question,
                               answer=answer, question_time_s=t, evidence=(0.0, t), required_modality=modality,
                               gt_source=gt, generator="annotation_rules", meta={"video_uid": clip_id, **(meta or {})}))

        per_need: dict[str, int] = {}
        for it in self._vqa.get(clip_id, []):
            if per_need.get(it["need"], 0) >= MAX_PER_NEED_PER_CLIP:
                continue
            per_need[it["need"]] = per_need.get(it["need"], 0) + 1
            qa(f"hdepic_{it['qid']}", it["need"], "reactive", "native_label", end, question=it["question"],
               answer=it["gold"], meta={"recording": clip_id, "youtube_url": url, "task": it["task"],
                                        "capability": it["cap"], "choices": it["choices"],
                                        "correct_idx": it["correct_idx"]})
        # One sound-recognition question per distinct class (first occurrence), capped.
        seen: set[str] = set()
        for ev in sorted(self._sounds.get(clip_id, []), key=lambda e: e["start"]):
            cls = ev["class"]
            if not cls or cls in seen:
                continue
            seen.add(cls)
            if len(seen) > MAX_SOUND_PER_CLIP:
                break
            inj = ev["stop"] if ev["stop"] > 0 else ev["start"]
            qa(f"hdepic_snd_{clip_id}_{ev['class_id']}", "sound", "reactive", "native_label", inj,
               question="What sound do you hear right now?", answer=cls, modality="audio",
               meta={"recording": clip_id, "youtube_url": url, "sound_class": cls, "class_id": ev["class_id"],
                     "onset_s": ev["start"], "offset_s": ev["stop"]})
        # Recall / verify over the ordered sound history (needs the audio).
        evs = sorted((e for e in self._sounds.get(clip_id, []) if e["class"]), key=lambda e: e["start"])
        rc = 0
        for i in range(1, len(evs)):
            if rc >= MAX_SOUND_PER_CLIP:
                break
            prev, cur = evs[i - 1], evs[i]
            inj = cur["stop"] if cur["stop"] > 0 else cur["start"]
            if inj <= prev["start"]:
                continue
            qa(f"hdepic_rec_{clip_id}_{i}", "recall", "reactive", "native_label", inj,
               question="What sound did you hear just before this one?", answer=prev["class"], modality="audio",
               meta={"recalled_class": prev["class"], "recalled_onset_s": prev["start"]})
            qa(f"hdepic_ver_{clip_id}_{i}", "verify", "reactive", "native_label", inj,
               question=f"Did you hear {prev['class'].lower()} earlier?", answer="Yes, you did.", modality="audio",
               meta={"verified_class": prev["class"]})
            rc += 1
        # Silent decisions in quiet windows between sound events.
        for i, t in enumerate(silent_from_injects([e["start"] for e in self._sounds.get(clip_id, [])])):
            qa(f"hdepic_{clip_id}_silent_{i}", "none", "silent", "sampled_negative", t, modality="",
               meta={"sampled": "silent_gap"})
        return out


def rule_sets(ctx) -> list[RuleSet]:
    return [Rules.from_ctx(ctx)]
