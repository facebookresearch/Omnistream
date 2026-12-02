# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""CaptainCook4D adapter: egocentric procedural cooking with timed steps and a native error taxonomy.

Native annotations (annotation_json/ or annotations.zip from the CaptainCook4D downloader):
  * `step_annotations.json`   timed procedure steps per recording (description, start/end, has_errors)
  * `error_annotations.json`  per-step error tags (7-category taxonomy, "Missing Step" for omissions)

Step 1 turns them into timeline events (one per step, one per anchored error). Step 2 uses `Rules`: proactive
mistake alerts at error-step onsets (procedural_mistake, sub-typed by the error tag), missing-step alerts once the
user moves on, next-step suggestions at wide pauses, a deterministic recount of a repeated step verb, temporal /
recall / verify / not-yet negative / how-to questions from the ordered steps, and a silent decision in the widest
step-free gap. The kitchen audio is real, but there are no sound labels, so every rule is visual.
"""

from __future__ import annotations

import functools
import json
import zipfile
from pathlib import Path
from typing import Any

from data_gen.sources import RuleSet, make_event, make_qa, make_source, probe_media, source_id

DATASET = "captaincook4d"
VIEWS = ("ego",)
SOURCE_DEFAULTS = {
    "root": "",                                   # dataset root holding annotation_json/ or annotations.zip
    "video_dir": "",                              # recordings (360p GoPro), one file per recording id
    "video_pattern": "{recording_id}_360p.mp4",
    "probe_media": False,                         # read durations from the media (else from the annotations)
}
DOWNLOAD = {"method": "git", "source": "https://github.com/CaptainCook4D/downloader",
            "note": "media links in download_links.json; annotations in the annotations repository"}

# Native error tag that denotes an omitted step (routed to missing_step, not procedural_mistake).
MISSING_STEP_TAG = "Missing Step"
# A proactive "next step" suggestion only at a pause of at least this many seconds, capped per recording.
NEXT_STEP_MIN_GAP_S = 5.0
MAX_NEXT_STEP_PER_CLIP = 3


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _annotation(root: Path, name: str) -> Any:
    """Load one annotation JSON from `<root>/annotation_json/` or from `annotations.zip`."""
    for path in (root / "annotation_json" / name, root / "annotations" / "annotation_json" / name, root / name):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    archive = root / "annotations.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as zf:
            member = f"annotations/annotation_json/{name}"
            if member in zf.namelist():
                return json.loads(zf.read(member))
    return None


def _error_records(root: Path) -> dict[str, dict]:
    data = _annotation(root, "error_annotations.json") or []
    return {r["recording_id"]: r for r in data}


def sources(ctx) -> list[dict]:
    recs = _error_records(ctx.root())
    steps = _annotation(ctx.root(), "step_annotations.json") or {}
    out = []
    for rid in sorted(set(recs) | set(steps)):
        video = Path(ctx.source["video_dir"]) / ctx.source["video_pattern"].format(recording_id=rid) \
            if ctx.source["video_dir"] else None
        ends = [float(s.get("end_time", -1)) for s in (recs.get(rid) or {}).get("step_annotations", [])]
        ends += [float(s.get("end_time") or -1) for s in (steps.get(rid) or {}).get("steps", [])]
        duration = max(ends + [0.0])
        if ctx.source["probe_media"] and video and video.is_file():
            duration = probe_media(video)[0] or duration
        out.append(make_source(DATASET, rid, view="ego", video_path=str(video) if video else None,
                               audio_path=str(video) if video else None, duration_s=duration,
                               meta={"activity_id": rid.split("_")[0], "is_error": bool((recs.get(rid) or {})
                                                                                         .get("is_error"))}))
    return out


def native_events(ctx, src: dict) -> list[dict]:
    """Step events (step_annotations.json) and anchored error events (error_annotations.json), sorted by time.

    Errors without timing (skipped steps, start_time -1) have no timeline anchor and are not emitted.
    """
    rid = src["meta"]["native_id"]
    root = ctx.root()
    events = []
    for st in ((_annotation(root, "step_annotations.json") or {}).get(rid) or {}).get("steps", []):
        t, txt = st.get("start_time"), (st.get("description") or "").strip()
        if t is None or float(t) < 0 or not txt:
            continue
        end = st.get("end_time")
        events.append(make_event(round(float(t), 2), round(float(end), 2) if end is not None and float(end) >= 0
                                 else None, "visual", txt[:200], "native", kind="step", step_id=st.get("step_id"),
                                 has_errors=bool(st.get("has_errors", False))))
    categories = _annotation(root, "error_category_idx.json") or {}
    rec = _error_records(root).get(rid) or {}
    if rec.get("is_error"):
        for st in rec.get("step_annotations", []):
            t = st.get("start_time")
            if not (st.get("errors") or []) or t is None or float(t) < 0:
                continue
            end = st.get("end_time")
            for err in st["errors"]:
                tag = (err.get("tag") or "").strip()
                text = (st.get("modified_description") or err.get("description") or tag)[:200]
                events.append(make_event(round(float(t), 2), round(float(end), 2)
                                         if end is not None and float(end) >= 0 else None, "visual", text, "native",
                                         kind="error", step_id=st.get("step_id"), error_tag=tag,
                                         error_class=categories.get(tag),
                                         error_desc=(err.get("description") or "").strip()[:200]))
    events.sort(key=lambda e: (e["t0"], e["modality"]))
    return events


def _desc(step: dict) -> str:
    return (step.get("description") or "").strip()


class Rules(RuleSet):
    """CaptainCook4D annotation rules (proactive mistakes, procedure counting, step-order QA, silent gaps)."""

    name = "captaincook4d"
    capabilities = ("procedural_mistake", "missing_step", "next_step", "count", "when_to_answer", "temporal",
                    "recall", "verify", "negative", "howto")

    def __init__(self, recs: dict[str, dict]) -> None:
        self._recs = recs

    @classmethod
    def from_ctx(cls, ctx) -> "Rules":
        return cls(_error_records(ctx.root()))

    @staticmethod
    def _steps(rec: dict) -> list[dict]:
        return [s for s in rec.get("step_annotations", []) if float(s.get("start_time", -1)) >= 0]

    @staticmethod
    def _missing_alerts(rec: dict) -> list[tuple[float, str, str]]:
        """Missing-step omissions as (onset, step_desc, err_desc).

        A skipped step has no timing, so the omission is detectable only once the user moved on: the alert
        fires at the start of the next performed step (fallback: 0.5 s after the end of the previous one).
        """
        all_steps = rec.get("step_annotations", [])
        starts = [float(s.get("start_time", -1)) for s in all_steps]
        ends = [float(s.get("end_time", -1)) for s in all_steps]
        out = []
        for i, s in enumerate(all_steps):
            miss = next((e for e in (s.get("errors") or []) if e.get("tag") == MISSING_STEP_TAG), None)
            if not miss:
                continue
            nxt = next((starts[j] for j in range(i + 1, len(all_steps)) if starts[j] > 0), None)
            prev = next((ends[j] for j in range(i - 1, -1, -1) if ends[j] > 0), None)
            onset = nxt if nxt is not None else (prev + 0.5 if prev is not None else None)
            if onset is not None:
                out.append((onset, _desc(s), miss.get("description", "")))
        return out

    @staticmethod
    def _has_non_missing_mistake(rec: dict) -> bool:
        return any(float(s.get("start_time", -1)) > 0 and any(e.get("tag") != MISSING_STEP_TAG
                                                             for e in (s.get("errors") or []))
                   for s in rec.get("step_annotations", []))

    @staticmethod
    def _next_step_boundaries(steps: list[dict]) -> list[tuple[dict, float]]:
        ordered = sorted(steps, key=lambda s: float(s.get("start_time", 0.0)))
        out = []
        for a, b in zip(ordered, ordered[1:]):
            end_a, start_b = float(a.get("end_time", 0.0)), float(b.get("start_time", 0.0))
            if start_b - end_a >= NEXT_STEP_MIN_GAP_S and _desc(b):
                out.append((b, end_a + 0.5))
        return out

    @staticmethod
    def _repeat_verb(steps: list[dict]) -> tuple[str, list[float]] | None:
        counts: dict[str, list[float]] = {}
        for s in steps:
            verb = (s.get("description", "").split("-")[0] or "").strip().lower()
            if verb:
                counts.setdefault(verb, []).append(float(s.get("end_time", 0)))
        for verb, ts in counts.items():
            if len(ts) >= 2:
                return verb, sorted(ts)
        return None

    def clips(self, capability: str) -> list[str]:
        out = []
        for rid, rec in self._recs.items():
            steps = self._steps(rec)
            if capability == "procedural_mistake" and rec.get("is_error") and self._has_non_missing_mistake(rec):
                out.append(rid)
            elif capability == "missing_step" and self._missing_alerts(rec):
                out.append(rid)
            elif capability == "next_step" and self._next_step_boundaries(steps):
                out.append(rid)
            elif capability == "count" and self._repeat_verb(steps):
                out.append(rid)
            elif capability == "when_to_answer" and len(steps) >= 3:
                out.append(rid)
            elif capability in ("temporal", "recall", "verify", "negative", "howto") and len(steps) >= 2:
                out.append(rid)
        return out

    def emit(self, clip_id: str) -> list[dict]:  # noqa: C901 - one rule block per question type
        rec = self._recs.get(clip_id)
        if not rec:
            return []
        steps = self._steps(rec)
        sid, vid = source_id(DATASET, clip_id), f"cc4d_{clip_id}"
        out: list[dict] = []

        def qa(uid, skill, mode, gt, t, question="", answer="", meta=None, modality="visual"):
            out.append(make_qa(DATASET, uid=uid, source_id=sid, skill=skill, mode=mode, question=question,
                               answer=answer, question_time_s=t, evidence=(0.0, t),
                               answer_window=(t, t + 3.0) if mode == "proactive" else None,
                               required_modality=modality, gt_source=gt, generator="annotation_rules",
                               meta={"video_uid": vid, **(meta or {})}))

        # Proactive procedural-mistake alerts at error-step onsets (non-omission errors, sub-typed by tag).
        for occurrence, s in enumerate(steps):
            st = float(s.get("start_time", -1))
            other = next((e for e in (s.get("errors") or []) if e.get("tag") != MISSING_STEP_TAG), None)
            if not (other and st > 0):
                continue
            tag = other.get("tag", "error")
            qa(f"{vid}_mist_{occurrence}_{s.get('step_id')}", "procedural_mistake", "proactive", "native_label", st,
               answer=f"Heads up — {other.get('description', tag)}.",
               meta={"mistake_class": tag, "step": _desc(s)})
        # Proactive missing-step alerts, fired once the user moves to the next step.
        for i, (onset, step_desc, err_desc) in enumerate(self._missing_alerts(rec)):
            qa(f"{vid}_miss_{i}", "missing_step", "proactive", "native_label", onset,
               answer=f"Heads up — it looks like you skipped a step: {step_desc or err_desc}.",
               meta={"mistake_class": MISSING_STEP_TAG, "step": step_desc})
        # Proactive next-step suggestions at wide pauses between steps.
        for i, (nxt, t) in enumerate(self._next_step_boundaries(steps)[:MAX_NEXT_STEP_PER_CLIP]):
            qa(f"{vid}_next_{i}", "next_step", "proactive", "derived_rule", t,
               answer=f"Next, you can {nxt.get('description', '').strip()}.",
               meta={"next_step": nxt.get("description"), "step_id": nxt.get("step_id")})
        # Count over a repeated step verb (deterministic recount up to the last occurrence).
        repeated = self._repeat_verb(steps)
        if repeated:
            verb, ts = repeated
            t = ts[-1] + 0.5
            qa(f"{vid}_count", "count", "reactive", "derived_rule", t,
               question=f"How many times did I {verb} something so far?", answer=f"{len(ts)} times.",
               meta={"verb": verb, "n": len(ts)})
        ordered = sorted(steps, key=lambda s: float(s.get("start_time", 0.0)))
        # Temporal: what did I do right before the current step.
        for i in range(1, len(ordered)):
            prev, cur = ordered[i - 1], ordered[i]
            if not (_desc(prev) and _desc(cur)):
                continue
            qa(f"{vid}_temp_{i}_{cur.get('step_id')}", "temporal", "reactive", "derived_rule",
               float(cur.get("start_time", 0.0)),
               question=f"What did I do right before I started to {_desc(cur).lower()}?", answer=f"{_desc(prev)}.",
               meta={"prev_step": _desc(prev), "cur_step": _desc(cur)})
        # Recall: the first step, asked at the last step's start.
        if len(ordered) >= 3 and _desc(ordered[0]):
            qa(f"{vid}_recall0", "recall", "reactive", "derived_rule", float(ordered[-1].get("start_time", 0.0)),
               question="What was the first thing I did in this task?", answer=f"{_desc(ordered[0])}.",
               meta={"first_step": _desc(ordered[0])})
        # Verify: did I already do an earlier step (asked up to 30 s after it -> yes).
        for i, s in enumerate(ordered[: max(1, len(ordered) // 2)]):
            et = float(s.get("end_time", -1))
            if _desc(s) and et > 0:
                ask = min(et + 30.0, float(ordered[-1].get("start_time", et)))
                if ask > et:
                    qa(f"{vid}_verify_{i}_{s.get('step_id')}", "verify", "reactive", "derived_rule", ask,
                       question=f"Did I already {_desc(s).lower()}?", answer="Yes, you did that earlier.",
                       meta={"step": _desc(s)})
        # Negative: false premise about a later step, asked 20 s before it starts (after the first step).
        half = len(ordered) // 2
        for i, s in enumerate(ordered[half:][:6]):
            st = float(s.get("start_time", -1))
            if _desc(s) and st > 30:
                ask = st - 20.0
                if ask > float(ordered[0].get("end_time", 0.0)):
                    qa(f"{vid}_neg_{i}_{s.get('step_id')}", "negative", "reactive", "derived_rule", ask,
                       question=f"Did I already {_desc(s).lower()}?", answer="No, you haven't done that yet.",
                       meta={"future_step": _desc(s)})
        # How-to: what should I do at this step, answered from the step description.
        for i, s in enumerate(ordered[:8]):
            st = float(s.get("start_time", -1))
            if _desc(s) and st > 0:
                qa(f"{vid}_howto_{i}_{s.get('step_id')}", "howto", "reactive", "derived_rule", st,
                   question="What should I do at this step?", answer=f"{_desc(s)}.", meta={"step": _desc(s)})
        # Silent decision in the widest step-free gap (>= 20 s).
        if len(steps) >= 3:
            times = sorted(float(s["start_time"]) for s in steps)
            gaps = [((times[i] + times[i + 1]) / 2, times[i + 1] - times[i]) for i in range(len(times) - 1)]
            mid, gap = max(gaps, key=lambda g: g[1]) if gaps else (0, 0)
            if gap >= 20:
                qa(f"{vid}_silent", "none", "silent", "sampled_negative", mid, modality="")
        return out


def rule_sets(ctx) -> list[RuleSet]:
    return [Rules.from_ctx(ctx)]
