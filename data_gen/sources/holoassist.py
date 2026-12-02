# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HoloAssist adapter: egocentric guided assembly with a real instructor-student spoken dialogue.

Native annotations: per recording, the full instructor <-> student conversation (timed turns with a purpose such
as "student: ask questions" or "instructor: correct the wrong action") and fine-grained action labels with an
`Action Correctness` attribute. Step 1 turns turns and actions into timeline events. Step 2 (`Rules`) emits
proactive mistake alerts (wrong fine-grained actions, visual; instructor corrections, audio), reactive questions
from real student questions answered by the next instructor turn (verify if yes/no else howto), who-speaks
questions from the two-party roles, recall of earlier instructions, question counts, temporal / next-step /
not-yet questions from the action stream, and silent decisions in quiet gaps.
"""

from __future__ import annotations

import functools
import glob
import json
import os
from pathlib import Path

from data_gen.sources import RuleSet, make_event, make_qa, make_source, source_id

DATASET = "holoassist"
VIEWS = ("ego",)
SOURCE_DEFAULTS = {
    "root": "",          # directory of per-recording annotation JSONs, or one JSON file with a list of recordings
    "video_dir": "",     # extracted video_compress archive
    "video_pattern": "{video_name}/Export_py/Video_compress.mp4",
    "pitchshift_dir": "",  # extracted video_pitch_shifted archive: <video_name>/Export_py/Video_pitchshift.mp4, the
                           # recording with its (pitch-shifted) audio track; the annotation release mixes over it
}
DOWNLOAD = {"method": "curl", "source": "https://hl2data.z5.web.core.windows.net/holoassist-data-release/",
            "files": ["data-annotation-trainval-v1_1.json", "video_compress.tar", "video_pitch_shifted.tar"]}

SILENT_BUFFER_S = 10.0              # a silent decision sits >= this far from any positive event
MIN_GAP_S = 2 * SILENT_BUFFER_S     # only gaps wider than this yield a silent decision
MAX_SILENT_PER_CLIP = 4
MAX_WHO_SPEAKS_PER_CLIP = 2
# Leading tokens that make a student utterance a yes/no confirmation (verify) rather than an open how-to.
VERIFY_LEADS = {"is", "are", "was", "were", "did", "do", "does", "can", "could", "should", "will", "would", "have",
                "has", "had", "am", "shall"}


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _records(root: Path) -> dict[str, dict]:
    recs: list[dict] = []
    if root.is_file():
        data = json.loads(root.read_text(encoding="utf-8"))
        recs = data if isinstance(data, list) else list(data.values())
    elif root.is_dir():
        for path in sorted(glob.glob(os.path.join(root, "*.json"))):
            try:
                with open(path, encoding="utf-8") as f:
                    rec = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            rec.setdefault("video_name", os.path.splitext(os.path.basename(path))[0])
            recs.append(rec)
    return {r.get("video_name"): r for r in recs if r.get("video_name")}


def _speaker(purpose: str) -> str:
    p = (purpose or "").lower()
    if p.startswith("student"):
        return "student"
    if p.startswith("instructor"):
        return "instructor"
    return "unknown"


def _conv_list(rec: dict) -> list[dict]:
    """Initial + per-action conversations as one time-sorted list of turns."""
    raw = list(rec.get("initial_conversation", []))
    for a in rec.get("actions", []):
        raw += a.get("conversations", [])
    turns = []
    for c in raw:
        purpose = c.get("purpose") or c.get("conversation_purpose") or ""
        text = (c.get("text") or "").strip()
        if text:
            turns.append({"t": float(c.get("start_time", 0.0) or 0.0), "end": float(c.get("end_time", 0.0) or 0.0),
                          "text": text, "speaker": _speaker(purpose), "purpose": purpose})
    turns.sort(key=lambda x: x["t"])
    return turns


def _wrong_actions(rec: dict) -> list[dict]:
    out = []
    for a in rec.get("actions", []):
        for fg in a.get("fine_grained_actions", []):
            attr = fg.get("fine_grained_action_attributes", {})
            corr = (attr.get("Action Correctness") or "").lower()
            if corr.startswith("wrong") or "incorrect" in corr:
                out.append({"onset": float(fg.get("start_time", -1.0)), "verb": (attr.get("Verb") or "").strip(),
                            "noun": (attr.get("Noun") or "").strip().replace("_", " "),
                            "explanation": (attr.get("Incorrect Action Explanation") or "").strip(),
                            "corrected_by": (attr.get("Incorrect Action Corrected by") or "").strip(),
                            "correctness": attr.get("Action Correctness")})
    return [w for w in out if w["onset"] >= 0]


def _all_actions(rec: dict) -> list[dict]:
    out = []
    for a in rec.get("actions", []):
        for fg in a.get("fine_grained_actions", []):
            attr = fg.get("fine_grained_action_attributes", {})
            onset = float(fg.get("start_time", -1.0))
            verb, noun = (attr.get("Verb") or "").strip(), (attr.get("Noun") or "").strip().replace("_", " ")
            if onset >= 0 and verb and noun:
                out.append({"onset": onset, "verb": verb, "noun": noun})
    return sorted(out, key=lambda x: x["onset"])


def _need_of_question(text: str) -> str:
    lead = (text or "").strip().lower().split()
    return "verify" if lead and lead[0].strip("',.?!") in VERIFY_LEADS else "howto"


def _duration(rec: dict) -> float:
    dur = rec.get("video_duration", {})
    return float(dur.get("seconds", 0.0) or 0.0) if isinstance(dur, dict) else 0.0


def sources(ctx) -> list[dict]:
    out = []
    for rid, rec in sorted(_records(ctx.root()).items()):
        video = Path(ctx.source["video_dir"]) / ctx.source["video_pattern"].format(video_name=rid) \
            if ctx.source["video_dir"] else None
        out.append(make_source(DATASET, rid, view="ego", video_path=str(video) if video else None,
                               audio_path=str(video) if video else None, duration_s=_duration(rec),
                               meta={"task_type": rec.get("taskType", "")}))
    return out


def native_events(ctx, src: dict) -> list[dict]:
    """Dialogue turns (speech, with speaker role) and fine-grained actions (visual, with correctness)."""
    rec = _records(ctx.root()).get(src["meta"]["native_id"]) or {}
    events = [make_event(t["t"], t["end"] or t["t"], "audio", t["text"], "native", kind="speech",
                         speaker=t["speaker"], purpose=t["purpose"]) for t in _conv_list(rec)]
    wrong = {(w["onset"], w["verb"], w["noun"]) for w in _wrong_actions(rec)}
    events += [make_event(a["onset"], None, "visual", f"{a['verb']} {a['noun']}", "native", kind="action",
                          wrong=(a["onset"], a["verb"], a["noun"]) in wrong) for a in _all_actions(rec)]
    return sorted(events, key=lambda e: (e["t0"], e["modality"]))


class Rules(RuleSet):
    """HoloAssist annotation rules (mistakes, real student questions, roles, recall, counts, action order)."""

    name = "holoassist"
    capabilities = ("procedural_mistake", "when_to_answer", "howto", "who_speaks", "recall", "count", "temporal",
                    "next_step", "negative", "verify")

    def __init__(self, recs: dict[str, dict]) -> None:
        self._recs = recs

    @classmethod
    def from_ctx(cls, ctx) -> "Rules":
        return cls(_records(ctx.root()))

    def _silent_times(self, rec: dict) -> list[float]:
        """Midpoints of the widest quiet gaps between positive events (turn and mistake onsets)."""
        pos = sorted([t["t"] for t in _conv_list(rec)] + [w["onset"] for w in _wrong_actions(rec)])
        if not pos:
            return []
        bounds = [0.0] + pos + [_duration(rec) or (pos[-1] + MIN_GAP_S)]
        gaps = [(bounds[i + 1] - bounds[i], (bounds[i] + bounds[i + 1]) / 2.0) for i in range(len(bounds) - 1)]
        gaps = sorted(((w, mid) for (w, mid) in gaps if w > MIN_GAP_S), reverse=True)
        return [mid for (_, mid) in gaps[:MAX_SILENT_PER_CLIP]]

    def clips(self, capability: str) -> list[str]:
        out = []
        for rid, rec in self._recs.items():
            turns = _conv_list(rec)
            asks = [t for t in turns if t["speaker"] == "student" and "ask questions" in t["purpose"]]
            if capability == "procedural_mistake":
                ok = bool(_wrong_actions(rec)) or any("correct the wrong action" in t["purpose"] for t in turns)
            elif capability in ("howto", "verify"):
                ok = bool(asks)
            elif capability == "who_speaks":
                ok = any(t["speaker"] == "instructor" for t in turns)
            elif capability == "when_to_answer":
                ok = bool(self._silent_times(rec))
            elif capability == "recall":
                ok = sum(1 for t in turns if t["speaker"] == "instructor") >= 2
            elif capability == "count":
                ok = len(asks) >= 2
            elif capability in ("temporal", "next_step", "negative"):
                ok = len(_all_actions(rec)) >= 3
            else:
                ok = False
            if ok:
                out.append(rid)
        return out

    def emit(self, clip_id: str) -> list[dict]:  # noqa: C901 - one rule block per question type
        rec = self._recs.get(clip_id)
        if not rec:
            return []
        turns = _conv_list(rec)
        task_type = rec.get("taskType", "")
        sid = source_id(DATASET, clip_id)
        out: list[dict] = []

        def qa(uid, skill, mode, gt, t, question="", answer="", meta=None, modality="visual"):
            out.append(make_qa(DATASET, uid=uid, source_id=sid, skill=skill, mode=mode, question=question,
                               answer=answer, question_time_s=t, evidence=(0.0, t),
                               answer_window=(t, t + 3.0) if mode == "proactive" else None,
                               required_modality=modality, gt_source=gt, generator="annotation_rules",
                               meta={"video_uid": clip_id, "task_type": task_type, **(meta or {})}))

        # 1. Proactive alerts from visually observable wrong fine-grained actions.
        for i, w in enumerate(_wrong_actions(rec)):
            desc = w["explanation"] if w["explanation"] and w["explanation"].lower() != "none" else ""
            alert = (desc or f"that {w['verb'] or 'step'} on the {w['noun'] or 'part'} isn't right").rstrip(" .")
            qa(f"ha_{clip_id}_mist_{i}", "procedural_mistake", "proactive", "native_label", w["onset"],
               answer=f"Heads up — {alert}.",
               meta={"mistake_source": "fine_grained", "correctness": w["correctness"],
                     "corrected_by": w["corrected_by"], "verb": w["verb"], "noun": w["noun"]})
        # 2. Proactive alerts from real instructor spoken corrections.
        for i, t in enumerate(turns):
            if t["speaker"] == "instructor" and "correct the wrong action" in t["purpose"]:
                qa(f"ha_{clip_id}_scorr_{i}", "procedural_mistake", "proactive", "native_label", t["t"],
                   answer=t["text"], modality="audio",
                   meta={"mistake_source": "instructor_speech", "speaker": "instructor", "purpose": t["purpose"]})
        # 3. Reactive rounds from real student questions, answered by the next instructor turn.
        for i, t in enumerate(turns):
            if not (t["speaker"] == "student" and "ask questions" in t["purpose"]):
                continue
            reply = next((n["text"] for n in turns if n["t"] > t["t"] and n["speaker"] == "instructor"), "")
            if not reply:
                continue
            qa(f"ha_{clip_id}_q_{i}", _need_of_question(t["text"]), "reactive", "native_label", t["end"] or t["t"],
               question=t["text"], answer=reply, modality="audio",
               meta={"who_speaks": "student", "purpose": t["purpose"], "role": "student_question"})
        # 4. Who-speaks rounds derived from the two-party role structure.
        instr = [t for t in turns if t["speaker"] == "instructor"]
        step = max(1, len(instr) // MAX_WHO_SPEAKS_PER_CLIP or 1)
        for i, t in enumerate(instr[::step][:MAX_WHO_SPEAKS_PER_CLIP]):
            qa(f"ha_{clip_id}_who_{i}", "who_speaks", "reactive", "derived_rule", t["end"] or t["t"],
               question="Whose voice was that just now?", answer="That was the instructor helping you.",
               modality="audio", meta={"who_speaks": "instructor", "derived": "role_from_dialogue"})
        # 6. Recall: what the instructor said earlier, asked a few turns later.
        instr = [t for t in turns if t["speaker"] == "instructor" and len(t["text"].split()) >= 4]
        for i, t in enumerate(instr[: MAX_WHO_SPEAKS_PER_CLIP * 3]):
            later = [x for x in turns if x["t"] > t["t"]]
            if not later:
                continue
            ask = later[min(3, len(later) - 1)]
            inj = ask["end"] or ask["t"]
            if inj <= t["end"]:
                continue
            qa(f"ha_{clip_id}_recall_{i}", "recall", "reactive", "derived_rule", inj,
               question="What did the instructor tell me earlier?", answer=t["text"], modality="audio",
               meta={"recalled_end_s": t["end"]})
        # 7. Count: how many questions the user has asked so far.
        asked = [t for t in turns if t["speaker"] == "student" and "ask questions" in t["purpose"]]
        for i, t in enumerate(asked):
            qa(f"ha_{clip_id}_count_{i}", "count", "reactive", "derived_rule", t["end"] or t["t"],
               question="How many questions have I asked you so far?",
               answer=f"You've asked {i + 1} question{'s' if i else ''} so far.", modality="audio",
               meta={"n_questions": i + 1})
        # 8. Temporal / next-step / not-yet negatives from the ordered fine-grained action stream.
        acts = _all_actions(rec)
        cap3 = MAX_WHO_SPEAKS_PER_CLIP * 3
        for i in range(1, min(len(acts), cap3)):
            prev, cur = acts[i - 1], acts[i]
            qa(f"ha_{clip_id}_temp_{i}", "temporal", "reactive", "derived_rule", cur["onset"],
               question=f"What did I do right before I {cur['verb'].lower()} the {cur['noun']}?",
               answer=f"You {prev['verb'].lower()} the {prev['noun']}.",
               meta={"prev": f"{prev['verb']} {prev['noun']}"})
        for i in range(len(acts) - 1):
            if i >= cap3:
                break
            cur, nxt = acts[i], acts[i + 1]
            if nxt["onset"] - cur["onset"] >= 3.0:
                qa(f"ha_{clip_id}_next_{i}", "next_step", "proactive", "derived_rule", cur["onset"] + 0.5,
                   answer=f"Next, {nxt['verb'].lower()} the {nxt['noun']}.",
                   meta={"next": f"{nxt['verb']} {nxt['noun']}"})
        half = len(acts) // 2
        for j, a in enumerate(acts[half:][:cap3]):
            ask = max(0.0, a["onset"] - 20.0)
            if ask > acts[0]["onset"] + 1.0:
                qa(f"ha_{clip_id}_neg_{j}", "negative", "reactive", "derived_rule", ask,
                   question=f"Did I already {a['verb'].lower()} the {a['noun']}?",
                   answer="No, you haven't done that yet.", meta={"future": f"{a['verb']} {a['noun']}"})
        # 5. Silent decisions in the widest quiet gaps between turns.
        for i, mid in enumerate(self._silent_times(rec)):
            qa(f"ha_{clip_id}_silent_{i}", "none", "silent", "sampled_negative", mid, modality="",
               meta={"sampled": "silent_gap"})
        return out


def rule_sets(ctx) -> list[RuleSet]:
    return [Rules.from_ctx(ctx)]
