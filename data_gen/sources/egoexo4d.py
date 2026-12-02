# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ego-Exo4D adapter: skilled activities filmed by the wearer's Aria glasses (ego) and fixed GoPros (exo).

Sources (step 1): the official train split. A take is excluded only for evaluation leakage (its uid is in a frozen
evaluation pool, or it shares a capture with such a take; list given by `sources.egoexo4d.exclude_takes`), when it
is marked dropped, or when its media is missing. Each take yields up to two views: `ego` = the 448p Aria RGB stream,
`exo` = the take's `best_exo` GoPro, else the camera the atomic-description annotators chose most often as best exo
view, else the first available camera. The frame-aligned mp4s are silent; when the take's `ego_preview.mp4` has an
audio stream (the synced Aria microphone) it is the ego audio, and the exo view reuses that take-level audio.
Both views are captioned in step 1 (exo with third-person prompt wording).

Native annotations: keysteps, expert commentary (error flags), proficiency ratings, atomic action descriptions
(added to the ego caption timeline when visible from the ego view), and an optional compact object-position index.

Step 2:
  * `Rules` (native-label questions; also used by the streaming-QA pool on the ego view): current / just-finished
    keystep, first-step recall, steps-completed count, not-yet negatives, proactive next-step and expert-commentary
    alerts, proficiency verify, object position, silent keystep gaps.
  * `generate_qa`: the Ego-Exo4D QA component = long-context QA over the take timelines (produced by the step-2
    window-QA stage) + native-label rows (per-take caps lifted, commentary alerts restated to the person by one
    model and checked faithful by another) + items styled after public benchmark task definitions (written by one
    model, solved independently and compared by the other); then the candidate gates, score >= silver,
    de-duplication, a per-(mode, skill) quota for native rows and the clip-window rule.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from omnistream import io, paths
from data_gen.sources import (RuleSet, load_prompt, load_timelines, make_event, make_qa, make_source,
                                parallel_resumable, probe_media, read_json, source_id, text_ok, track_events,
                                write_json)

DATASET = "egoexo4d"
VIEWS = ("ego", "exo")
SOURCE_DEFAULTS = {
    "root": "",                       # media root: takes.json and <take root_dir>/frame_aligned_videos/downscaled/448
    "annotations": "",                # official annotation dir (splits.json, keystep_*, expert_commentary_*, ...)
    "annotation_splits": ["train"],   # annotation files read by the native-label rules
    "exclude_takes": "",              # JSON {take_uid: [pools]} or [take_uid] of frozen evaluation pools
    "probe_workers": 32,
}
QA_DEFAULTS = {
    "seed": 20261017,
    "native_quota": 1200,             # pool quota per (mode, skill) of native-label rows
    "native_pre_factor": 1.5,         # pre-sample this multiple of the quota before the LLM restatement
    "voice_max_words": 30,
    "style_every_s": 14.0,            # one styled item per this many seconds of every track
    "max_clip_s": 240.0,              # longest training clip (2 fps, the trainer samples <= 45 frames)
    "workers": 48,
    "roles": ["generator", "verifier"],  # two different models (llm.<role>); each item uses one as writer
}
DOWNLOAD = {"method": "official CLI (egoexo) after accepting the license; annotations + 448p takes"}

FPS = 30.0                    # frame-aligned Aria video rate; turns an object-index frame number into seconds
MIN_GAP_S = 20.0              # silent decisions only in keystep gaps wider than this
STREAM_MAX_PROACTIVE = 10     # per-take caps used by the streaming-QA pool (lifted for the Ego-Exo4D component)
STREAM_MAX_SILENT = 12
# Corrective/caution phrasing that marks an expert comment as an actionable proactive alert.
CORRECTIVE = ("should have", "should be", "make sure", "be careful", "careful to", "important to", "important that",
              "don't", "do not", "avoid", "mistake", "incorrect", "wrong", "forgot", "remember to", "need to",
              "instead of", "ensure", "watch out", "not recommended")
NATIVE_CAPS = ("temporal", "procedural_mistake", "howto", "verify", "recall", "count", "negative", "next_step")


# --------------------------------------------------------------------------------------------------------------
# Sources and native annotations
# --------------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _takes(root: Path) -> dict[str, dict]:
    return {t["take_uid"]: t for t in read_json(root / "takes.json")}


def _take_dir(root: Path, take: dict) -> Path:
    return root / take["root_dir"].strip("/") / "frame_aligned_videos" / "downscaled" / "448"


def _ego_video(root: Path, take: dict) -> str | None:
    for cam, streams in (take.get("frame_aligned_videos") or {}).items():
        if not cam.lower().startswith("aria"):
            continue
        for s in streams.values():
            if (s or {}).get("readable_stream_id") == "rgb" and s.get("relative_path"):
                return str(_take_dir(root, take) / os.path.basename(s["relative_path"]))
    return None


def _exo_cams(root: Path, take: dict) -> dict[str, str]:
    out = {}
    for cam, streams in (take.get("frame_aligned_videos") or {}).items():
        if cam.lower().startswith("aria") or cam in ("collage", "best_exo"):
            continue
        for s in streams.values():
            if (s or {}).get("relative_path"):
                out[cam] = str(_take_dir(root, take) / os.path.basename(s["relative_path"]))
                break
    return out


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _load_ann(ann_dir: Path, name: str, key: str = "annotations") -> Any:
    path = ann_dir / name
    if not path.is_file():
        return {}
    data = read_json(path)
    return data.get(key, data) if isinstance(data, dict) else data


@functools.lru_cache(maxsize=None)  # annotation files are read once per process
def _atomic(ann_dir: Path) -> dict[str, list[dict]]:
    """take -> descriptions of its non-rejected annotation with the most descriptions."""
    out = {}
    for uid, anns in (_load_ann(ann_dir, "atomic_descriptions_train.json") or {}).items():
        good = [a for a in anns if not a.get("rejected") and a.get("descriptions")]
        if good:
            out[uid] = max(good, key=lambda a: len(a["descriptions"]))["descriptions"]
    return out


def _excluded(path: str) -> dict[str, str]:
    if not path:
        return {}
    data = read_json(path)
    return {u: ",".join(sorted(p)) if isinstance(p, list) else str(p) for u, p in data.items()} \
        if isinstance(data, dict) else {u: "eval_pool" for u in data}


def _probe_ok(path: str | None) -> float:
    """Duration of a readable video file (0.0 when missing / unreadable)."""
    if not path or not os.path.isfile(path) or os.path.getsize(path) <= 1024:
        return 0.0
    duration, has_video, _ = probe_media(path)
    return duration if has_video and duration > 1.0 else 0.0


def sources(ctx) -> list[dict]:
    """Per-view sessions of the eligible train takes (take accounting written to <work>/takes_audit.json)."""
    root, ann = ctx.root(), ctx.root("annotations")
    splits = read_json(ann / "splits.json")
    train = sorted(splits["split_to_take_uids"]["train"])
    takes = _takes(root)
    blocked = _excluded(ctx.source["exclude_takes"])
    if not blocked:
        ctx.log("warning: sources.egoexo4d.exclude_takes is empty; evaluation-pool takes are not excluded")
    blocked_caps = {takes[u]["capture_uid"] for u in takes if u in blocked}
    atomic = _atomic(ann)
    reasons, cand = {}, []
    for uid in train:
        t = takes.get(uid)
        if t is None:
            reasons[uid] = "not_in_takes_json"
        elif uid in blocked:
            reasons[uid] = "eval_pool_take:" + blocked[uid]
        elif t["capture_uid"] in blocked_caps:
            reasons[uid] = "eval_pool_capture"
        elif str(t.get("is_dropped")) == "True":
            reasons[uid] = "take_dropped"
        else:
            cand.append(uid)

    def probe_take(uid: str) -> dict:
        t = takes[uid]
        cams = _exo_cams(root, t)
        out: dict[str, Any] = {"ego": (_ego_video(root, t), _probe_ok(_ego_video(root, t)))}
        best = t.get("best_exo")
        order = ([best] if best in cams else []) + sorted(c for c in cams if c != best)
        first = next(((c, cams[c], d) for c in order for d in [_probe_ok(cams[c])] if d), None)
        pick, policy = first, "best_exo" if first and first[0] == best else "first_available"
        if first and first[0] != best:
            # best_exo missing: the camera the atomic-description annotators chose most often, when readable
            votes = collections.Counter((d.get("best_exo") or {}).get("cam_id") for d in atomic.get(uid, []))
            for cam, _ in votes.most_common():
                if cam and cam in cams and cam != first[0]:
                    d = _probe_ok(cams[cam])
                    if d:
                        pick, policy = (cam, cams[cam], d), "atomic_best_exo_vote"
                        break
                elif cam == first[0]:
                    break
        out["exo"], out["cam_policy"] = pick, policy
        prev = str(_take_dir(root, t) / "ego_preview.mp4")
        has_audio = os.path.isfile(prev) and os.path.getsize(prev) > 1024 and probe_media(prev)[2]
        out["audio"] = prev if has_audio else ""
        return out

    with ThreadPoolExecutor(int(ctx.source["probe_workers"])) as ex:
        probes = dict(zip(cand, ex.map(probe_take, cand)))
    rows = []
    for uid in cand:
        p, t = probes[uid], takes[uid]
        ego_ok, exo = p["ego"][1] > 0, p["exo"]
        if not ego_ok and not exo:
            reasons[uid] = "no_media_in_mirror"
            continue
        reasons[uid] = "eligible"
        common = {"take_uid": uid, "capture_uid": t["capture_uid"], "take_name": t["take_name"],
                  "scenario": t.get("parent_task_name", ""), "task": t.get("task_name", ""), "caption": True}
        if ego_ok:
            rows.append(make_source(DATASET, uid, view="ego", video_path=p["ego"][0], audio_path=p["audio"] or None,
                                    duration_s=p["ego"][1], sid_view=True,
                                    meta={**common, "cam": "aria_rgb", "prompt_set": "ego", "audio_src": p["audio"],
                                          "audio_route": "unit_audio" if p["audio"] else "no_audio_stream"}))
        if exo:
            cam, path, d = exo
            rows.append(make_source(DATASET, uid, view="exo", video_path=path, audio_path=p["audio"] or None,
                                    duration_s=d, sid_view=True,
                                    meta={**common, "cam": cam, "cam_is_best_exo": cam == t.get("best_exo"),
                                          "cam_policy": p["cam_policy"], "prompt_set": "exo", "audio_src": "",
                                          "audio_route": "take_audio_from_ego_track" if p["audio"]
                                          else "no_audio_stream"}))
    if not ctx.dry_run:
        write_json(ctx.work / "takes_audit.json",
                   {"train_takes": len(train), "take_accounting": dict(collections.Counter(
                       r.split(":")[0] for r in reasons.values())), "blocked_capture_count": len(blocked_caps),
                    "per_take": reasons})
    return rows


def native_events(ctx, src: dict) -> list[dict]:
    """Keysteps, expert commentary, proficiency and atomic descriptions of the take on the source's timeline.

    Atomic descriptions the annotator marked visible from the ego view (subject C, not unsure) are flagged
    `in_track` on the ego source: step 1 adds them to the ego caption timeline as "wearer: <text>". They are
    camera-agnostic, so they never enter the exo timeline.
    """
    ann, take, view = ctx.root("annotations"), src["meta"]["take_uid"], src["view"]
    nat = Annotations.load(ann, tuple(ctx.source["annotation_splits"]))
    events = []
    for s in nat.segments(take):
        name = (s.get("step_name") or s.get("step_description") or "").strip()
        if name:
            events.append(make_event(float(s["start_time"]), float(s.get("end_time", s["start_time"])), "visual",
                                     name, "native", kind="keystep", step_id=s.get("step_id"),
                                     essential=s.get("is_essential")))
    for block in nat.commentary.get(take, []):
        for cd in block.get("commentary_data", []):
            text = (cd.get("text") or "").strip()
            if text and float(cd.get("video_time", -1)) >= 0:
                events.append(make_event(float(cd["video_time"]), None, "visual", text, "native",
                                         kind="expert_commentary", error=bool(cd.get("error"))))
    duration = float(src.get("duration_s") or 0.0)
    for k, d in enumerate(_atomic(ann).get(take, [])):
        txt = " ".join((d.get("text") or "").split())
        if not txt or d.get("timestamp") is None:
            continue
        txt = txt[2:] if txt.startswith("C ") else txt
        ts = float(d["timestamp"])
        visible = bool(d.get("ego_visible")) and (d.get("subject") or "C") == "C" and not d.get("unsure") \
            and 0 <= ts <= duration
        events.append(make_event(round(ts, 3), round(ts, 3), "visual", f"wearer: {txt}", "native",
                                 kind="native_atomic", in_track=view == "ego" and visible, native_index=k))
    return sorted(events, key=lambda e: e["t0"])


class Annotations:
    """Native annotation tables read by the rules: keysteps, commentary, proficiency, object-position index."""

    def __init__(self, keystep: dict, commentary: dict, prof: dict, spatial: dict) -> None:
        self.keystep, self.commentary, self.prof, self.spatial = keystep, commentary, prof, spatial

    @classmethod
    @functools.lru_cache(maxsize=None)  # noqa: B019 - one table set per (dir, splits) and process
    def load(cls, ann_dir: Path, splits: tuple[str, ...]) -> "Annotations":
        keystep, commentary, prof = {}, {}, {}
        for split in splits:
            data = _load_ann(ann_dir, f"keystep_{split}.json")
            if isinstance(data, dict):
                keystep.update(data)
            data = _load_ann(ann_dir, f"expert_commentary_{split}.json")
            if isinstance(data, dict):
                commentary.update(data)
            data = _load_ann(ann_dir, f"proficiency_demonstrator_{split}.json")
            for r in data if isinstance(data, list) else []:
                if r.get("take_uid"):
                    prof[r["take_uid"]] = {"score": r.get("proficiency_score", ""),
                                           "scenario": r.get("scenario_name", "")}
        spatial = _load_ann(ann_dir, "relations_spatial_index.json", key="__self__")
        return cls(keystep, commentary, prof, spatial if isinstance(spatial, dict) else {})

    def segments(self, tid: str) -> list[dict]:
        segs = [s for s in self.keystep.get(tid, {}).get("segments", []) if float(s.get("start_time", -1)) >= 0]
        return sorted(segs, key=lambda s: float(s["start_time"]))


def _loc_phrase(cx: float, cy: float) -> str:
    """Coarse egocentric-frame location from a normalized box centre."""
    horiz = "left" if cx < 0.4 else ("right" if cx > 0.6 else "center")
    vert = "upper" if cy < 0.4 else ("lower" if cy > 0.6 else "middle")
    return f"{vert} {horiz}" if horiz != "center" else f"{vert} center"


def _seg_name(s: dict) -> str:
    return (s.get("step_name") or s.get("step_description") or "").strip()


class Rules(RuleSet):
    """Ego-Exo4D native-label rules. Candidates are placed on the ego view; the QA component re-places them."""

    name = "egoexo4d"
    capabilities = ("temporal", "procedural_mistake", "spatial", "howto", "verify", "recall", "next_step",
                    "when_to_answer", "count", "negative")

    def __init__(self, ann: Annotations, max_proactive: int = STREAM_MAX_PROACTIVE,
                 max_silent: int = STREAM_MAX_SILENT) -> None:
        self.ann, self.max_proactive, self.max_silent = ann, max_proactive, max_silent

    def _proactive_comments(self, tid: str) -> list[dict]:
        """Expert comments flagged as errors or phrased correctively; errors first, then earliest, capped."""
        out = []
        for block in self.ann.commentary.get(tid, []):
            for cd in block.get("commentary_data", []):
                text = (cd.get("text") or "").strip()
                if not text or float(cd.get("video_time", -1)) < 0:
                    continue
                is_err = bool(cd.get("error"))
                if is_err or any(k in text.lower() for k in CORRECTIVE):
                    out.append({"video_time": float(cd["video_time"]), "text": text, "mistake": is_err})
        out.sort(key=lambda x: (not x["mistake"], x["video_time"]))
        return out[: self.max_proactive]

    def clips(self, capability: str) -> list[str]:
        a = self.ann
        if capability == "temporal":
            return [t for t in a.keystep if len(a.segments(t)) >= 2]
        if capability == "procedural_mistake":
            return sorted({t for t in a.commentary if any(c["mistake"] for c in self._proactive_comments(t))})
        if capability == "howto":
            return sorted({t for t in a.commentary if any(not c["mistake"] for c in self._proactive_comments(t))})
        if capability == "verify":
            return sorted({t for t in a.prof if a.segments(t)})
        if capability in ("recall", "count", "negative"):
            return [t for t in a.keystep if len(a.segments(t)) >= 3]
        if capability in ("next_step", "when_to_answer"):
            return [t for t in a.keystep if len(a.segments(t)) >= 2]
        if capability == "spatial":
            return [t for t, v in a.spatial.items() if v.get("objects")]
        return []

    def emit(self, clip_id: str) -> list[dict]:  # noqa: C901 - one rule block per question type
        a = self.ann
        vid, sid = f"egoexo4d_{clip_id}", source_id(DATASET, clip_id, "ego")
        segs = a.segments(clip_id)
        scenario = (a.keystep.get(clip_id, {}).get("scenario") or a.spatial.get(clip_id, {}).get("scenario")
                    or a.prof.get(clip_id, {}).get("scenario", ""))
        out: list[dict] = []

        def qa(uid, skill, mode, gt, t, question="", answer="", meta=None, modality="visual"):
            out.append(make_qa(DATASET, uid=uid, source_id=sid, skill=skill, mode=mode, question=question,
                               answer=answer, question_time_s=t, evidence=(0.0, t),
                               answer_window=(t, t + 3.0) if mode == "proactive" else None,
                               required_modality=modality, gt_source=gt, generator="annotation_rules",
                               meta={"video_uid": vid, "take_uid": clip_id, "scenario": scenario, "cid": uid,
                                     **(meta or {})}))

        # Current step (inject 2 s into the segment) and just-finished step (at the boundary).
        for i, s in enumerate(segs):
            st, et = float(s["start_time"]), float(s.get("end_time", s["start_time"]))
            name = _seg_name(s)
            if not name:
                continue
            qa(f"{vid}_step{i}_cur", "temporal", "reactive", "native_label", min(et, st + 2.0),
               question="What step am I doing right now?", answer=f"{name}.",
               meta={"step_id": s.get("step_id"), "essential": s.get("is_essential")})
            if i >= 1 and _seg_name(segs[i - 1]):
                qa(f"{vid}_step{i}_prev", "temporal", "reactive", "native_label", st,
                   question="What did I just finish doing?", answer=f"{_seg_name(segs[i - 1])}.",
                   meta={"step_id": segs[i - 1].get("step_id")})
        # First-step recall (asked at the last step) and proactive next-step announcements in >= 3 s gaps.
        if len(segs) >= 3 and _seg_name(segs[0]):
            qa(f"{vid}_recall0", "recall", "reactive", "native_label", float(segs[-1]["start_time"]),
               question="What was the first step I did in this task?", answer=f"{_seg_name(segs[0])}.",
               meta={"first_step": _seg_name(segs[0])})
        n_next = 0
        for i in range(len(segs) - 1):
            if n_next >= self.max_proactive:
                break
            g0, g1 = float(segs[i].get("end_time", segs[i]["start_time"])), float(segs[i + 1]["start_time"])
            nxt = _seg_name(segs[i + 1])
            if g1 - g0 >= 3.0 and nxt:
                qa(f"{vid}_next{i}", "next_step", "proactive", "native_label", g0 + 0.5,
                   answer=f"Next, you can {nxt.lower()}.", meta={"next_step": nxt})
                n_next += 1
        # Steps completed so far.
        for i in range(2, len(segs)):
            qa(f"{vid}_count{i}", "count", "reactive", "native_label", float(segs[i]["start_time"]),
               question="How many steps have I completed so far?", answer=f"{i} steps.", meta={"steps_done": i})
        # Not-yet negatives: a later keystep asked 20 s before it starts.
        for i in range(len(segs) // 2, len(segs)):
            nm, ask = _seg_name(segs[i]), float(segs[i]["start_time"]) - 20.0
            if nm and ask > float(segs[0].get("end_time", segs[0]["start_time"])):
                qa(f"{vid}_neg{i}", "negative", "reactive", "native_label", ask,
                   question=f"Did I already {nm.lower()}?", answer="No, you haven't done that yet.",
                   meta={"future_step": nm})
        # Proactive expert-commentary alerts (procedural_mistake when flagged as error, else howto coaching).
        for j, cd in enumerate(self._proactive_comments(clip_id)):
            qa(f"{vid}_alert_{j}", "procedural_mistake" if cd["mistake"] else "howto", "proactive", "native_label",
               cd["video_time"], answer=f"Heads up — {cd['text']}",
               meta={"mistake_class": "technique" if cd["mistake"] else None, "expert_flagged": cd["mistake"]})
        # Proficiency rating, grounded at the end of the take.
        prof = a.prof.get(clip_id)
        if prof and prof.get("score") and segs:
            qa(f"{vid}_prof", "verify", "reactive", "native_label",
               float(segs[-1].get("end_time", segs[-1]["start_time"])),
               question="How would you rate how well I performed this task?",
               answer=f"Your execution looks like {prof['score']} level.", meta={"proficiency_score": prof["score"]})
        # Object position in the current view.
        for k, o in enumerate(a.spatial.get(clip_id, {}).get("objects", [])):
            name = (o.get("name") or "").strip()
            if name:
                qa(f"{vid}_spatial_{k}", "spatial", "reactive", "native_label",
                   round(float(o.get("frame", 0)) / FPS, 3), question=f"Where is the {name} right now?",
                   answer=f"The {name} is toward the {_loc_phrase(o.get('cx', 0.5), o.get('cy', 0.5))} of your view.",
                   meta={"object": name, "frame": o.get("frame"), "fps": FPS, "cx": o.get("cx"), "cy": o.get("cy"),
                         "view": "cross_view"})
        # Silent decisions in the widest keystep gaps.
        if len(segs) >= 2:
            gaps = []
            for i in range(len(segs) - 1):
                g0, g1 = float(segs[i].get("end_time", segs[i]["start_time"])), float(segs[i + 1]["start_time"])
                if g1 - g0 >= MIN_GAP_S:
                    gaps.append(((g0 + g1) / 2.0, g1 - g0))
            gaps.sort(key=lambda g: g[1], reverse=True)
            for i, (mid, _) in enumerate(gaps[: self.max_silent]):
                qa(f"{vid}_silent_{i}", "none", "silent", "sampled_negative", mid, modality="",
                   meta={"sampled": "silent_gap"})
        return out


def rule_sets(ctx) -> list[RuleSet]:
    """The streaming-QA pool uses the native rules on the ego view with the per-take caps."""
    return [Rules(Annotations.load(ctx.root("annotations"), tuple(ctx.source["annotation_splits"])))]


# --------------------------------------------------------------------------------------------------------------
# Text gate and LLM helper shared by the native restatement and the styled items
# --------------------------------------------------------------------------------------------------------------

def _chat(ctx, role: str, prompt: str, temperature: float, max_tokens: int = 2048) -> dict:
    """One user-message call; the greedy first-{ to last-} JSON object of the reply, or {}."""
    txt = ctx.llm(role).chat([{"role": "user", "content": prompt}], temperature=temperature, max_tokens=max_tokens)
    m = re.search(r"\{.*\}", txt or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def _model(ctx, role: str) -> str:
    return str(((ctx.cfg.get("llm") or {}).get(role) or {}).get("model", role))


# --------------------------------------------------------------------------------------------------------------
# Ego-Exo4D QA component: native rows
# --------------------------------------------------------------------------------------------------------------

def native_rows(ctx, tracks: dict[str, dict[str, dict]]) -> tuple[list[dict], collections.Counter]:
    """Native-label rows on the takes that have timelines, pre-sampled and restated for the person (resumable)."""
    p, st = ctx.params, collections.Counter()
    rules = Rules(Annotations.load(ctx.root("annotations"), tuple(ctx.source["annotation_splits"])),
                  max_proactive=10 ** 9, max_silent=10 ** 9)
    takes = sorted({c for cap in NATIVE_CAPS for c in rules.clips(cap)} & set(tracks))
    items = []
    for take in takes:
        views = tracks[take]
        for c in rules.emit(take):
            cid = c["meta"]["cid"]
            h = int(hashlib.sha1(cid.encode()).hexdigest(), 16)
            view = ("ego", "exo")[h % 2] if len(views) == 2 else next(iter(views))
            t = views[view]
            if c["question_time_s"] > float(t["duration_s"]) - 0.5:
                st["inject_past_media_end"] += 1
                continue
            c["source_id"] = t["source_id"]
            c["meta"].update(video_uid=f"egoexo4d_{take}_{view}", view=view, take_uid=take)
            items.append(c)
    # Pre-sample quota * factor per (mode, skill) so the restatement drops below are absorbed.
    groups = collections.defaultdict(list)
    for d in items:
        groups[(d["mode"], d["skill"])].append(d)
    items = []
    for key, ds in sorted(groups.items()):
        n = int(p["native_quota"] * p["native_pre_factor"])
        items += ds if len(ds) <= n else random.Random(f"{p['seed']}:pre:{key}").sample(ds, n)
        st[f"emitted:{key[0]}:{key[1]}"] = len(ds)
    # Expert comments are third-person narration ("Heads up — the climber ..."); the asker is the person doing the
    # task, so each is restated TO that person by one model and must be judged faithful by the other.
    conv = [d for d in items if d["mode"] == "proactive" and d["skill"] in ("howto", "procedural_mistake")]
    roles = list(p["roles"])
    if conv and not ctx.dry_run:
        voice_t, faithful_t = load_prompt("step2_egoexo_voice"), load_prompt("step2_egoexo_faithful")

        def voice(d: dict) -> dict:
            rng = random.Random(d["meta"]["cid"])
            g = roles[rng.randrange(len(roles))]
            v = rng.choice([r for r in roles if r != g])
            comment = d["answer"].replace("Heads up — ", "", 1).strip()
            w = _chat(ctx, g, voice_t.format(comment=comment), 0.3)
            r = (w.get("remark") or "").strip()
            ok = bool(w.get("ok") and r and len(r.split()) <= p["voice_max_words"] and not text_ok([], r))
            if ok and not _chat(ctx, v, faithful_t.format(comment=comment, remark=r), 0.0).get("faithful"):
                ok = False
            return {"cid": d["meta"]["cid"], "remark": r if ok else None}

        done = parallel_resumable([{"cid": d["meta"]["cid"], **d} for d in conv], "cid",
                                  ctx.work / "native_voice.jsonl", voice, workers=64)
        by_cid = {r["cid"]: r["remark"] for r in done}
        conv_ids = set(by_cid) | {d["meta"]["cid"] for d in conv}
        keep = []
        for d in items:
            if d["meta"]["cid"] in conv_ids:
                remark = by_cid.get(d["meta"]["cid"])
                if remark is None:
                    st["commentary_voice_dropped"] += 1
                    continue
                d["meta"]["native_text"] = d["answer"]
                d["answer"] = remark
                st["commentary_voice_ok"] += 1
            keep.append(d)
        items = keep
    elif conv:
        st["commentary_voice_planned"] = len(conv)
    return items, st


# --------------------------------------------------------------------------------------------------------------
# Ego-Exo4D QA component: items styled after public benchmark task definitions
# --------------------------------------------------------------------------------------------------------------

from data_gen.verify import render_facts  # noqa: E402  (facts as '+/-x.xs (channel) text' lines)

# (type, share, description, polarity): present-moment question types, incl. counting and referring questions.
QV_TYPES = [
    ("holding_what", 0.11, "what the user is holding, touching or using right now", "open"),
    ("attribute_what", 0.12, "the color, material, shape or state of a specific object in view right now", "open"),
    ("doing_now", 0.11, "what the user is doing right now", "open"),
    ("body_or_position", 0.10, "which hand/arm/leg/foot the user is using, their posture, or where they are "
                               "relative to an object right now", "open"),
    ("presence_yes", 0.10, "a yes/no question whether a specific object is in view right now; it IS there", "yes"),
    ("presence_no", 0.10, "a yes/no question whether some object is in view right now; choose an object that is "
                          "clearly implausible for this scene (so it is certainly absent)", "no"),
    ("premise_false", 0.09, "a yes/no question that states a WRONG attribute or position of something in view; the "
                            "answer corrects it", "no"),
    ("holding_no", 0.04, "a yes/no question 'am I holding a <X>?' where X is wrong; the answer says what is actually "
                         "in hand", "no"),
    ("premise_true", 0.05, "a yes/no question that states a CORRECT attribute or position of something in view", "yes"),
    ("count_how_many", 0.08, "how many of one kind of object are in view right now; ONLY if the facts state that exact "
                             "number (otherwise decline)", "open"),
    ("referring_which", 0.10, "which object the user means when they point it out by its position or relation to "
                              "another visible object (e.g. the one next to / left of / on top of X); the answer "
                              "names it", "open"),
]
PT_KINDS = ["a comment on how tiring or hard this is", "a joke to themselves", "self-talk while concentrating",
            "saying what they plan to do next, not asking", "a remark about the room, the weather or the music",
            "counting or narrating to themselves"]
# Per-view style weights (slots assigned by weighted least-served order); audiomc only on tracks with audio.
STYLE_W = {
    "ego": {"qivd": 2.5, "wearable": 3.0, "omnimmi_sg": 1.2, "omnimmi_ap": 1.2, "omnimmi_md": 0.9,
            "omnistream_mt": 0.7, "omnimmi_pa": 1.0, "omnimmi_pt": 0.8, "audiomc": 1.5},
    "exo": {"qivd": 5.0, "wearable": 1.0, "omnimmi_sg": 1.5, "omnimmi_ap": 1.2, "omnimmi_md": 0.9,
            "omnistream_mt": 0.7, "omnimmi_pa": 1.0, "omnimmi_pt": 0.8, "audiomc": 1.0},
}
# Styled item -> skill (task family via data_gen.tasks).
STYLE_SKILL = {"wearable": "recall", "omnimmi_sg": "object", "omnimmi_ap": "next_step", "omnimmi_md": "recall",
               "omnistream_mt": "recall", "omnimmi_pt": "none", "audiomc": "sound"}


def plan_slots(tracks: list[dict], every: float, seed: int) -> list[dict]:
    """One styled slot per `every` seconds of each track (>= 1); style = least-served relative to its weight."""
    slots = []
    counters = {v: collections.Counter() for v in STYLE_W}
    for t in sorted(tracks, key=lambda x: x["video_uid"]):
        dur = float(t["duration_s"])
        n = max(1, int(round(dur / every)))
        rng = random.Random(f"{seed}:{t['video_uid']}")
        w = {k: v for k, v in STYLE_W[t["view"]].items() if k != "audiomc" or t["has_audio"]}
        for i in range(n):
            style = min(sorted(w), key=lambda s: (counters[t["view"]][s] / w[s], rng.random()))
            counters[t["view"]][style] += 1
            lo, hi = dur * i / n, dur * (i + 1) / n
            slots.append({"video_uid": t["video_uid"], "style": style, "seg": [round(lo, 2), round(hi, 2)],
                          "slot": i, "seed": f"{t['video_uid']}:{i}"})
    return slots


def make_style_item(ctx, slot: dict, t: dict, events: list[dict]) -> tuple[dict | None, str]:  # noqa: C901
    """Write and independently verify one styled item. Returns (item | None, reason)."""
    p = ctx.params
    roles = list(p["roles"])
    rng = random.Random(f"{p['seed']}:{slot['seed']}")
    style, view, dur = slot["style"], t["view"], float(t["duration_s"])
    gen = roles[rng.randrange(len(roles))]
    ver = rng.choice([r for r in roles if r != gen])
    hdr = load_prompt(f"step2_egoexo_view_{view}")
    common, solve_t, same_t = (load_prompt("step2_egoexo_common"), load_prompt("step2_egoexo_solve"),
                               load_prompt("step2_egoexo_same"))
    task = load_prompt(f"step2_egoexo_task_{style}")
    lo, hi = slot["seg"]
    ev_times = [float(e["t"]) for e in events if lo <= float(e["t"]) <= hi and float(e["t"]) >= 6.0]
    if not ev_times:
        return None, "no_events_in_slot"
    tq = min(round(rng.choice(ev_times) + rng.uniform(0.5, 2.0), 2), dur - 1.0)
    window = rng.choice([20.0, 30.0, 45.0, 60.0, 90.0]) if style not in ("omnimmi_md", "omnistream_mt", "wearable") \
        else rng.choice([60.0, 90.0, 120.0])
    t0 = max(0.0, tq - window)
    base = {"style": style, "view": view, "gen_model": _model(ctx, gen), "verify_model": _model(ctx, ver)}
    if style in ("qivd", "wearable", "audiomc", "omnimmi_sg"):
        facts = render_facts(events, t0, tq, audio_only=style == "audiomc", visual_only=style == "wearable")
        if style == "qivd":
            facts = render_facts(events, max(t0, tq - 15.0), tq)
        if len(facts.splitlines()) < 2:
            return None, "too_few_facts"
        extra = {}
        if style == "qivd":
            r, acc = rng.random(), 0.0
            for qt in QV_TYPES:
                acc += qt[1]
                if r <= acc:
                    break
            extra = {"qv_type": qt[0], "qv_desc": qt[2],
                     "no_rule": {"no": '; it starts with "No" and then says what is actually there',
                                 "yes": '; it starts with "Yes"'}.get(qt[3], "")}
            base["qv_type"] = qt[0]
        w = _chat(ctx, gen, common.format(view_hdr=hdr, facts=facts) + "\n\n" + task.format(**extra), 0.7)
        q, ans = (w.get("question") or "").strip(), (w.get("answer") or "").strip()
        if not w.get("ok") or not q or not ans:
            return None, "write_declined"
        sol = _chat(ctx, ver, solve_t.format(view_hdr=hdr, facts=facts, dialogue=f"Question: {q}"), 0.0)
        b = (sol.get("answer") or "").strip()
        if sol.get("ambiguous") or not b or b.upper().startswith("UNKNOWN") or sol.get("premise_supported") is False \
                and not ans.lower().startswith("no"):
            return None, "solver_unknown"
        if not _chat(ctx, ver, same_t.format(question=q, a=ans, b=b), 0.0).get("same"):
            return None, "solver_mismatch"
        return {**base, "decision_type": "reactive", "turns": [{"t": tq, "question": q}], "answer": ans,
                "answer_t": tq, "clip_start_s": round(t0, 2), "evidence": facts, "solver_answer": b}, "ok"
    if style == "omnimmi_ap":
        nxt = [e for e in events if e["channel"] == "visual" and e.get("kind") in ("action", "native_atomic")
               and tq + 0.5 <= float(e["t"]) <= tq + 8.0]
        if not nxt:
            return None, "no_next_action"
        facts, nev = render_facts(events, t0, tq, visual_only=False), nxt[0]["text"]
        w = _chat(ctx, gen, common.format(view_hdr=hdr, facts=facts) + "\n\n" + task.format(next_event=nev), 0.7)
        q, ans = (w.get("question") or "").strip(), (w.get("answer") or "").strip()
        if not w.get("ok") or not q or not ans:
            return None, "write_declined"
        if not _chat(ctx, ver, same_t.format(question=q, a=ans, b=f"Next you will {nev}"), 0.0).get("same"):
            return None, "prediction_mismatch"
        return {**base, "decision_type": "reactive", "turns": [{"t": tq, "question": q}], "answer": ans,
                "answer_t": tq, "clip_start_s": round(t0, 2), "evidence": facts + f"\n  NEXT: {nev}"}, "ok"
    if style in ("omnimmi_md", "omnistream_mt"):
        n_turns = rng.choice([2, 2, 3]) if style == "omnimmi_md" else rng.choice([2, 3, 3, 4])
        facts = render_facts(events, t0, tq)
        if len(facts.splitlines()) < 4:
            return None, "too_few_facts"
        w = _chat(ctx, gen, common.format(view_hdr=hdr, facts=facts) + "\n\n" + task.format(n_turns=n_turns), 0.7)
        turns = w.get("turns") or []
        if not w.get("ok") or len(turns) < 2:
            return None, "write_declined"
        try:
            ats = [float(x.get("at", 0)) for x in turns]
        except (TypeError, ValueError, AttributeError):
            return None, "bad_turn_times"
        if abs(ats[-1]) > 0.01 or any(b - a < 6.0 for a, b in zip(ats, ats[1:])) or tq + ats[0] < t0 + 2.0:
            return None, "bad_turn_times"
        qs = [(x.get("question") or "").strip() for x in turns]
        ans = (turns[-1].get("answer") or "").strip()
        if not all(qs) or not ans:
            return None, "write_declined"
        dialogue = "\n".join(f"User (at {a:+.1f}s): {q}" for a, q in zip(ats, qs))
        sol = _chat(ctx, ver, solve_t.format(view_hdr=hdr, facts=facts, dialogue=dialogue), 0.0)
        b = (sol.get("answer") or "").strip()
        if sol.get("ambiguous") or not b or b.upper().startswith("UNKNOWN"):
            return None, "solver_unknown"
        if not _chat(ctx, ver, same_t.format(question=qs[-1], a=ans, b=b), 0.0).get("same"):
            return None, "solver_mismatch"
        return {**base, "decision_type": "reactive", "answer": ans, "answer_t": tq, "clip_start_s": round(t0, 2),
                "turns": [{"t": round(tq + at, 2), "question": q} for at, q in zip(ats, qs)],
                "earlier_answers": [(x.get("answer") or "").strip() for x in turns[:-1]], "evidence": facts,
                "solver_answer": b}, "ok"
    if style == "omnimmi_pa":
        t_req = round(t0 + rng.uniform(2.0, 6.0), 2)
        horizon = min(dur - 2.0, t_req + 40.0)
        facts_all = render_facts(events, t0, horizon, ref=t_req)
        if horizon - t_req < 10.0 or len(facts_all.splitlines()) < 3:
            return None, "too_few_facts"
        w = _chat(ctx, gen, common.format(view_hdr=hdr, facts=facts_all) + "\n\n" + task.format(), 0.7)
        req, alert = (w.get("request") or "").strip(), (w.get("alert") or "").strip()
        try:
            onset = t_req + float(w.get("action_start"))
        except (TypeError, ValueError):
            return None, "write_declined"
        if not w.get("ok") or not req or not alert or not (t_req + 8.0 <= onset <= horizon):
            return None, "write_declined"
        facts_at = render_facts(events, t0, onset)
        chk = _chat(ctx, ver, load_prompt("step2_egoexo_pa_check").format(facts=facts_at, t_req=t_req - onset,
                                                                          request=req), 0.0)
        if not chk.get("starts_at_0") or chk.get("before_request"):
            return None, "pa_check_failed"
        silent = rng.random() < 0.3  # "not yet": the clip ends before the action starts
        end = round(onset - rng.uniform(3.0, 6.0), 2) if silent else round(onset, 2)
        if silent and end < t_req + 4.0:
            silent, end = False, round(onset, 2)
        return {**base, "decision_type": "silent" if silent else "proactive", "pa_variant": "not_yet" if silent
                else "alert", "turns": [{"t": t_req, "question": req}], "answer": "" if silent else alert,
                "answer_t": end, "clip_start_s": round(t0, 2), "onset_s": round(onset, 2), "evidence": facts_at}, "ok"
    if style == "omnimmi_pt":
        facts, kind = render_facts(events, t0, tq), rng.choice(PT_KINDS)
        w = _chat(ctx, gen, common.format(view_hdr=hdr, facts=facts) + "\n\n" + task.format(pt_kind=kind), 0.7)
        u = (w.get("utterance") or "").strip()
        if not w.get("ok") or not u or u.endswith("?"):
            return None, "write_declined"
        if _chat(ctx, ver, load_prompt("step2_egoexo_pt_check").format(u=u), 0.0).get("needs_reply") is not False:
            return None, "pt_needs_reply"
        return {**base, "decision_type": "silent", "turns": [{"t": tq, "question": u}], "answer": "",
                "answer_t": tq, "clip_start_s": round(t0, 2), "pt_kind": kind, "evidence": facts}, "ok"
    return None, "unknown_style"


def styled_items(ctx, tracks: list[dict]) -> list[dict]:
    """Resumable styled-item generation over every slot (`<work>/style_items.jsonl`, one line per slot)."""
    p = ctx.params
    slots = plan_slots(tracks, p["style_every_s"], p["seed"])
    if ctx.dry_run:
        ctx.log(f"styled items: {len(slots)} slots planned "
                f"{dict(collections.Counter(s['style'] for s in slots))}")
        return []
    by_uid = {t["video_uid"]: t for t in tracks}
    events: dict[str, list[dict]] = {}

    def one(slot: dict) -> dict:
        t = by_uid[slot["video_uid"]]
        if slot["video_uid"] not in events:
            events[slot["video_uid"]] = track_events(t["timeline"])
        try:
            item, why = make_style_item(ctx, slot, t, events[slot["video_uid"]])
        except Exception as exc:  # noqa: BLE001 - transport errors: record the reason, keep going
            item, why = None, f"error:{type(exc).__name__}"
        if item:
            bad = text_ok([x["question"] for x in item["turns"]], item["answer"])
            if bad:
                item, why = None, bad
        rec = {"slot_id": slot["seed"], "status": why, "video_uid": t["video_uid"], "style": slot["style"]}
        if item:
            rec.update(item)
        return rec

    todo = [{"slot_id": s["seed"], **s} for s in ctx.select(slots)]
    return parallel_resumable(todo, "slot_id", ctx.work / "style_items.jsonl", one, workers=int(p["workers"]))


# --------------------------------------------------------------------------------------------------------------
# Ego-Exo4D QA component: assembly
# --------------------------------------------------------------------------------------------------------------

def _tracks(ctx) -> list[dict]:
    """Take timelines from step 1 in the generators' manifest form."""
    out = []
    for row in load_timelines(DATASET):
        meta = row.get("meta") or {}
        take, view = meta.get("take_uid") or row["source_id"].split(":")[1], row["view"]
        out.append({"video_uid": f"egoexo4d_{take}_{view}", "source_id": row["source_id"], "take_uid": take,
                    "view": view, "duration_s": float(row["duration_s"]), "has_audio": bool(row.get("audio_path")),
                    "capture_uid": meta.get("capture_uid"), "cam": meta.get("cam"), "timeline": row})
    return out


def generate_qa(ctx) -> list[dict]:
    """Ego-Exo4D QA component: window-QA rows + native rows + styled items, gated and balanced (see docstring)."""
    from data_gen import verify  # candidate gates, weighted score, keep policy, de-duplication

    p, st = ctx.params, collections.Counter()
    tracks = _tracks(ctx)
    by_take: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for t in tracks:
        by_take[t["take_uid"]][t["view"]] = t
    by_uid = {t["video_uid"]: t for t in tracks}

    # 1. long-context window-QA rows (step-2 window-QA stage) and native rows
    window_path = paths.workspace() / "data" / "step2_qa" / "window_qa" / f"{DATASET}.jsonl"
    window = list(io.read_jsonl(window_path)) if window_path.is_file() else []
    native, nst = native_rows(ctx, by_take)
    st.update(nst)
    styled = styled_items(ctx, tracks)
    if ctx.dry_run:
        ctx.log(f"window-QA rows {len(window)}, native rows {len(native)} {dict(st)}")
        return []
    cands = []
    for r in window:
        st["window_in"] += 1
        bad = text_ok([r["question"]], r["answer"])
        if bad and bad != "answer_perspective":  # generated answers may legitimately say "I don't see ..."
            st[f"window_drop:{bad}"] += 1
            continue
        r["meta"]["branch"] = "window_qa"
        cands.append(r)
    positives = collections.defaultdict(list)
    for d in native:
        d["meta"]["branch"] = "native"
        if d["mode"] != "silent":
            positives[d["meta"]["take_uid"]].append(float(d["question_time_s"]))
    cands += native

    # 2. candidate gates, score >= silver, de-duplication, native quota per (mode, skill)
    tier = {"drop": 0, "train_only": 1, "silver": 2, "gold": 3}
    kept = []
    for c in cands:
        br = c["meta"]["branch"]
        fails = verify.deterministic_verifier(c, positives.get(c["meta"].get("take_uid"), []) if br == "native"
                                              else None)
        if fails:
            st.update(f"{br}_drop:{f}" for f in fails)
            continue
        verify.score(c)
        verify.keep_policy(c)
        if tier.get(c["quality"], 0) < tier["silver"]:
            st[f"{br}_drop:below_silver"] += 1
            continue
        kept.append(c)
    kept = verify.dedup_pool(kept)
    nat = collections.defaultdict(list)
    for c in kept:
        if c["meta"]["branch"] == "native":
            nat[(c["mode"], c["skill"])].append(c)
    drop = set()
    for key, cs in sorted(nat.items()):
        if len(cs) > p["native_quota"]:
            keep_ids = {c["qa_id"] for c in random.Random(f"{p['seed']}:{key}").sample(cs, p["native_quota"])}
            drop |= {c["qa_id"] for c in cs if c["qa_id"] not in keep_ids}
            st[f"native_sampler_dropped:{key[0]}:{key[1]}"] += len(cs) - p["native_quota"]

    # 3. clip windows (the evidence must lie inside the training clip)
    out = []
    for c in kept:
        if c["qa_id"] in drop:
            continue
        br, tq, ev0 = c["meta"]["branch"], float(c["question_time_s"]), float(c["evidence"][0])
        clip_start = max(0.0, min(ev0, tq - 90.0)) if br == "window_qa" else max(0.0, tq - 90.0)
        if tq - clip_start > p["max_clip_s"]:
            if br == "window_qa":
                st[f"{br}_drop:evidence_outside_clip"] += 1
                continue
            clip_start = tq - p["max_clip_s"]
        style = {"reactive": "omnistream_st", "proactive": "proactive_native", "silent": "silent_native"}[c["mode"]]
        turns = [{"t": round(tq, 2), "question": c["question"]}] if c["mode"] == "reactive" else []
        c["meta"].update(style=style, turns=turns, clip_start_s=round(clip_start, 2), clip_end_s=round(tq, 2),
                         rewrite=True)
        out.append(c)

    # 4. styled items (independently verified while writing)
    for r in {x["slot_id"]: x for x in styled}.values():
        st["style_in"] += 1
        if r["status"] != "ok":
            st[f"style_drop:{r['status'].split(':')[0]}"] += 1
            continue
        t = by_uid.get(r["video_uid"])
        if t is None or r["answer_t"] - r["clip_start_s"] > p["max_clip_s"]:
            st["style_drop:clip_too_long"] += 1
            continue
        style, mode = r["style"], r["decision_type"]
        if style == "qivd":
            skill = "verify" if r.get("qv_type", "").startswith(("presence", "premise", "holding_no")) else "object"
        elif style == "omnimmi_pa":
            skill = "none" if mode == "silent" else "next_step"
        else:
            skill = STYLE_SKILL[style]
        tq = float(r["answer_t"])
        meta = {k: r[k] for k in r if k not in ("status", "video_uid", "turns", "answer", "decision_type")}
        meta.update(branch="style", video_uid=r["video_uid"], take_uid=t["take_uid"], view=t["view"],
                    turns=r["turns"], clip_start_s=r["clip_start_s"], clip_end_s=round(tq, 2), rewrite=False)
        out.append(make_qa(DATASET, uid=r["slot_id"], source_id=t["source_id"], skill=skill, mode=mode,
                           question=r["turns"][-1]["question"], answer=r["answer"], question_time_s=tq,
                           evidence=(r["clip_start_s"], tq),
                           answer_window=(tq, tq + 3.0) if mode == "proactive" else None,
                           required_modality="audio" if style == "audiomc" else ("" if mode == "silent" else "visual"),
                           gt_source="synthetic_verified", origin="llm", generator="egoexo_styled", meta=meta))

    # 5. stable item ids
    for it in out:
        take, view = it["meta"]["take_uid"], it["meta"].get("view") or it["source_id"].rsplit(":", 1)[-1]
        qtext = " ".join(x["question"] for x in it["meta"].get("turns") or [])
        src = it["meta"].get("cid") or it["qa_id"].split(":", 1)[1]
        it["meta"]["item_id"] = f"egoexo_{view}_{take}_{hashlib.sha1((src + qtext).encode()).hexdigest()[:10]}"
    out.sort(key=lambda x: x["meta"]["item_id"])
    write_json(ctx.work / "items.report.json",
               {"items": len(out), "by_branch": dict(collections.Counter(x["meta"]["branch"] for x in out)),
                "by_view": dict(collections.Counter(x["meta"]["view"] for x in out if x["meta"].get("view"))),
                "by_mode": dict(collections.Counter(x["mode"] for x in out)), "stats": dict(st)})
    return out
