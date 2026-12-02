# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Ego4D adapter: egocentric daily-life video, three parts of the released collection.

  * live sessions: Ego4D recordings captioned in step 1 (verified visual / audio timelines); step 2 generates
    long-context spoken questions over the complete timeline (window-QA stage, generator and verifier are different
    models) and the streaming-QA pool adds deterministic count / not-yet negative questions over the timeline's
    actions and silent decisions between question times;
  * conversations: real camera-wearer questions from the Ego4D audio-visual diarization (AVD) annotations,
    transcribed and normalized to assistant-directed questions with causal answers in step 1 (`avd` stage);
  * video windows: offline QA over verified captions of 90 s windows (describe / action / temporal / object /
    sound), with a support judge and a strict second judge (section below).

Sources: the recordings listed in `sources.ego4d.sessions` (captioned) plus the AVD recordings (not captioned),
minus `sources.ego4d.exclude_videos` (held-out benchmark videos).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable

from omnistream import io, llm, paths
from data_gen.sources import load_prompt, make_qa, write_json
# Strict-judge rules shared with step 6 (one implementation in data_gen/verify.py).
from data_gen.verify import (HEDGE_RE as VW_HEDGE_RE, IMMEDIATE_RE as VW_IMMEDIATE_RE,  # noqa: E402
                               META2_RE as VW_META2_RE, NEG_RE as VW_NEG_RE, SIMILE_RE as VW_SIMILE_RE,
                               SOUND_RE as VW_SOUND_RE, SPAN_RE as VW_SPAN_RE, STOP as VW_CONTENT_STOP,
                               STRICT_KEYS as VW_STRICT_KEYS, TIME_WORDS as VW_TIME_WORDS,
                               action_repeat as _vw_action_repeat, content as _vw_content,
                               degenerate_options as _vw_degenerate_options, find_line as _vw_find_line,
                               hedge_only_terms as _vw_hedge_only_terms, hedged_sound as _vw_hedged_sound,
                               needs_strict_judge as _vw_needs_judge, sound_check as _vw_sound_check,
                               sound_premise_repeat as _vw_sound_premise_repeat, stem as _vw_stem,
                               temporal_check as _vw_temporal_check)

# --- Ego4D video windows: QA over verified captions of 90 s windows (paper step 2) ---
#
# Offline general video-QA items over 90 s Ego4D windows whose 10 s chunks were captioned and verified in step 1.
# Visual evidence comes only from chunks whose deletion-only verification was accepted; a sound claim of the
# chunk audio pass is kept only when the independent full-window audio review of the same 10 s bin agrees.
#
#   1. evidence per window, window selection round-robin over parent videos, one task per window by scarcity
#   2. the generator writes one QA pair per candidate from the evidence only; a second call judges that every
#      claim is supported (2 attempts, the retry sees the rejection reason)
#   3. survivor pool: phrase gates, exact-duplicate removal, first selection to the task quotas (new parents first)
#   4. strict second judge (+ located-line temporal and sound checks); failing rows are dropped, never rewritten;
#      each task quota is back-filled from passing spares (new parents first) and never over-filled
#
# Inputs (step 1, under ${OMNISTREAM_WORKSPACE}/data/step1_annotation/captions): `units.jsonl` (90 s caption units:
# unit_uid, source_id "ego4d:<video_uid>", dataset, raw_video_path, start_s, end_s, duration_s) and per unit
# `windows/<unit_uid>/` with `qwen_observations.json` (chunks with the raw audio pass, the full-window audio review),
# `deletion_edit_summary.json` and `cases/chunk_NN/{status.json, verified.json}` from the deletion-only verification.
# Decontamination against evaluation benchmarks and cutting / checking the window clips happen at export; the
# optional `vw_exclude_parents` list drops parent videos before selection.

VW_QA_DEFAULTS: dict[str, Any] = {
    # Final rows per task after the strict judge; shortfalls are not filled from other tasks.
    "vw_task_targets": {"describe": 1487, "action": 1063, "temporal": 638, "object": 637, "sound": 425},
    # Candidates per task (over-generated so judge drops still leave every quota full).
    "vw_candidate_targets": {"describe": 1900, "action": 1450, "temporal": 900, "object": 850, "sound": 600},
    # First (pre-strict) selection size; its describe share absorbs shortfalls of the other tasks.
    "vw_total_rows": 4250,
    # A window must be at least this long and have this many verified, non-empty visual chunks.
    "vw_min_window_s": 85.0,
    "vw_min_visual_chunks": 6,
    # Seed of the selection / prompt / back-fill random streams.
    "vw_seed": 20260928,
    # Generator call: temperature, reasoning effort and token budget; the support judge uses temperature 0.
    "vw_gen_temperature": 0.3,
    "vw_gen_effort": "low",
    "vw_judge_effort": "medium",
    "vw_max_tokens": 3000,
    # Strict judge call: temperature 0, seed 0, high effort with a medium-effort fallback from the third attempt.
    "vw_strict_max_tokens": 12000,
    "vw_strict_effort": "high",
    "vw_strict_retry_effort": "medium",
    # LLM role of the support and strict judges (the released data used the generator model for both).
    "vw_judge_role": "generator",
    # Concurrent LLM requests.
    "vw_workers": 128,
    # Optional file (JSON list or one id per line) of parent video uids to drop before selection.
    "vw_exclude_parents": "",
}

VW_TASK_ORDER = ("sound", "temporal", "object", "action", "describe")
VW_DESCRIBE_QUESTIONS = ["Describe what happens in this video."] * 6 + [
    "What is happening in this video? Describe it.",
    "Give a short description of this video.",
    "Summarize what the person does in this video.",
]
VW_META_RE = re.compile(r"\b(caption|captions|evidence|chunk|chunks|timestamp|transcript|annotat\w*|metadata|"
                        r"the description|described as|according to|as noted|frame \d|segment \d)\b", re.I)
VW_TIME_RE = re.compile(r"\b\d+(\.\d+)?\s*(s|sec|secs|seconds?)\b|\[\d", re.I)
# Artifacts a 90 s clip viewer cannot use (time references, caption-speak, non-answers, black-frame clips).
VW_BAD_RE = re.compile(r"\bseconds?\b|\bminutes?\b|\bsegments?\b|\bobserv\w*|"
                       r"\b(first|last|final|opening|second|third) (few|ten|twenty|thirty|\d+)\b|"
                       r"\b(words?|speech)\b[^.]{0,40}\b(not (given|provided|specified|stated|known)|unclear|unknown)|"
                       r"\bno (specific )?words\b|\bnot (given|specified|stated|mentioned|reported|provided)\b|"
                       r"\b(dark|black) frames\b|no visible environment", re.I)
VW_AGREE_STOP = set("""a an the of and or to in on at by with from into onto for as is are was were be been being it its
this that these those some any very more most less few series sound sounds noise noises audio audible occur occurs
occurring brief briefly short low high soft loud faint quiet distant close nearby background intermittent
intermittently continuous constant repeated repeating occasional occasionally sharp light heavy small large one two
several multiple followed then while during like similar possibly likely probably type kind which who what there
their they he she also slight slightly moderate rapid quick quickly""".split())
VW_BLACK_RE = re.compile(r"\b(black|dark|blank|no visible|obscured|completely blurred)\b", re.I)
VW_ASCII = {"‑": "-", "‐": "-", "–": "-", "—": " - ", "‘": "'", "’": "'",
            "“": '"', "”": '"', " ": " ", "…": "..."}


def _vw_params(ctx: Any) -> dict[str, Any]:
    return {**VW_QA_DEFAULTS, **{k: v for k, v in (getattr(ctx, "params", None) or {}).items()
                                 if k in VW_QA_DEFAULTS}}


def _vw_rng(seed: int, *parts: Any) -> random.Random:
    """Independent `Random` seeded from SHA-256 of `(seed, *parts)`."""
    digest = hashlib.sha256("|".join((str(seed),) + tuple(str(p) for p in parts)).encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


# --- step 1: evidence per window, selection, task assignment ---


def _vw_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 2 and w not in VW_AGREE_STOP}


def _vw_stems(ws: set[str]) -> set[str]:
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in ws}


def _vw_agree(claim_text: str, review_text: str) -> bool:
    """A chunk audio claim agrees with the independent audio review when they share >= 2 content stems."""
    return len(_vw_stems(_vw_words(claim_text)) & _vw_stems(_vw_words(review_text))) >= 2


def _vw_fmt_t(a: float, b: float) -> str:
    return f"[{a:.0f}-{b:.0f}s]"


def _vw_conf(item: dict[str, Any]) -> float:
    return item.get("confidence") if item.get("confidence") is not None else 1


def _vw_visual_lines(v: dict[str, Any], c0: float) -> list[str]:
    """Render one verified visual chunk (scene / actions / objects / other people) as evidence lines."""
    out = []
    if v.get("scene"):
        out.append(f"{_vw_fmt_t(c0, c0 + 10)} scene: {v['scene']}")
    for a in v.get("actions", []):
        if a.get("description") and _vw_conf(a) >= 0.5:
            s = c0 + float(a.get("start_offset_s", 0) or 0)
            e = c0 + float(a.get("end_offset_s", 10) or 10)
            out.append(f"{_vw_fmt_t(s, e)} action ({a.get('actor', 'wearer')}): {a['description']}")
    objs = [f"{o['name']} ({o['state_or_location']})" if o.get("state_or_location") else o["name"]
            for o in v.get("objects", []) if o.get("name") and _vw_conf(o) >= 0.5]
    if objs:
        out.append(f"{_vw_fmt_t(c0, c0 + 10)} objects: " + "; ".join(objs))
    for p in v.get("people", []):
        if p.get("person") != "wearer" and p.get("description"):
            out.append(f"{_vw_fmt_t(c0, c0 + 10)} person ({p['person']}): {p['description']}")
    return out


def _vw_read(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _vw_window_evidence(unit: dict[str, Any], wdir: Path, p: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Evidence block and counts for one caption unit, or (None, drop reason)."""
    if float(unit["duration_s"]) < float(p["vw_min_window_s"]):
        return None, "short_window"
    try:
        obs = _vw_read(wdir / "qwen_observations.json")
    except (OSError, ValueError):
        return None, "obs_unreadable"
    try:
        summary = _vw_read(wdir / "deletion_edit_summary.json")
    except (OSError, ValueError):
        return None, "no_visual_verification"
    if summary.get("status") != "complete":
        return None, "visual_verification_incomplete"
    review = {c["chunk_id"]: c for c in (obs.get("audio_sequence_review") or {}).get("chunks", [])}
    lines: list[tuple[float, int, str]] = []
    n_vis = n_sound = n_act = n_obj = 0
    act_chunks: set[int] = set()
    for ch in obs.get("chunks", []):
        i, c0 = int(ch["chunk_id"]), float(ch["start_s"])
        case = wdir / "cases" / f"chunk_{i:02d}"
        try:
            v = _vw_read(case / "verified.json") if _vw_read(case / "status.json").get("status") == "accepted" else None
        except (OSError, ValueError):
            v = None
        if v is not None:
            empty = not v.get("actions") and not v.get("objects")
            if not (empty or (VW_BLACK_RE.search(v.get("scene", "")) and not v.get("actions"))):
                n_vis += 1
                lines += [(c0, 0, x) for x in _vw_visual_lines(v, c0)]
                acts = [a for a in v.get("actions", []) if a.get("description")]
                n_act += len(acts)
                if acts:
                    act_chunks.add(i)
                n_obj += len(v.get("objects", []))
        # audio: keep a chunk claim only if the independent full-window audio review of the same bin agrees
        r = review.get(i) or {}
        rtext = " ".join([r.get("acoustic_summary", "")] + list(r.get("source_hypotheses", []) or []))
        a = ch.get("audio") or {}
        for s in a.get("sounds", []):
            ctext = s.get("description", "") + " " + " ".join(s.get("candidate_sources", []) or [])
            if (s.get("confidence") or 0) >= 0.6 and (r.get("confidence") or 0) >= 0.5 and _vw_agree(ctext, rtext):
                ss = c0 + float(s.get("start_offset_s", 0) or 0)
                ee = c0 + float(s.get("end_offset_s", 10) or 10)
                src = ", ".join((s.get("candidate_sources") or [])[:2])
                lines.append((c0, 1, f"{_vw_fmt_t(ss, ee)} sound: {s['description']}"
                              + (f" (likely: {src})" if src else "")))
                n_sound += 1
        for amb in a.get("ambient", []):
            if isinstance(amb, str) and _vw_agree(amb, rtext):
                lines.append((c0, 2, f"{_vw_fmt_t(c0, c0 + 10)} ambient sound: {amb}"))
        if a.get("speech") and r.get("speech"):
            spk = sorted({sp.get("speaker", "someone") for sp in a["speech"]})
            lines.append((c0, 3, f"{_vw_fmt_t(c0, c0 + 10)} speech is heard (speaker: {', '.join(spk)}; "
                                 "words not given)"))
    if n_vis < int(p["vw_min_visual_chunks"]):
        return None, "too_few_visual_chunks"
    lines.sort(key=lambda x: (x[0], x[1]))
    source_id = unit["source_id"]
    start, dur = float(unit["start_s"]), float(unit["duration_s"])
    return {"window_uid": unit["unit_uid"], "source_id": source_id, "parent": source_id.split(":", 1)[1],
            "raw_video_path": unit["raw_video_path"], "start_s": round(start, 3), "dur_s": round(dur, 3),
            "end_s": round(float(unit.get("end_s", start + dur)), 3), "evidence": "\n".join(x[2] for x in lines),
            "n_vis_chunks": n_vis, "n_actions": n_act, "n_action_chunks": len(act_chunks), "n_objects": n_obj,
            "n_sound": n_sound, "visual_evidence": "deletion_only_verified",
            "audio_evidence": "audio_review_agreement_filtered"}, "ok"


def _vw_id_set(path: str) -> set[str]:
    """Ids from a JSON list file or a one-id-per-line text file."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        return {str(x) for x in json.loads(text)}
    except ValueError:
        return {line.strip() for line in text.splitlines() if line.strip()}


def _vw_windows(ctx: Any, p: dict[str, Any], captions: Path) -> tuple[list[dict[str, Any]], collections.Counter]:
    """Eligible windows: Ego4D caption units (optionally restricted to the `windows` manifest) with evidence."""
    drops: collections.Counter = collections.Counter()
    units_path = captions / "units.jsonl"
    if not units_path.is_file():
        ctx.log(f"video windows: no caption units at {units_path}")
        return [], drops
    units = [u for u in io.read_jsonl(units_path) if u.get("dataset") == "ego4d"]
    manifest = (getattr(ctx, "source", None) or {}).get("windows")
    if manifest:
        wanted = list(io.read_jsonl(manifest))
        uids = {str(w["window_uid"]) for w in wanted if w.get("window_uid")}
        starts = collections.defaultdict(list)
        for w in wanted:
            starts[str(w["video_uid"])].append(float(w["start_s"]))
        units = [u for u in units if u["unit_uid"] in uids or any(
            abs(float(u["start_s"]) - s) <= 0.5 for s in starts.get(u["source_id"].split(":", 1)[1], ()))]
    def evidence(u: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        try:
            return _vw_window_evidence(u, captions / "windows" / u["unit_uid"], p)
        except Exception as e:  # noqa: BLE001 - a malformed window is dropped with its reason
            return None, "error:" + type(e).__name__

    found = llm.parallel_map(evidence, units, 16)
    excluded = _vw_id_set(p["vw_exclude_parents"]) if p["vw_exclude_parents"] else set()
    out = []
    for win, why in found:
        drops[why] += 1
        if win is None:
            continue
        if win["parent"] in excluded:
            drops["excluded_parent"] += 1
        elif not os.path.exists(win["raw_video_path"]):
            drops["missing_raw_video"] += 1
        else:
            out.append(win)
    return out, drops


VW_TASK_OK: dict[str, Callable[[dict[str, Any]], bool]] = {
    "sound": lambda w: w["n_sound"] >= 2,
    "temporal": lambda w: w["n_action_chunks"] >= 3,
    "object": lambda w: w["n_objects"] >= 4,
    "action": lambda w: w["n_actions"] >= 2,
    "describe": lambda w: True,
}


def _vw_select(windows: list[dict[str, Any]], p: dict[str, Any]) -> list[dict[str, Any]]:
    """Order windows round-robin over shuffled parents (richest first) and give each one task by scarcity."""
    if not windows:
        return []
    rng = _vw_rng(p["vw_seed"], "select")
    by_parent: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for w in windows:
        by_parent[w["parent"]].append(w)
    for parent in by_parent:
        rng.shuffle(by_parent[parent])
        by_parent[parent].sort(key=lambda w: -(w["n_vis_chunks"] + min(w["n_sound"], 3)))
    parents = sorted(by_parent)
    rng.shuffle(parents)
    order = []
    for rnd in range(max(len(v) for v in by_parent.values())):
        order += [by_parent[parent][rnd] for parent in parents if rnd < len(by_parent[parent])]
    left = dict(p["vw_candidate_targets"])
    cands = []
    for w in order:
        if not any(left.values()):
            break
        for task in VW_TASK_ORDER:
            if left.get(task, 0) > 0 and VW_TASK_OK[task](w):
                left[task] -= 1
                cands.append(dict(w, task=task, cid=f"{w['window_uid']}__{task}"))
                break
    return cands


# --- step 2: generation with a support judge ---


def _vw_call(client: Any, prompt: str, *, system: str | None = None, temperature: float = 0.0,
             effort: str = "low", max_tokens: int = 3000, seed: int | None = None,
             ok: Callable[[dict[str, Any]], bool] | None = None, retry_effort: str | None = None) -> dict[str, Any]:
    """One JSON-returning chat call with up to 4 attempts; `{"_error": ...}` when every attempt fails."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    last = None
    for attempt in range(4):
        kwargs: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature,
                                  "reasoning_effort": retry_effort if retry_effort and attempt >= 2 else effort}
        if seed is not None:
            kwargs["seed"] = seed
        try:
            text = client.chat(messages, **kwargs) or ""
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                j = json.loads(m.group(0))
                if ok is None or ok(j):
                    return j
                last = "bad_keys"
            else:
                last = "no_json"
        except Exception as e:  # noqa: BLE001 - transport and parse errors are retried
            last = repr(e)[:200]
            time.sleep(2 * (attempt + 1))
    return {"_error": last}


def _vw_det_check(task: str, q: str, a: str) -> str:
    """Deterministic format gate; returns a reason string or ''."""
    if not q or not a:
        return "empty"
    if VW_META_RE.search(q) or VW_META_RE.search(a):
        return "meta_word"
    if VW_BAD_RE.search(q) or VW_BAD_RE.search(a):
        return "bad_phrase"
    if VW_TIME_RE.search(q) or VW_TIME_RE.search(a):
        return "explicit_time"
    if '"' in a or "“" in a:
        return "quote_in_answer"
    if sum(ord(c) < 128 for c in q + a) < 0.98 * len(q + a):
        return "non_ascii"
    n = len(a.split())
    if task == "describe" and not 25 <= n <= 160:
        return "describe_len"
    if task != "describe" and not 3 <= n <= 70:
        return "answer_len"
    if task != "describe" and not q.rstrip().endswith("?"):
        return "question_mark"
    if len(q.split()) > 40:
        return "question_len"
    return ""


def _vw_generate(c: dict[str, Any], gen: Any, judge: Any, p: dict[str, Any], prompts: dict[str, str]) -> dict[str, Any]:
    """Write one QA pair for a candidate (2 attempts) and judge its support; returns the generation record."""
    rng = _vw_rng(p["vw_seed"], "gen", c["cid"])
    fixed_q = VW_DESCRIBE_QUESTIONS[rng.randrange(len(VW_DESCRIBE_QUESTIONS))] if c["task"] == "describe" else None
    feedback, res, att = "", {}, 0
    for att in range(2):
        prompt = (f"OBSERVATIONS (video is {c['dur_s']:.0f} s long):\n{c['evidence']}\n\nTASK: "
                  + prompts[f"task_{c['task']}"].format(q=fixed_q) + feedback)
        g = _vw_call(gen, prompt, system=prompts["system"], temperature=p["vw_gen_temperature"],
                     effort=p["vw_gen_effort"], max_tokens=p["vw_max_tokens"], seed=rng.randrange(1 << 30))
        if "_error" in g:
            res = {"status": "error", "error": g["_error"]}
            continue
        q = fixed_q or str(g.get("question", "")).strip()
        a = str(g.get("answer", "")).strip()
        why = _vw_det_check(c["task"], q, a)
        if why:
            res = {"status": "bad_format", "why": why, "question": q, "answer": a}
            feedback = f"\n\nA previous attempt was rejected ({why}). Follow every rule."
            continue
        j = _vw_call(judge, prompts["judge"].replace("{ev}", c["evidence"]).replace("{q}", q).replace("{a}", a),
                     effort=p["vw_judge_effort"], max_tokens=p["vw_max_tokens"])
        okj = j.get("supported") is True and j.get("answerable") is True and j.get("no_speech_quote") is not False
        res = {"status": "ok" if okj else ("error" if "_error" in j else "unsupported"), "question": q,
               "answer": a, "judge": j}
        if okj:
            break
        feedback = (f"\n\nA previous attempt was rejected by a fact checker: {j.get('reason', '')}. "
                    "Stay strictly within the observations.")
    return {"cid": c["cid"], "task": c["task"], "attempts": att + 1, **res}


# --- step 3: survivor pool and first quota selection ---


def _vw_clean(s: str) -> str:
    """ASCII-normalize punctuation and say "camera wearer" instead of the bare caption term "wearer"."""
    for k, v in VW_ASCII.items():
        s = s.replace(k, v)
    s = re.sub(r"\b(the|The) wearer\b", r"\1 camera wearer", s)
    s = re.sub(r"\bwearer's\b", "camera wearer's", s).replace("camera camera", "camera")
    return re.sub(r"\s+", " ", s).strip()


def _vw_norm_text(s: str) -> str:
    s = s.lower().replace("‑", "-").replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _vw_pool(cands: list[dict[str, Any]], gens: dict[str, dict[str, Any]],
             drops: collections.Counter) -> list[dict[str, Any]]:
    """Accepted generations after the phrase gates and exact-duplicate removal, with strict-judge flags."""
    seen, out = set(), []
    for c in cands:
        g = gens.get(c["cid"])
        if g is None:
            drops["not_generated"] += 1
            continue
        if g.get("status") != "ok":
            drops[f"gen_{g.get('status')}"] += 1
            continue
        q, a = _vw_clean(g["question"]), _vw_clean(g["answer"])
        if VW_BAD_RE.search(q + " " + a) or VW_META_RE.search(q + " " + a) or VW_TIME_RE.search(q + " " + a):
            drops["phrase_gate"] += 1
            continue
        key = _vw_norm_text(q) + "|" + _vw_norm_text(a)
        if key in seen:
            drops["dup_qa"] += 1
            continue
        seen.add(key)
        a = a[0].upper() + a[1:]
        out.append({**c, "question": q, "answer": a, "gen": g, "needs_judge": _vw_needs_judge(c["task"], a),
                    "action_repeat": _vw_action_repeat(q, a)})
    return out


def _vw_first_selection(pool: list[dict[str, Any]], p: dict[str, Any]) -> set[str]:
    """Pre-strict selection: fill each task quota preferring unused parents; describe absorbs shortfalls."""
    rng = _vw_rng(p["vw_seed"], "final")
    targets = p["vw_task_targets"]
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in pool:
        by_task[r["task"]].append(r)
    for t in by_task:
        rng.shuffle(by_task[t])
    used: collections.Counter = collections.Counter()
    chosen: list[dict[str, Any]] = []
    chosen_cids: set[str] = set()

    def take(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
        got = []
        for rnd in range(64):
            for r in rows:
                if len(got) >= n:
                    return got
                if r["cid"] not in chosen_cids and used[r["parent"]] == rnd:
                    got.append(r)
                    chosen_cids.add(r["cid"])
                    used[r["parent"]] += 1
        return got

    short = 0
    for t in VW_TASK_ORDER:
        n = targets[t] + (short if t == "describe" else 0)
        got = take(by_task[t], n)
        short += targets[t] - len(got) if t != "describe" else 0
        chosen += got
    if len(chosen) < int(p["vw_total_rows"]):  # describe also short: back-fill from any task
        chosen += take([r for t in by_task for r in by_task[t]], int(p["vw_total_rows"]) - len(chosen))
    return chosen_cids


# --- step 4: strict second judge and back-fill ---


def _vw_temporal_located_ok(j: dict[str, Any]) -> bool:
    return all(isinstance(j.get(k), str) for k in ("earlier_line", "later_line"))


def _vw_sound_located_ok(j: dict[str, Any]) -> bool:
    return (isinstance(j.get("sound_line"), str) and isinstance(j.get("ties_to_event"), bool)
            and isinstance(j.get("event_line"), str))


def _vw_strict_reasons(r: dict[str, Any], verdict: dict[str, Any], verdict_t: dict[str, Any],
                       verdict_s: dict[str, Any]) -> list[str]:
    """Rejection reasons for a pool row ([] = keep)."""
    q, a, task = r["question"], r["answer"], r["task"]
    if r["action_repeat"]:
        return ["det_action_repeat"]
    if VW_META2_RE.search(q + " " + a):
        return ["det_meta_phrase"]
    if task == "temporal" and _vw_degenerate_options(q):
        return ["det_degenerate_options"]
    if not r["needs_judge"]:
        return []
    v = verdict.get(r["cid"])
    if v is None or "_error" in v["judge"]:
        return ["judge_missing_or_error"]
    why = [f"judge_{k}" for k in VW_STRICT_KEYS if v["judge"].get(k) is not True]
    if task in ("temporal", "sound") and VW_NEG_RE.search(a):
        why.append("det_negative_answer")
    if _vw_hedged_sound(task, q, a):
        why.append("det_hedged_sound")
    if task in ("sound", "describe"):
        sents = re.split(r"(?<=[.!?])\s+", q + " " + a)
        if _vw_hedge_only_terms(r["evidence"], " ".join(x for x in sents if VW_SOUND_RE.search(x))):
            why.append("det_hedge_only_term")
    if task == "sound" and _vw_sound_premise_repeat(q, a):
        why.append("det_sound_premise_repeat")
    for kind, vt in (("temporal", verdict_t), ("sound", verdict_s)):
        if task == kind and not why:
            t = vt.get(r["cid"])
            why += ["judge_missing_or_error"] if t is None else ([t["why"]] if t["why"] else [])
    return why


def _vw_backfill(pool: list[dict[str, Any]], chosen_cids: set[str], reasons: dict[str, list[str]],
                 p: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep passing pre-selected rows up to each task quota, then back-fill from passing spares (new parents
    first). A task is never over-filled from another task's rows."""
    ok_by_task: dict[str, tuple[list, list]] = collections.defaultdict(lambda: ([], []))
    for r in pool:
        if not reasons[r["cid"]]:
            ok_by_task[r["task"]][0 if r["cid"] in chosen_cids else 1].append(r)
    used = collections.Counter(r["parent"] for t in ok_by_task for r in ok_by_task[t][0])
    rng = _vw_rng(p["vw_seed"], "strict_backfill")
    chosen = []
    for t in VW_TASK_ORDER:
        cur, spare = ok_by_task[t]
        cur = cur[: p["vw_task_targets"][t]]
        need = p["vw_task_targets"][t] - len(cur)
        rng.shuffle(spare)
        got: list[dict[str, Any]] = []
        got_ids: set[str] = set()  # cids are unique, so this is the reference's `r not in got`
        for rnd in range(64):
            for r in sorted(spare, key=lambda x: used[x["parent"]]):
                if len(got) >= need:
                    break
                if r["cid"] not in got_ids and used[r["parent"]] == rnd:
                    got.append(r)
                    got_ids.add(r["cid"])
                    used[r["parent"]] += 1
        chosen += [dict(r, selected="first_selection") for r in cur] + [dict(r, selected="backfill") for r in got]
    return chosen


# --- driver ---


def _vw_shard_file(work: Path, name: str, ctx: Any) -> Path:
    n = int(getattr(ctx, "num_shards", 1) or 1)
    return work / (f"{name}.jsonl" if n <= 1 else f"{name}.shard{int(ctx.shard):03d}-of-{n:03d}.jsonl")


def _vw_map(rows: list[dict[str, Any]], work: Path, name: str, ctx: Any, fn: Callable[[dict[str, Any]], Any],
            workers: int, retry: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, dict[str, Any]]:
    """Resumable threaded map keyed by `cid` (the `omnistream.io.resumable_map` contract, with a thread pool for
    I/O-bound LLM calls). Results of all shard files of `name` count as done, except records for which `retry` is
    true (failed judge calls are retried on the next run). New results are appended as each batch finishes;
    `fn` returning None leaves the row undone. Returns the latest record per cid."""
    done: dict[str, dict[str, Any]] = {}
    for path in sorted(work.glob(f"{name}*.jsonl")):
        for rec in io.read_jsonl(path):
            done[rec["cid"]] = rec
    todo = [r for r in rows if r["cid"] not in done or (retry is not None and retry(done[r["cid"]]))]
    if not todo:
        return done
    out = _vw_shard_file(work, name, ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, workers) * 2
    with open(out, "a", encoding="utf-8") as handle:
        for i in range(0, len(todo), step):
            for rec in llm.parallel_map(fn, todo[i:i + step], workers):
                if rec is not None:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[rec["cid"]] = rec
            handle.flush()
    return done


def _vw_qa(r: dict[str, Any], verdicts: dict[str, dict[str, Any]], gen_model: str, judge_model: str) -> dict[str, Any]:
    start, dur, end = float(r["start_s"]), float(r["dur_s"]), float(r["end_s"])
    strict = {k: {f: v for f, v in verdicts[k][r["cid"]].items() if f not in ("cid", "task")}
              for k in ("judge", "temporal", "sound") if r["cid"] in verdicts[k]}
    return make_qa(
        "ego4d", uid=r["cid"], source_id=r["source_id"], skill=r["task"], mode="reactive", question=r["question"],
        answer=r["answer"], question_time_s=end, evidence=[start, end], generator="video_windows",
        gt_source="synthetic_verified", origin="llm", required_modality="audio" if r["task"] == "sound" else "visual",
        meta={"window_uid": r["window_uid"], "video_uid": r["parent"], "raw_video_path": r["raw_video_path"],
              "window_start_s": start, "window_end_s": end, "window_duration_s": dur, "question_offset_s": dur,
              "offline_question": True, "task": r["task"], "evidence_text": r["evidence"],
              "n_visual_chunks": r["n_vis_chunks"], "n_actions": r["n_actions"],
              "n_action_chunks": r["n_action_chunks"], "n_objects": r["n_objects"], "n_sounds": r["n_sound"],
              "visual_evidence": r["visual_evidence"], "audio_evidence": r["audio_evidence"],
              "gen_model": gen_model, "judge_model": judge_model, "gen_attempts": r["gen"].get("attempts"),
              "support_judge": r["gen"].get("judge"), "strict_judge": strict, "needs_strict_judge": r["needs_judge"],
              "selected": r["selected"]})


def generate_window_qa(ctx: Any) -> list[dict[str, Any]]:
    """QA over verified captions of 90 s Ego4D windows (resumable; a sharded run only does its LLM share and the
    final unsharded run assembles the rows)."""
    p = _vw_params(ctx)
    captions = paths.workspace() / "data" / "step1_annotation" / "captions"
    windows, drops = _vw_windows(ctx, p, captions)
    cands = _vw_select(windows, p)
    todo = ctx.select(cands)
    by_task = dict(collections.Counter(c["task"] for c in cands))
    ctx.log(f"video windows: {len(windows)} eligible windows over {len({w['parent'] for w in windows})} parents, "
            f"{len(cands)} candidates {by_task}; {len(todo)} in this run")
    if ctx.dry_run:
        ctx.log(f"video windows: dry run, would generate {len(todo)} candidates (2-4 LLM calls each) "
                "plus strict-judge calls for temporal, sound and sound-mentioning describe rows")
        return []
    work = Path(ctx.work) / "video_windows"
    work.mkdir(parents=True, exist_ok=True)
    io.write_jsonl(work / "candidates.jsonl", cands)
    gen_client, judge_client = ctx.llm("generator"), ctx.llm(p["vw_judge_role"])
    prompts = {name: load_prompt(f"step2_video_windows_{name}") for name in
               ("system", "judge", "strict_judge", "temporal_locate", "sound_locate",
                *(f"task_{t}" for t in VW_TASK_ORDER))}
    workers = int(p["vw_workers"])

    def gen_one(c: dict[str, Any]) -> dict[str, Any]:
        try:
            return _vw_generate(c, gen_client, judge_client, p, prompts)
        except Exception as e:  # noqa: BLE001 - one bad candidate must not stop the batch
            return {"cid": c["cid"], "task": c["task"], "attempts": 0, "status": "error", "error": repr(e)[:200]}

    gens = _vw_map(todo, work, "gen", ctx, gen_one, workers)
    pool_drops: collections.Counter = collections.Counter()
    pool = _vw_pool(cands, gens, pool_drops)
    mine = {c["cid"] for c in todo}

    def is_error(rec: dict[str, Any]) -> bool:  # failed judge calls are retried on the next run
        return "_error" in (rec.get("judge") or {})

    def strict_one(r: dict[str, Any]) -> dict[str, Any]:
        prompt = prompts["strict_judge"].replace("{task}", r["task"]).replace("{ev}", r["evidence"])
        j = _vw_call(judge_client, prompt.replace("{q}", r["question"]).replace("{a}", r["answer"]), temperature=0.0,
                     effort=p["vw_strict_effort"], retry_effort=p["vw_strict_retry_effort"],
                     max_tokens=p["vw_strict_max_tokens"], seed=0,
                     ok=lambda j: all(isinstance(j.get(k), bool) for k in VW_STRICT_KEYS))
        return {"cid": r["cid"], "task": r["task"], "judge": j,
                "keep": "_error" not in j and all(j.get(k) is True for k in VW_STRICT_KEYS)}

    def located_one(r: dict[str, Any], prompt_name: str, ok: Callable[[dict[str, Any]], bool],
                    check: Callable[[dict[str, Any]], str]) -> dict[str, Any]:
        """Second pass: the judge only locates evidence lines; `check` decides deterministically."""
        prompt = prompts[prompt_name].replace("{ev}", r["evidence"]).replace("{q}", r["question"])
        j = _vw_call(judge_client, prompt.replace("{a}", r["answer"]), temperature=0.0, effort=p["vw_strict_effort"],
                     retry_effort=p["vw_strict_retry_effort"], max_tokens=p["vw_strict_max_tokens"], seed=0, ok=ok)
        why = "judge_error" if "_error" in j else check(j)
        return {"cid": r["cid"], "task": r["task"], "judge": j, "why": why, "keep": not why}

    def temporal_one(r: dict[str, Any]) -> dict[str, Any]:
        return located_one(r, "temporal_locate", _vw_temporal_located_ok,
                           lambda j: _vw_temporal_check(r["evidence"], r["question"], j["earlier_line"],
                                                        j["later_line"]))

    def sound_one(r: dict[str, Any]) -> dict[str, Any]:
        return located_one(r, "sound_locate", _vw_sound_located_ok,
                           lambda j: _vw_sound_check(r["evidence"], r["answer"], j))

    flagged = [r for r in pool if r["needs_judge"] and not r["action_repeat"]
               and (ctx.num_shards <= 1 or r["cid"] in mine)]
    verdict = _vw_map(flagged, work, "strict_judge", ctx, strict_one, workers, retry=is_error)
    kept = [r for r in flagged if (verdict.get(r["cid"]) or {}).get("keep")]
    verdict_t = _vw_map([r for r in kept if r["task"] == "temporal"], work, "strict_temporal", ctx, temporal_one,
                        workers, retry=is_error)
    verdict_s = _vw_map([r for r in kept if r["task"] == "sound"], work, "strict_sound", ctx, sound_one, workers,
                        retry=is_error)
    if ctx.num_shards > 1:
        ctx.log("video windows: sharded run finished its LLM share; run once without --num_shards to assemble")
        return []
    chosen_cids = _vw_first_selection(pool, p)
    reasons = {r["cid"]: _vw_strict_reasons(r, verdict, verdict_t, verdict_s) for r in pool}
    final = _vw_backfill(pool, chosen_cids, reasons, p)
    verdicts = {"judge": verdict, "temporal": verdict_t, "sound": verdict_s}
    rows = [_vw_qa(r, verdicts, getattr(gen_client, "model", ""), getattr(judge_client, "model", "")) for r in final]
    rejected = collections.Counter(why[0] for why in reasons.values() if why)
    write_json(work / "report.json", {
        "window_drops": dict(drops), "candidates": len(cands), "candidates_per_task": by_task,
        "generation_status": dict(collections.Counter(g.get("status") for g in gens.values())),
        "pool": len(pool), "pool_drops": dict(pool_drops), "first_selection": len(chosen_cids),
        "strict_judged": len(flagged), "strict_rejected_first_reason": dict(rejected),
        "final": len(rows), "final_per_task": dict(collections.Counter(r["task"] for r in final)),
        "backfilled": sum(r["selected"] == "backfill" for r in final),
        "parents": len({r["parent"] for r in final})})
    ctx.log(f"video windows: {len(rows)} rows {dict(collections.Counter(r['task'] for r in final))}")
    return rows


# --- Ego4D adapter: sources, live sessions, conversations (paper steps 1-2) ---

from data_gen.sources import (RecordRules, RuleSet, load_timelines, make_source, modality_of,  # noqa: E402
                                probe_media, read_json, source_id, track_events)

DATASET = "ego4d"
VIEWS = ("ego",)
SOURCE_DEFAULTS = {
    "video_dir": "",        # full-scale recordings, <video_uid>.mp4
    "avd_dir": "",          # audio-visual diarization annotations (av_train.json, av_val.json)
    "sessions": "",         # jsonl of recordings to caption: {video_uid, duration_s?, has_audio?}
    "windows": "",          # optional jsonl restricting the video windows to these 90 s caption units
    "exclude_videos": "",   # JSON list of held-out video uids (benchmark split)
    "probe_media": True,    # read missing durations from the media
}
QA_DEFAULTS = dict(VW_QA_DEFAULTS)
DOWNLOAD = {"method": "official Ego4D CLI after accepting the license (full_scale videos, av annotations)"}

# Live sessions: question types offered to the streaming-QA pool (and silent decisions between questions).
LIVE_CAPABILITIES = ("recall", "temporal", "sound", "verify", "object", "count", "howto", "when_to_answer")
# Conversations: assistant-directed questions regenerated from the diarized camera-wearer speech.
AVD_CAPABILITIES = ("when_to_answer", "identify", "howto", "verify", "object", "spatial", "sound", "recall")
AVD_SKILL = {"fact": "object"}  # the "fact" category is an object question in the task taxonomy

# Deterministic count / not-yet negative questions over the timeline's visual actions.
COUNT_VERB = re.compile(
    r"\b(pick|put|take|walk|drop|open|close|grab|set|place|pour|scoop|rinse|cut|add|remove|press|turn|"
    r"start|stop|hold|wash|wipe|carry|lift|push|pull|insert|fold|fill|empty|move|throw|stir|mix|clean|"
    r"wear|wrap|shuffle|type|read|flip|peel|chop|slice|spread|shake)\b", re.I)
# Common actions for false-premise negatives (used only when absent from the recording).
COMMON_ACTIONS = ["ride a bike", "drive a car", "swim", "play the piano", "water the plants", "feed a pet",
                  "paint a wall", "iron a shirt", "vacuum the floor", "light a candle"]
MAX_COUNT_PER_TRACK = 8


def _avd_videos(avd_dir: str) -> list[str]:
    uids = []
    for split in ("av_train", "av_val"):
        path = Path(avd_dir) / f"{split}.json" if avd_dir else None
        if path and path.is_file():
            uids += [str(v.get("video_uid")) for v in read_json(path).get("videos") or [] if v.get("video_uid")]
    return sorted(set(uids))


def sources(ctx) -> list[dict]:
    s = ctx.source
    excluded = set(read_json(s["exclude_videos"])) if s["exclude_videos"] else set()
    video_dir = Path(s["video_dir"]) if s["video_dir"] else None
    rows: dict[str, dict] = {}

    def add(uid: str, duration: float, has_audio: bool, caption: bool, part: str) -> None:
        if uid in excluded:
            return
        if uid in rows:
            rows[uid]["meta"]["parts"].append(part)
            return
        video = video_dir / f"{uid}.mp4" if video_dir else None
        if not duration and s["probe_media"] and video and video.is_file():
            duration, _, has_audio = probe_media(video)
        meta = {"parts": [part], "caption": caption}
        if caption:  # the recording's own audio track is captioned with its 90 s units
            meta.update(prompt_set="ego", audio_src=str(video) if has_audio and video else "",
                        audio_route="unit_audio" if has_audio else "no_audio_stream")
        rows[uid] = make_source(DATASET, uid, view="ego", video_path=str(video) if video else None,
                                audio_path=str(video) if video else None, duration_s=duration, meta=meta)

    if s["sessions"]:
        for r in io.read_jsonl(s["sessions"]):
            add(str(r["video_uid"]), float(r.get("duration_s") or 0.0), bool(r.get("has_audio", True)), True,
                "live_session")
    for uid in _avd_videos(s["avd_dir"]):
        add(uid, 0.0, True, False, "conversation")
    return [rows[u] for u in sorted(rows)]


class CountNegativeRules(RuleSet):
    """Count questions over repeated action verbs and false-premise negatives over absent common actions."""

    name = "ego4d_count_negative"
    capabilities = ("count", "negative")

    def __init__(self, timelines: list[dict]) -> None:
        self._tracks: dict[str, dict] = {}
        for row in timelines:
            verbs = []
            for e in track_events(row):
                m = COUNT_VERB.search(e["text"]) if e["channel"] != "audio" else None
                if m:
                    verbs.append((float(e["t"]), m.group(1).lower()))
            if verbs:
                self._tracks[row["source_id"].split(":", 1)[1]] = {"source_id": row["source_id"], "verbs": verbs}

    def clips(self, capability: str) -> list[str]:
        if capability == "count":
            return sorted(u for u, t in self._tracks.items()
                          if any(c >= 2 for c in collections.Counter(v for _, v in t["verbs"]).values()))
        return sorted(u for u, t in self._tracks.items() if len(t["verbs"]) >= 3)

    def emit(self, clip_id: str) -> list[dict]:
        t = self._tracks.get(clip_id)
        if not t:
            return []
        out = []

        def qa(uid, skill, inj, question, answer, meta):
            out.append(make_qa(DATASET, uid=uid, source_id=t["source_id"], skill=skill, mode="reactive",
                               question=question, answer=answer, question_time_s=inj, evidence=(0.0, inj),
                               required_modality="visual", gt_source="derived_rule", generator="annotation_rules",
                               meta={"video_uid": clip_id, **meta}))

        occ: dict[str, list[float]] = {}
        for ts, v in t["verbs"]:
            occ.setdefault(v, []).append(ts)
        n = 0
        for v, times in sorted(occ.items(), key=lambda kv: -len(kv[1])):
            if len(times) < 2 or n >= MAX_COUNT_PER_TRACK:
                continue
            qa(f"det_ego4d_{clip_id}_cnt_{v}", "count", max(times) + 0.5,
               f"How many times did you {v} something so far?", f"{len(times)} times.", {"verb": v, "n": len(times)})
            n += 1
        present = {v for _, v in t["verbs"]}
        last_t = max(ts for ts, _ in t["verbs"])
        for j, act in enumerate([a for a in COMMON_ACTIONS if a.split()[0] not in present][:3]):
            qa(f"det_ego4d_{clip_id}_neg_{j}", "negative", last_t * (0.4 + 0.2 * j) + 1.0,
               f"Did I already {act} earlier?", "No, you haven't done that.", {"false_action": act})
        return out


def conversation_records() -> list[dict]:
    """Step-1 conversation rows (diarization-constrained transcription + causal QA) as QA records."""
    path = paths.workspace() / "data" / "step1_annotation" / "avd" / "qa_rows.jsonl"
    out = []
    for r in io.read_jsonl(path) if path.is_file() else []:
        meta = dict(r.get("meta") or {})
        vid = str(meta.get("video_uid") or r.get("video_uid") or "")
        keep = ("query_audio_path", "original_query_audio_path", "speaker_reference_audio_path",
                "speaker_reference_policy", "speaker_reference_interval_s", "conversation_id",
                "conversation_turn_index", "conversation_round_count", "depends_on_sample_ids",
                "original_question_text", "question_text_changed_from_source")
        meta.update({k: r[k] for k in keep if k in r}, video_uid=vid, part="conversation")
        need = str(r.get("need_type") or "object")
        out.append(make_qa(DATASET, uid=str(r["id"]), source_id=source_id(DATASET, vid),
                           skill=AVD_SKILL.get(need, need), mode="reactive", question=r["question_text"],
                           answer=r["gold_answer"], question_time_s=float(r["inject_time_s"]),
                           evidence=r.get("evidence_window_s") or (0.0, float(r["inject_time_s"])),
                           required_modality=modality_of(r.get("required_modality") or []),
                           gt_source=str(r.get("gt_source") or "real_human_qa"), origin="asr",
                           generator="conversation_regenerated", meta=meta))
    return out


def rule_sets(ctx) -> list[RuleSet]:
    """Pool inputs: live-session questions (+ silent gaps), timeline counts / negatives, conversation questions."""
    window = paths.workspace() / "data" / "step2_qa" / "window_qa" / f"{DATASET}.jsonl"
    live = list(io.read_jsonl(window)) if window.is_file() else []
    for r in live:
        r["meta"]["part"] = "live_session"
    return [RecordRules("ego4d_live", DATASET, live, LIVE_CAPABILITIES, silent_gaps=True),
            CountNegativeRules(load_timelines(DATASET)),
            RecordRules("ego4d_conversation", DATASET, conversation_records(), AVD_CAPABILITIES)]


def generate_qa(ctx) -> list[dict]:
    """The Ego4D video-window component (live sessions and conversations enter through the pool)."""
    return generate_window_qa(ctx)
