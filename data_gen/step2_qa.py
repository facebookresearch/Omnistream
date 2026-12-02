#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 2: single-turn QA with a question time and an evidence interval ending no later than it.

Stages (`--stage`, default `all` = in this order):

  window_qa  LLM long-context QA over the verified step-1 timelines (Ego4D sessions, Ego-Exo4D takes): salient-node
             anchors with periodic long-context upgrades over the complete recording, generation with
             `step2_window_qa_gen` and verification of every candidate by a DIFFERENT model with
             `step2_window_qa_verify` (the generator / verifier roles alternate per anchor), mechanical checks,
             de-duplication. -> window_qa/<dataset>.jsonl
  datasets   dataset-specific generators (`data_gen.sources.<dataset>.generate_qa`): the Ego-Exo4D QA component,
             Perception Test templates, AMI speaker attribution, Ego4D video windows, audio-only conversations,
             paralinguistic minimal pairs. -> <dataset>.jsonl
  pool       the streaming-QA pool: every annotation rule set (`rule_sets()` of each adapter, incl. the Ego4D
             live-session and conversation rows) is scanned per (rule set, capability); each recording's candidates
             pass the candidate gates (evidence <= question time, proactive / silent windows), are scored and kept
             at >= silver until the combo reaches its quota; the pool is de-duplicated. -> pool.jsonl
  finalize   pool + dataset components -> qa.jsonl (schema-checked, unique ids) + census.json (task-family view).

All outputs live under ${OMNISTREAM_WORKSPACE}/data/step2_qa/. Every stage is resumable (per-recording parts and
per-item caches; finished outputs are kept unless --overwrite) and supports --shard/--num_shards (LLM stages),
--limit (smoke tests) and --dry_run (no LLM calls, no writes; prints the plan).

Usage:
    python -m data_gen.step2_qa --config configs/data/omnistream_instruct.yaml --stage all
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from data_gen import sources, tasks
from omnistream import config, io, paths
from omnistream.llm import parallel_map

STAGES = ("window_qa", "datasets", "pool", "finalize")
# Shared step-2 keys (dataset sections `step2.<dataset>` are validated by each adapter's QA_DEFAULTS).
STEP2_DEFAULTS: dict[str, Any] = {
    # long-context QA over complete timelines (per dataset that has verified caption timelines)
    "window_qa": {
        "egoexo4d": {"block_s": 1800.0, "anchors_per_hour": 120, "short_lookback_s": 90.0, "long_lookback_s": 3600.0,
                     "long_every_s": 45.0, "node_refractory_s": 5.0, "per_anchor": 4, "concurrency": 4,
                     "workers": 48, "openings_first": False},
        "ego4d": {"block_s": 1800.0, "anchors_per_hour": 120, "short_lookback_s": 90.0, "long_lookback_s": 3600.0,
                  "long_every_s": 45.0, "node_refractory_s": 5.0, "per_anchor": 4, "concurrency": 2,
                  "workers": 16, "openings_first": False},
    },
    "roles": ["generator", "verifier"],   # llm roles of the two DIFFERENT models (generation <-> verification)
    # streaming-QA pool: kept candidates per (rule set, capability), minimum tier, scan bound
    "pool": {"per_combo_target": 150, "keep_min": "silver", "backfill_mult": 5, "min_scan": 200},
}
WINDOW_KEYS = set(STEP2_DEFAULTS["window_qa"]["egoexo4d"])
# Generators whose output is an input of the streaming-QA pool rather than a separate component.
POOL_INPUT_ONLY = {"paralinguistic"}
TIER_RANK = {"gold": 3, "silver": 2, "train_only": 1, "drop": 0}


def out_dir() -> Path:
    return paths.data_dir("step2_qa")


def step2_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Shared step-2 section with defaults; unknown shared keys are an error (dataset sections are checked later)."""
    given = dict(cfg.get("step2") or {})
    shared = {k: given.pop(k) for k in list(given) if k in STEP2_DEFAULTS}
    unknown = sorted(k for k in given if k not in sources.ADAPTERS)
    if unknown:
        raise KeyError(f"unknown keys under step2: {unknown}")
    out = {**STEP2_DEFAULTS, **shared}
    out["pool"] = sources.merged(STEP2_DEFAULTS["pool"], shared.get("pool"), "step2.pool")
    windows = {}
    for name, spec in (shared.get("window_qa") or STEP2_DEFAULTS["window_qa"]).items():
        if name not in sources.ADAPTERS:
            raise KeyError(f"step2.window_qa: unknown dataset {name!r}")
        base = STEP2_DEFAULTS["window_qa"].get(name, STEP2_DEFAULTS["window_qa"]["ego4d"])
        windows[name] = sources.merged(base, spec, f"step2.window_qa.{name}")
    out["window_qa"] = windows
    return out


# ==============================================================================================================
# Long-context window QA (generation + cross-model verification over a timeline)
# ==============================================================================================================

# Question-type families. Short anchors offer sound / procedure / object / negative-probe types, long anchors
# (periodic upgrades with a wide lookback) temporal recall / object reference / session summary.
AUDIO_TYPES = ("live_sound_id", "live_sound_source")
MEMORY = ("live_recall_did", "live_recall_where")
PROC = ("live_next_step", "live_verify")
OBJECT = ("live_object_help", "live_external_fact")
PROACTIVE = ("live_proactive_safety",)
TEMPORAL = ("live_recall_earlier_event", "live_recall_before", "live_recall_after", "live_first_last")
OBJECT_LONG = ("live_recall_object", "live_probe_action")
NEG = ("live_probe_object",)
COUNT = ("live_count_progress",)
FAMILY = {**{t: "B" for t in AUDIO_TYPES}, **{t: "C" for t in MEMORY}, **{t: "D" for t in PROC},
          **{t: "K" for t in OBJECT}, **{t: "E" for t in PROACTIVE}, **{t: "T" for t in TEMPORAL},
          **{t: "O" for t in OBJECT_LONG}, **{t: "N" for t in NEG}, **{t: "P" for t in COUNT},
          "live_session_summary": "S", "live_since_when": "T", "live_recall_earlier_sound": "T"}
# Every anchor additionally requests one type of the next eligible forced family (round robin per recording).
FORCED_FAMILIES = ["B", "C", "D", "K", "N", "P", "T", "O", "S"]
_FORCE_SHORT = {"B": AUDIO_TYPES, "D": PROC, "K": OBJECT, "N": NEG, "E": PROACTIVE}
_FORCE_LONG = {"T": TEMPORAL, "O": OBJECT_LONG, "S": ("live_session_summary",)}
_LONG_FAMILIES = {"T", "O", "S"}  # answers of these families may use 40 words, the others 18
_VERB_RE = re.compile(
    r"^\s*(you\s+)?(pick|put|take|walk|drop|open|close|grab|set|place|pour|scoop|rinse|cut|add|"
    r"remove|press|turn|start|stop|hold|wash|wipe|carry|lift|push|pull|insert|fold|fill|empty|"
    r"move|throw|stir|mix|clean)\b", re.I)
BANNED = [re.compile(p, re.I) for p in [
    r"\bbetween \d+\b", r"\bsegment [a-z0-9]\b", r"\bduring (the video|\d+)\b", r"\bin the (video|clip|footage)\b",
    r"\bdifferences? and similarities\b", r"\bat \d+ seconds\b",
    # self-evident questions (the wearer can see it): mechanical backstop
    r"\bwhat am i (doing|holding|looking at|seeing)\b", r"\bwhat'?s in front of me\b", r"\bwhat step am i\b",
    r"\bwhat color\b",
]]


def _tokset(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def _is_action_node(e: dict, recent_vis_texts: list[str]) -> bool:
    """A verb-onset action, or a visual event novel w.r.t. the last 3 kept nodes (token Jaccard < 0.4)."""
    if _VERB_RE.match(e["text"]) or not recent_vis_texts:
        return True
    b = _tokset(e["text"])
    return all(len(_tokset(p) & b) / max(1, len(_tokset(p) | b)) < 0.4 for p in recent_vis_texts[-3:])


def _bin_audio(events: list[dict], bin_s: float = 10.0) -> list[dict]:
    """Collapse clustered audio events to one audio node per `bin_s` window."""
    seen, out = set(), []
    for e in events:
        if e["channel"] == "audio":
            b = int(e["t"] // bin_s)
            if b in seen:
                continue
            seen.add(b)
        out.append(e)
    return out


def salient_anchors(events: list[dict], lookback: float, long_lookback: float, max_anchors: int, refractory: float,
               long_every: float, force_families: list[str] | None = None,
               wearer_blocked: list[tuple[float, float]] | None = None) -> list[dict]:
    """Salient-node anchors with periodic long-context upgrades.

    Salient nodes are audio bins, verb-onset actions or novel visual nodes, thinned by a refractory window and a
    verb + head-noun repeat check. Every `long_every` seconds (once t >= 30 s and more than 10 events of history)
    one anchor becomes a long anchor with a wide window and temporal / object-reference / summary types (each
    long type at most once per 60 s). With `wearer_blocked` (the wearer's own speech intervals) anchors are only
    placed where the wearer is silent.
    """
    events = _bin_audio(events)
    out, last_node_t, recent_vis, prev_pair, last_long_t = [], -1e9, [], None, -1e9
    last_long_type_t: dict[str, float] = {}
    force_idx = 0
    for e in events:
        t, is_audio = e["t"], e["channel"] == "audio"
        if wearer_blocked and any(a - 0.3 <= t <= b + 0.3 for (a, b) in wearer_blocked):
            continue
        if is_audio:
            salient = True
        else:
            salient = _is_action_node(e, recent_vis)
            recent_vis.append(e["text"])
        if not salient or (not is_audio and t - last_node_t < refractory):
            continue
        if not is_audio:
            pair = tuple(re.findall(r"[a-z]+", e["text"].lower())[:2])
            if pair and pair == prev_pair:
                continue
            prev_pair = pair
        last_node_t = t
        is_long = t - last_long_t >= long_every and t >= 30.0 and sum(1 for w in events if w["t"] <= t) > 10
        lb = long_lookback if is_long else lookback
        window = [w for w in events if t - lb <= w["t"] <= t]
        i = len(out)
        if is_long:
            last_long_t = t
            cand = [TEMPORAL[i % len(TEMPORAL)], OBJECT_LONG[i % len(OBJECT_LONG)]]
            if i % 2 == 0:
                cand.append("live_session_summary")
            types = [c for c in cand if t - last_long_type_t.get(c, -1e9) >= 60.0]
            for c in types:
                last_long_type_t[c] = t
        else:
            types = [PROC[i % len(PROC)], AUDIO_TYPES[i % len(AUDIO_TYPES)] if is_audio else OBJECT[i % len(OBJECT)]]
            if i % 3 == 0:
                types.append(NEG[i % len(NEG)])
            if i % 9 == 0 and any(w["channel"] == "audio" and w["t"] >= t - 10 for w in window):
                types.append("live_proactive_safety")
        if force_families:
            eligible = _FORCE_LONG if is_long else _FORCE_SHORT
            n_f = len(force_families)
            for step in range(n_f):
                fam_letter = force_families[(force_idx + step) % n_f]
                if fam_letter not in eligible:
                    continue
                fcands = eligible[fam_letter]
                ft = fcands[i % len(fcands)]
                if ft not in types:
                    types.append(ft)
                    if is_long:
                        last_long_type_t[ft] = t
                force_idx = (force_idx + step + 1) % n_f
                break
        if not types:
            continue
        out.append({"t": t, "window": window, "types": types, "is_long": is_long})
        if len(out) >= max_anchors:
            break
    return out


def build_anchors(events: list[dict], duration_s: float, *, block_s: float, anchors_per_hour: int,
                  short_lookback_s: float, long_lookback_s: float, long_every_s: float, node_refractory_s: float,
                  wearer_blocked: list[tuple[float, float]] | None = None) -> list[dict]:
    """Anchors over a complete recording: anchor each time block, spread to the block's target, then rebuild every
    anchor's causal window on the complete timeline (a block boundary is never a memory boundary) and keep only
    types a verified caption timeline can ground."""
    anchors = []
    for block_id in range(max(1, math.ceil(duration_s / block_s))):
        start, end = block_id * block_s, min(duration_s, block_id * block_s + block_s)
        block_events = [e for e in events if start <= float(e["t"]) < end]
        if not block_events:
            continue
        target = max(1, math.ceil(anchors_per_hour * (end - start) / 3600.0))
        block = salient_anchors(block_events, short_lookback_s, long_lookback_s, max(target * 3, target),
                                node_refractory_s, long_every_s, force_families=FORCED_FAMILIES,
                                wearer_blocked=wearer_blocked)
        if len(block) > target:  # spread over the block instead of taking the first `target`
            keep = {round(i * (len(block) - 1) / max(1, target - 1)) for i in range(target)}
            block = [a for i, a in enumerate(block) if i in keep]
        for a in block:
            t = float(a["t"])
            lookback = long_lookback_s if a.get("is_long") else short_lookback_s
            a["window"] = [e for e in events if t - lookback <= float(e["t"]) <= t]
            a["types"] = [q for q in a.get("types") or [] if q in tasks.CAPTION_TRACK_TASKS]
            if a["types"]:
                anchors.append(a)
    return sorted(anchors, key=lambda a: float(a["t"]))


# ---- prompt user messages (system prompts: data_gen/prompts/step2_window_qa_{gen,verify}.txt) -----------------------

_CLOCK_RE = re.compile(r"\bbetween \d+(?:\.\d+)?( and \d+(?:\.\d+)?)? sec(?:onds?)?\b"
                       r"|\bat \d+(?:\.\d+)? sec(?:onds?)?\b", re.I)
_OBJ_STOP = {
    "hand", "hands", "from", "right", "left", "play", "woman", "man", "pet", "side", "thing", "things", "the", "and",
    "you", "your", "with", "into", "onto", "then", "this", "that", "some", "them", "they", "she", "he", "her", "his",
    "picks", "puts", "takes", "walks", "drops", "opens", "closes", "grabs", "sets", "places", "pours", "scoops",
    "rinses", "cuts", "adds", "removes", "presses", "turns", "starts", "stops", "holds", "washes", "wipes", "carries",
    "lifts", "pushes", "pulls", "moves", "throws", "stirs", "mixes", "cleans", "looks", "person", "people", "front",
    "back", "over", "down", "up", "out", "off", "for", "are", "was", "were", "has", "have", "its",
}


def render_window(events: list[dict], max_events: int = 40) -> str:
    return "\n".join(f"@{e['t']}s [{e['channel']}] {e['text']}" for e in events[-max_events:])


def _sanitize_audio_text(text: str) -> str:
    """Strip clock-time phrases from audio text so recall digests never leak them."""
    return re.sub(r"\s{2,}", " ", _CLOCK_RE.sub("", text)).strip(" ,.;:-")


def render_window_long(events: list[dict], recent_n: int = 25, digest_bins: int = 6) -> str:
    """Time-binned digest of the far past plus the verbatim recent tail (audio as "sounds heard")."""
    if not events:
        return "(no history)"
    recent, far = events[-recent_n:], events[:-recent_n] if len(events) > recent_n else []
    lines: list[str] = []
    if far:
        t0, t1 = far[0]["t"], far[-1]["t"]
        span = max(1e-6, t1 - t0)
        bins: list[list[dict]] = [[] for _ in range(digest_bins)]
        for e in far:
            bins[min(digest_bins - 1, int((e["t"] - t0) / span * digest_bins))].append(e)
        lines.append("EARLIER (session digest, binned):")
        for b in bins:
            if not b:
                continue
            vis = [e["text"] for e in b if e["channel"] != "audio"]
            aud = [a for a in (_sanitize_audio_text(e["text"]) for e in b if e["channel"] == "audio") if a]
            parts = []
            if vis:
                parts.append("; ".join(vis[:4]))
            if aud:
                parts.append("sounds heard: " + "; ".join(aud[:3]))
            lines.append(f"  ~{round(b[0]['t'])}-{round(b[-1]['t'])}s: " + " | ".join(parts))
        lines.append("")
    lines.append("RECENT (verbatim):")
    for e in recent:
        if e["channel"] == "audio":
            lines.append(f"@{e['t']}s [audio] sounds heard: {_sanitize_audio_text(e['text'])}")
        else:
            lines.append(f"@{e['t']}s [{e['channel']}] {e['text']}")
    return "\n".join(lines)


def object_index(events: list[dict], t: float, min_count: int = 2) -> list[dict]:
    """Recurring visual noun tokens up to `t` with first/last-seen times and mention counts (recurrence, not
    cardinality: used for existence / when only, never for counting)."""
    first: dict[str, float] = {}
    last: dict[str, float] = {}
    count: dict[str, int] = {}
    for e in events:
        if e["t"] > t or e["channel"] == "audio":
            continue
        for tok in re.findall(r"[a-z]+", e["text"].lower()):
            if len(tok) < 3 or tok in _OBJ_STOP:
                continue
            first.setdefault(tok, e["t"])
            last[tok] = e["t"]
            count[tok] = count.get(tok, 0) + 1
    out = [{"noun": n, "first_t": round(first[n], 1), "last_t": round(last[n], 1), "count": c}
           for n, c in count.items() if c >= min_count]
    out.sort(key=lambda o: (-o["count"], o["first_t"]))
    return out[:20]


def render_object_index(obj_index: list[dict] | None) -> str:
    if not obj_index:
        return ""
    return ("OBJECT INDEX (recurring objects — recall/reference only, NOT for counting):\n"
            + "\n".join(f"- {o['noun']}: first@{o['first_t']}s last@{o['last_t']}s x{o['count']}" for o in obj_index))


def gen_user(window: list[dict], t: float, qa_types: list[str], n: int) -> str:
    trigger = ""
    if window:
        trigger = ("MOST RECENT (your immediate trigger context):\n"
                   + "\n".join(f"@{e['t']}s [{e['channel']}] {e['text']}" for e in window[-3:]) + "\n\n")
    return (f"CURRENT MOMENT t = {t}s.\n\n"
            f"CAPTION TRACK (events up to t):\n{render_window(window)}\n\n"
            f"{trigger}"
            f"If — and only if — something at/just-before t genuinely makes you want to ask the assistant "
            f"something you can't already see/know, emit up to {n} such question(s) (allowed types this moment: "
            f"{', '.join(qa_types)}), each grounded with evidence_t <= {t}. If this is a mundane/self-evident "
            f"moment, return []. Output ONLY the JSON array.")


def gen_user_long(window: list[dict], t: float, qa_types: list[str], n: int, obj_index: list[dict] | None) -> str:
    oi_block = render_object_index(obj_index)
    oi = f"{oi_block}\n\n" if oi_block else ""
    return (f"CURRENT MOMENT t = {t}s. You have perfect memory of this whole session.\n\n"
            f"SESSION HISTORY (digest of the far past + verbatim recent tail):\n"
            f"{render_window_long(window)}\n\n"
            f"{oi}"
            f"Emit up to {n} genuine long-context question(s) you'd actually ask the assistant right now "
            f"(allowed types this moment: {', '.join(qa_types)}). RECALL or REFERENCE only — NEVER invent an "
            f"object, event, or count that is not in the history / object index above. Counts are APPROXIMATE. "
            f"evidence_t may be FAR earlier than t (<= {t}). "
            f"ANSWER-DISCIPLINE: (1) Q-UNIQUE — each question must have ONE determinate answer; anchor recall to a "
            f"SPECIFIC named event or object (GOOD 'what did I do right after I turned off the tap?'; BAD 'what was "
            f"I doing a few minutes ago?'), and for progress/summary give the COMPLETE canonical list, not a partial "
            f"one. (2) NO-TIMESTAMP — the answer text must NEVER contain a raw clock-time or seconds; say 'earlier', "
            f"'a moment ago', 'just now' instead — evidence_t is metadata only. (3) keep answers terse and grounded. "
            f"If nothing genuine, return []. Output ONLY the JSON array.")


def verify_user(window: list[dict], t: float, item: dict, obj_index: list[dict] | None = None) -> str:
    oi = ""
    if obj_index:
        oi = ("OBJECT INDEX (recurring objects, first/last-seen + mention count):\n"
              + "\n".join(f"- {o['noun']}: first@{o['first_t']}s last@{o['last_t']}s x{o['count']}" for o in obj_index)
              + "\n\n")
    return (f"CURRENT MOMENT t = {t}s.\n\n"
            f"CAPTION TRACK (events up to t):\n{render_window(window)}\n\n"
            f"{oi}"
            f"CANDIDATE ITEM:\n{json.dumps(item, ensure_ascii=False)}\n\n"
            f"Return ONLY the JSON verdict.")


def parse_json(txt: str, want_array: bool = True) -> Any:
    """First JSON array (or object) in a reply, tolerating code fences and reasoning text."""
    txt = (txt or "").strip()
    if "```" in txt:
        txt = re.sub(r"```(?:json)?", "", txt)
    m = re.search(r"\[.*\]", txt, re.S) if want_array else re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def mech_ok(item: dict, t: float) -> bool:
    """Mechanical checks: known type, no banned phrasing, answer length cap, evidence_t at/before the anchor."""
    q, a, qa_type = item.get("question", ""), item.get("answer", ""), item.get("qa_type")
    if qa_type not in FAMILY:
        return False
    if any(b.search(f"{q} {a}") for b in BANNED):
        return False
    if a and len(a.split()) > (40 if FAMILY[qa_type] in _LONG_FAMILIES else 18):
        return False
    ev = item.get("evidence_t")
    try:
        return ev is not None and float(ev) <= t + 1e-6
    except (TypeError, ValueError):
        return False


class WindowQA:
    """Generation + cross-model verification for the anchors of one recording.

    Roles alternate per anchor (anchor i: generator = roles[(k + i) % 2], verifier = the other, k a stable hash of
    the recording), so every candidate is verified by a different model than the one that wrote it.
    """

    def __init__(self, ctx, roles: list[str]) -> None:
        self.ctx, self.roles = ctx, roles
        self.gen_system = sources.load_prompt("step2_window_qa_gen")
        self.verify_system = sources.load_prompt("step2_window_qa_verify")

    def _chat(self, role: str, system: str, user: str, max_tokens: int) -> str:
        return self.ctx.llm(role).chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                       temperature=0.7, max_tokens=max_tokens)

    def _model(self, role: str) -> str:
        return str(((self.ctx.cfg.get("llm") or {}).get(role) or {}).get("model", role))

    def anchor_rows(self, ai: int, anc: dict, order: list[str], events: list[dict], uid: str, per_anchor: int,
                    concurrency: int) -> list[dict]:
        gen_role, ver_role = order[ai % len(order)], order[(ai + 1) % len(order)]
        if anc.get("is_long"):
            oi = object_index(events, anc["t"])
            user = gen_user_long(anc["window"], anc["t"], anc["types"], per_anchor, oi)
            window_text, oi_text = render_window_long(anc["window"]), render_object_index(oi)
        else:
            oi, window_text, oi_text = None, render_window(anc["window"]), ""
            user = gen_user(anc["window"], anc["t"], anc["types"], per_anchor)
        try:
            items = parse_json(self._chat(gen_role, self.gen_system, user, 2048)) or []
        except Exception as exc:  # noqa: BLE001 - one failed anchor must not stop the recording
            self.ctx.log(f"[{uid}] generation error @{anc['t']}: {exc}")
            return []
        cands = [it for it in items if isinstance(it, dict) and mech_ok(it, anc["t"])]

        def verify(it: dict) -> dict | None:
            # 1536 tokens: reasoning models need room before the verdict, else every reply comes back empty.
            try:
                v = parse_json(self._chat(ver_role, self.verify_system, verify_user(anc["window"], anc["t"], it, oi),
                                          1536), want_array=False) or {}
            except Exception:  # noqa: BLE001 - an unanswered verification counts as invalid
                v = {}
            return v if v.get("valid") else None

        verdicts = [verify(it) for it in cands] if concurrency <= 1 else parallel_map(verify, cands, concurrency)
        rows = []
        for it, v in zip(cands, verdicts):
            if v is None:
                continue
            q = it.get("question", "")
            rows.append({
                "id": f"{uid}__{it['qa_type']}__{hashlib.md5((q + str(anc['t'])).encode()).hexdigest()[:8]}",
                "qa_type": it["qa_type"], "video_uid": uid, "inject_time_s": round(anc["t"], 2),
                "question_text": q, "answer": it.get("answer", ""), "family": FAMILY[it["qa_type"]],
                "evidence_t": it.get("evidence_t"), "is_long": bool(anc.get("is_long")), "window_text": window_text,
                "obj_index_text": oi_text, "gen_model": self._model(gen_role), "verify_model": self._model(ver_role),
                "verified": True})
        return rows

    def recording_rows(self, anchors: list[dict], events: list[dict], uid: str, per_anchor: int,
                       concurrency: int) -> list[dict]:
        k = int(hashlib.sha1(uid.encode()).hexdigest(), 16) % len(self.roles)
        order = self.roles[k:] + self.roles[:k]
        work = list(enumerate(anchors))
        run = lambda ia: self.anchor_rows(ia[0], ia[1], order, events, uid, per_anchor, concurrency)  # noqa: E731
        per = [run(ia) for ia in work] if concurrency <= 1 or not work else parallel_map(run, work, concurrency)
        rows = [r for rs in per for r in rs if r.get("qa_type") in tasks.CAPTION_TRACK_TASKS]
        return dedup_rows(rows)


def _norm_q(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", (q or "").lower())).strip()


def dedup_rows(rows: list[dict]) -> list[dict]:
    """De-duplicate on (recording, normalized question), keeping the earliest question time."""
    best: dict[tuple[str, str], dict] = {}
    for r in rows:
        key = (r.get("video_uid", ""), _norm_q(r.get("question_text", "")))
        if not key[1]:
            best[(r["id"], "")] = r
            continue
        cur = best.get(key)
        if cur is None or r.get("inject_time_s", 1e18) < cur.get("inject_time_s", 1e18):
            best[key] = r
    return list(best.values())


def _wearer_blocked(dataset: str) -> dict[str, list[tuple[float, float]]]:
    """source_id -> the wearer's own speech intervals (step-1 speech timelines), for openings-first anchoring."""
    path = paths.workspace() / "data" / "step1_annotation" / "speech_timeline.jsonl"
    if not path.is_file():
        return {}
    return {r["source_id"]: [(s["start"], s["end"]) for s in r.get("segments", []) if s.get("is_wearer")]
            for r in io.read_jsonl(path) if r["source_id"].startswith(f"{dataset}:")}


def window_qa_stage(cfg: dict, s2: dict, args: argparse.Namespace) -> None:
    roles = list(s2["roles"])
    llm = cfg.get("llm") or {}
    if len({str((llm.get(r) or {}).get("model", r)) for r in roles}) < 2 and not args.dry_run:
        raise ValueError("window QA needs two different models for generation and verification (step2.roles)")
    for dataset, p in s2["window_qa"].items():
        if dataset not in sources.enabled(cfg) or (args.dataset and dataset not in args.dataset):
            continue
        final = out_dir() / "window_qa" / f"{dataset}.jsonl"
        if final.exists() and not args.overwrite:
            print(f"[window_qa] {dataset}: {final} exists, skipping")
            continue
        ctx = sources.Context(cfg, dataset, out_dir() / "window_qa" / dataset, shard=args.shard,
                              num_shards=args.num_shards, limit=args.limit, dry_run=args.dry_run)
        timelines = [t for t in sources.load_timelines(dataset) if any(e.get("origin") == "caption"
                                                                       for e in t.get("events") or [])]
        blocked = _wearer_blocked(dataset) if p["openings_first"] else {}
        todo = ctx.select(timelines)
        gen = WindowQA(ctx, roles)
        parts = ctx.work / "parts"
        planned: list[int] = []

        def part(t: dict, suffix: str) -> Path:
            return parts / (re.sub(r"[^A-Za-z0-9._-]+", "_", t["source_id"]) + suffix)

        def one(t: dict) -> None:
            meta = t.get("meta") or {}
            uid = (f"egoexo4d_{meta.get('take_uid')}_{t['view']}" if dataset == "egoexo4d"
                   else t["source_id"].split(":", 1)[1])
            if part(t, ".complete.json").exists():
                return
            events = sources.track_events(t)
            anchors = build_anchors(events, float(t["duration_s"]), block_s=p["block_s"],
                                    anchors_per_hour=p["anchors_per_hour"], short_lookback_s=p["short_lookback_s"],
                                    long_lookback_s=p["long_lookback_s"], long_every_s=p["long_every_s"],
                                    node_refractory_s=p["node_refractory_s"],
                                    wearer_blocked=blocked.get(t["source_id"]))
            planned.append(len(anchors))
            if args.dry_run:
                return
            rows = gen.recording_rows(anchors, events, uid, p["per_anchor"], p["concurrency"])
            by_t = {round(float(a["t"]), 2): a for a in anchors}
            recs = []
            for r in rows:
                win = (by_t.get(round(float(r["inject_time_s"]), 2)) or {}).get("window") or []
                ev0 = min((float(e["t"]) for e in win), default=float(r["inject_time_s"]))
                skill = tasks.qa_type_skill(r["qa_type"])
                recs.append(sources.make_qa(
                    dataset, uid=r["id"], source_id=t["source_id"], skill=skill, mode="reactive",
                    question=r["question_text"], answer=r["answer"], question_time_s=r["inject_time_s"],
                    evidence=(ev0, r["inject_time_s"]), required_modality="audio" if skill == "sound" else "visual",
                    gt_source="synthetic_verified", origin="llm", generator="window_qa",
                    meta={"video_uid": uid, "qa_type": r["qa_type"], "family": r["family"],
                          "evidence_t": r["evidence_t"], "is_long": r["is_long"], "gen_model": r["gen_model"],
                          "verify_model": r["verify_model"], "verified": True, "window_text": r["window_text"],
                          "obj_index_text": r["obj_index_text"], "take_uid": meta.get("take_uid"),
                          "view": t.get("view"), "timeline_scope": "absolute_source_seconds"}))
            io.write_jsonl(part(t, ".jsonl"), recs)
            sources.write_json(part(t, ".complete.json"), {"anchors": len(anchors), "rows": len(recs)})

        parallel_map(one, todo, int(p["workers"]))
        if args.dry_run:
            print(f"[window_qa] {dataset}: {len(todo)} timelines, {sum(planned)} anchors planned "
                  f"(at most {sum(planned) * (1 + p['per_anchor'])} LLM calls)")
            continue
        if all(part(t, ".complete.json").exists() for t in timelines) and args.num_shards == 1 and not args.limit:
            rows = [r for t in timelines for r in io.read_jsonl(part(t, ".jsonl"))]
            print(f"[window_qa] {dataset}: {io.write_jsonl(final, rows)} rows -> {final}")
        else:
            print(f"[window_qa] {dataset}: parts written; the merged file is written once every timeline is complete "
                  f"(rerun without --shard/--limit)")


# ==============================================================================================================
# Dataset-specific generators
# ==============================================================================================================

def datasets_stage(cfg: dict, args: argparse.Namespace) -> None:
    for name in sources.enabled(cfg):
        if args.dataset and name not in args.dataset:
            continue
        mod = sources.adapter(name)
        if not hasattr(mod, "generate_qa"):
            continue
        final = out_dir() / f"{name}.jsonl"
        if final.exists() and not args.overwrite:
            print(f"[datasets] {name}: {final} exists, skipping")
            continue
        ctx = sources.Context(cfg, name, out_dir() / name, shard=args.shard, num_shards=args.num_shards,
                              limit=args.limit, dry_run=args.dry_run)
        recs = mod.generate_qa(ctx)
        if args.dry_run:
            print(f"[datasets] {name}: dry run, {len(recs)} rule-derived records")
            continue
        if args.num_shards > 1 or args.limit:
            print(f"[datasets] {name}: shard/limited run cached under {ctx.work}; rerun unsharded to write {final}")
            continue
        print(f"[datasets] {name}: {io.write_jsonl(final, recs)} records -> {final}")


# ==============================================================================================================
# Streaming-QA pool (annotation rule sets, gated, scored, balanced per (rule set, capability))
# ==============================================================================================================

def _matches(qa: dict, capability: str) -> bool:
    # The "when_to_answer" combo fills the silent cells; reactive rounds are counted by their own skill combos.
    return qa["mode"] == "silent" if capability == "when_to_answer" else qa["skill"] == capability


def build_pool(rule_sets: list, p: dict, verify) -> tuple[list[dict], list[tuple]]:
    """Fill each (rule set, capability) combo up to `per_combo_target` kept candidates.

    Clips are scanned in order until the combo reaches its quota (thin combos fill to their pool maximum, abundant
    ones are truncated) or `max(target * backfill_mult, min_scan)` clips were tried. A clip's candidates are gated
    with the positives (non-silent question times) of the same combo, scored, tiered and kept at >= keep_min.
    """
    keep_rank, target = TIER_RANK[p["keep_min"]], p["per_combo_target"]
    kept_all, coverage = [], []
    for rs in rule_sets:
        for cap in rs.capabilities:
            clips = rs.clips(cap)
            accepted = kept_here = tried = 0
            reasons: collections.Counter = collections.Counter()
            scan_cap = max(target * p["backfill_mult"], p["min_scan"])
            for clip_id in clips:
                if kept_here >= target or tried >= scan_cap:
                    break
                tried += 1
                cands = [c for c in rs.emit(clip_id) if _matches(c, cap)]
                positives = [c["question_time_s"] for c in cands if c["mode"] != "silent"]
                clip_kept = []
                for c in cands:
                    fails = verify.deterministic_verifier(c, positives=positives)
                    if fails:
                        reasons.update(fails)
                        continue
                    verify.score(c)
                    verify.keep_policy(c)
                    if TIER_RANK.get(c["quality"], 0) >= keep_rank:
                        clip_kept.append(c)
                    else:
                        reasons.update([f"below_{p['keep_min']}"])
                if clip_kept:
                    clip_kept = clip_kept[: target - kept_here]
                    accepted += 1
                    kept_here += len(clip_kept)
                    kept_all.extend(clip_kept)
                elif not cands:
                    reasons.update(["no_candidates"])
            status = "OK" if accepted else ("POOL_EXHAUSTED" if not clips else "ALL_LOW_QUALITY")
            coverage.append((rs.name, cap, len(clips), tried, accepted, kept_here, status,
                             dict(reasons.most_common(4))))
    return verify.dedup_pool(kept_all), coverage


def pool_stage(cfg: dict, s2: dict, args: argparse.Namespace) -> None:
    from data_gen import verify

    final = out_dir() / "pool.jsonl"
    if final.exists() and not args.overwrite:
        print(f"[pool] {final} exists, skipping")
        return
    rule_sets = []
    for name in sources.enabled(cfg):
        mod = sources.adapter(name)
        ctx = sources.Context(cfg, name, out_dir() / name, dry_run=args.dry_run)
        if hasattr(mod, "rule_sets"):
            rule_sets += mod.rule_sets(ctx)
        elif name in POOL_INPUT_ONLY and (out_dir() / f"{name}.jsonl").exists():
            recs = list(io.read_jsonl(out_dir() / f"{name}.jsonl"))
            rule_sets.append(sources.RecordRules(name, name, recs, sorted({r["skill"] for r in recs})))
    if args.dry_run:
        print(f"[pool] rule sets: {[(rs.name, len(rs.capabilities)) for rs in rule_sets]}")
        return
    pool, coverage = build_pool(rule_sets, s2["pool"], verify)
    index = paths.workspace() / "data" / "step1_annotation" / "sources.jsonl"
    if index.is_file():  # only recordings whose media is indexed can be rendered later
        known = {r["source_id"] for r in io.read_jsonl(index)}
        before = len(pool)
        pool = [q for q in pool if q["source_id"] in known]
        print(f"[pool] dropped {before - len(pool)} candidates without an indexed source recording")
    io.write_jsonl(final, pool)
    lines = ["| rule set | capability | clips | tried | clips_ok | kept | status | top skip/fail |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    lines += [f"| {s} | {c} | {n} | {t} | {a} | {k} | {st} | {r} |" for s, c, n, t, a, k, st, r in coverage]
    (out_dir() / "pool_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    modes = dict(collections.Counter(q["mode"] for q in pool))
    tiers = dict(collections.Counter(q.get("quality") for q in pool))
    print(f"[pool] {len(pool)} candidates -> {final}; modes {modes}, quality {tiers}")


# ==============================================================================================================
# Finalize
# ==============================================================================================================

def finalize_stage(cfg: dict, args: argparse.Namespace) -> None:
    from omnistream.schema import check_qa

    parts = [out_dir() / "pool.jsonl"] + [out_dir() / f"{n}.jsonl" for n in sources.enabled(cfg)
                                         if n not in POOL_INPUT_ONLY]
    seen, rows, problems = set(), [], collections.Counter()
    for path in parts:
        if not path.exists():
            continue
        for qa in io.read_jsonl(path):
            # proactive alerts have no question and silent decisions no answer: check the other fields
            probe = qa if qa.get("mode") == "reactive" else {**qa, "question": qa.get("question") or "-",
                                                              "answer": qa.get("answer") or "-"}
            bad = check_qa(probe)
            if bad or qa["qa_id"] in seen:
                problems.update(bad or ["duplicate_id"])
                continue
            seen.add(qa["qa_id"])
            rows.append(qa)
    if args.dry_run:
        print(f"[finalize] would write {len(rows)} QA records; problems {dict(problems)}")
        return
    io.write_jsonl(out_dir() / "qa.jsonl", rows)
    target_problems = tasks.check_targets(cfg.get("tasks") or {}, sources.ADAPTERS)
    families = {f: spec.get("turns") for f, spec in ((cfg.get("tasks") or {}).get("families") or {}).items()}
    report = {"records": len(rows), "problems": dict(problems), **tasks.census(rows),
              "by_dataset": dict(collections.Counter(r["dataset"] for r in rows)),
              # single-turn QA counts are inputs of steps 3-6; the paper targets are final turn counts
              "paper_family_turns": families, "target_config_problems": target_problems}
    sources.write_json(out_dir() / "census.json", report)
    print(json.dumps({k: report[k] for k in ("records", "by_dataset", "families")}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--dataset", action="append", default=[], help="restrict window_qa/datasets to these datasets")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if not 0 <= args.shard < max(1, args.num_shards):
        raise ValueError("--shard must be in [0, --num_shards)")
    cfg = config.load(args.config)
    s2 = step2_config(cfg)
    for stage in STAGES if args.stage == "all" else (args.stage,):
        if stage == "window_qa":
            window_qa_stage(cfg, s2, args)
        elif stage == "datasets":
            datasets_stage(cfg, args)
        elif stage == "pool":
            pool_stage(cfg, s2, args)
        else:
            finalize_stage(cfg, args)


if __name__ == "__main__":
    main()
