#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 3: multi-turn conversations from verified single-turn QA, multi-turn video dialogues, audio dialogues.

Every conversation records its builder in `meta.builder`:

  chronological   For each source video, the verified streaming QA (step 2) in question-time order become one long
                  conversation: a turn is kept only if it reveals content no earlier turn touched, and only if the
                  gap to the previous turn leaves time to speak the previous answer and this question
                  (2.5 words/s + 1.5 s, at least 3 s). An LLM then rewrites every follow-up question as a natural
                  follow-up that leans on earlier turns ("And right before I closed the lid?"): generator ->
                  verifier -> regenerate flagged turns (3 rounds), with rule guards against narration callbacks
                  ("you said ..."), changed numbers and flipped before/after. A rewrite that is not accepted keeps
                  the written question; answers never change. "How many questions have I asked" answers are
                  recomputed from the turn position. Videos with fewer than two usable turns contribute up to five
                  single-turn conversations.
  single          Any other step-2 QA is its own conversation. A QA whose `meta.turns` lists several spoken questions
                  of one item keeps a single answered turn whose request is spoken at `request_time_s` after its
                  unanswered `context_requests` (multi-question and "tell me when" items).
  md / sg         Multi-turn video dialogues: later questions depend on earlier turns (md: what next, right before
                  that, same one, where now, restated answer) or ask for the current state of something that changed
                  (sg). Perception Test: deterministic from the human action segments and object tracks (train
                  split only). Ego-Exo4D: written by one LLM from the verified timeline of a window; every turn is
                  re-answered by the other LLM from the facts up to its own moment and the conversation keeps its
                  longest agreeing prefix (>= 2 turns).
  audio_dialogue  LLM-written spoken dialogues without video (step 2, dataset `audio_only`); kind `audio_only`.

Output `${OMNISTREAM_WORKSPACE}/data/step3_conversation/conversations.jsonl` (schema.Conversation): per turn
`qa_id, question, question_written, answer, question_time_s, depends_on, task_family, skill, mode, evidence, meta`
(+ `answer_window` of proactive / silent turns, `request_time_s` / `context_requests` of multi-request items); per
conversation `meta` carries the builder, the source media (`dataset, view, video_path, audio_path, duration_s`),
`question_anchor` (start: the spoken request starts at its time; end: it ends there, used when the answer was
verified on the footage up to that moment) and builder details. Benchmark decontamination (LeakIndex) is applied at
export, not here.

Stages (`--stage`): `follow_up` and `dialogue` call LLMs and are sharded (`--shard/--num_shards`) and resumable
(results are appended per conversation / per slot); `assemble` builds every conversation from the inputs plus the
LLM results and writes the output (run it once, after all shards finished; `all` runs it when `--num_shards 1`).

Usage:
    python -m data_gen.step3_conversation --config configs/data/omnistream_instruct.yaml [--stage all]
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
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from omnistream import config as config_lib
from omnistream import io, paths
from data_gen import verify as V
from omnistream.llm import extract_json, parallel_map
from data_gen.sources import load_prompt, merged, text_ok

STEP = "step3_conversation"

# Defaults of the `step3:` config section (paper step 3); unknown keys are an error.
DEFAULTS: dict[str, Any] = {
    # Inputs, relative to ${OMNISTREAM_WORKSPACE}/data (globs allowed).
    "inputs": {
        "sources": ["step1_annotation/sources.jsonl"],
        "timelines": ["step1_annotation/timelines.jsonl"],
        # The streaming-QA pool is organized chronologically per video; every other QA is its own conversation.
        "chronological": ["step2_qa/pool.jsonl"],
        "qa": ["step2_qa/qa.jsonl"],
    },
    "chronological": {"min_turns": 2, "max_turns": 60, "single_per_video": 5},
    "follow_up": {"enabled": True, "generator": "generator", "verifier": "verifier", "temperature": 0.4,
                  "max_rounds": 3, "workers": 16},
    # Generators whose spoken request ends at the question time (answer verified on the footage up to it).
    "anchor_end_generators": ["video_windows"],
    "dialogue": {
        "family": {"md": "recall", "sg": "spatial_object"},
        "perception_test": {"enabled": True},  # layout and train-split checks: data_gen/sources/perception_test
        "egoexo4d": {"enabled": True, "dataset": "egoexo4d", "writer": "verifier", "checker": "generator",
                     "workers": 64},
        # Released build rounds, in order; each round skips the videos (Perception Test) or slots (Ego-Exo4D) that
        # earlier rounds used.
        "rounds": [
            {"pt_sg": 5000, "pt_md": 5000, "pt_max_per_video": 3, "ee_md": 850, "ee_sg": 850, "ee_every_s": 45.0,
             "ee_max_slots": 24000, "ee_seed_tag": "", "ee_skip_overlap": False},
            {"pt_sg": 2550, "pt_md": 2550, "pt_max_per_video": 3, "ee_md": 2550, "ee_sg": 2550, "ee_every_s": 40.0,
             "ee_max_slots": 60000, "ee_seed_tag": "", "ee_skip_overlap": False},
            {"pt_sg": 0, "pt_md": 0, "pt_max_per_video": 2, "ee_md": 2550, "ee_sg": 2550, "ee_every_s": 15.0,
             "ee_max_slots": 60000, "ee_seed_tag": "w15_", "ee_skip_overlap": True},
        ],
    },
}
ROUND_KEYS = {"pt_sg": 0, "pt_md": 0, "pt_max_per_video": 2, "ee_md": 0, "ee_sg": 0, "ee_every_s": 120.0,
              "ee_max_slots": 400, "ee_seed_tag": "", "ee_skip_overlap": False}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """`step3:` section merged over DEFAULTS (nested; unknown keys raise)."""
    def walk(defaults: dict[str, Any], given: Any, where: str) -> dict[str, Any]:
        out = merged(defaults, given, where)
        for key, value in defaults.items():
            if isinstance(value, dict) and value and isinstance(out.get(key), dict):
                out[key] = walk(value, (given or {}).get(key), f"{where}.{key}")
        return out

    out = walk(DEFAULTS, cfg.get("step3"), "step3")
    out["dialogue"]["rounds"] = [merged(ROUND_KEYS, r, f"step3.dialogue.rounds[{i}]")
                                 for i, r in enumerate(out["dialogue"]["rounds"])]
    return out


# ================================================================================================================
# Inputs
# ================================================================================================================

def _files(patterns: Iterable[str]) -> list[str]:
    root = paths.workspace() / "data"
    out: list[str] = []
    for pattern in patterns:
        path = pattern if os.path.isabs(pattern) else str(root / pattern)
        out += sorted(p for p in glob.glob(path) if p not in out)
    return out


def _rows(patterns: Iterable[str]) -> list[dict[str, Any]]:
    return [row for path in _files(patterns) for row in io.read_jsonl(path)]


def load_inputs(st: dict[str, Any]) -> dict[str, Any]:
    """Sources index, timelines and QA (the chronological pool, and every other QA once)."""
    inp = st["inputs"]
    sources = {s["source_id"]: s for s in _rows(inp["sources"])}
    timelines = {t["source_id"]: t.get("events") or [] for t in _rows(inp["timelines"])}
    chrono = _rows(inp["chronological"])
    seen = {q["qa_id"] for q in chrono}
    other = []
    for q in _rows(inp["qa"]):
        if q["qa_id"] not in seen:
            seen.add(q["qa_id"])
            other.append(q)
    return {"sources": sources, "timelines": timelines, "chronological": chrono, "qa": other}


MEDIA_META = ("native_id", "take_uid", "scenario", "lang", "has_audio", "wearer_gender", "visual_gender",
              "speaker_reference_audio", "gender_video_path")


def media_meta(src: dict[str, Any] | None, dataset: str = "") -> dict[str, Any]:
    """Conversation-level copy of the source fields later steps need (media paths, view, voice hints)."""
    src = src or {}
    meta = src.get("meta") or {}
    out = {"dataset": src.get("dataset") or dataset, "view": src.get("view"), "video_path": src.get("video_path"),
           "audio_path": src.get("audio_path"), "duration_s": src.get("duration_s")}
    out.update({k: meta[k] for k in MEDIA_META if k in meta})
    return out


def _turn(qa_id: str, question: str, answer: str, t: float, k: int, family: str = "", skill: str = "",
          mode: str = "reactive", evidence: Any = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"qa_id": qa_id, "question": question, "question_written": question, "answer": answer,
            "question_time_s": round(float(t), 3), "depends_on": list(range(k)), "task_family": family,
            "skill": skill, "mode": mode, "evidence": evidence, "meta": meta or {}}


def _conversation(conv_id: str, source_id: str, kind: str, turns: list[dict[str, Any]],
                  meta: dict[str, Any]) -> dict[str, Any]:
    if kind != "audio_only":
        kind = "multi" if len(turns) > 1 else "single"
    return {"conv_id": conv_id, "source_id": source_id, "kind": kind,
            "task_family": turns[-1].get("task_family", "") if turns else "", "turns": turns, "meta": meta}


# ================================================================================================================
# Chronological conversations over the streaming-QA pool
# ================================================================================================================

MIN_GAP_S = 3.0  # floor for the gap between consecutive question times
WORDS_PER_SEC = 2.5  # speaking pace used to estimate how long an utterance takes
GAP_BUFFER_S = 1.5  # slack after the assistant finishes answering before the next question

# Questions that cannot become natural spoken follow-ups (bounding-box / MCQ / referential annotation style).
QUALITY_BAD = re.compile(r"<bbox|<b\b|bounding box|indicated by|which of these|sentences best|"
                         r"best describe the ongoing|identified by|<image|option [a-d]\b|choose the", re.I)
# Per-source question types whose question/answer alignment is unreliable.
SOURCE_TYPE_EXCLUDE = {("holoassist", "verify")}
# Backchannel / single-word fragments mined from transcripts ("Ok.", "Hmm?") carry no answerable intent.
BACKCHANNEL_Q = re.compile(r"^(ok|okay|alright|yeah|yep|yes|no|nope|right|sure|got it|mm+|uh+|oh|hmm+|thanks?|cool|"
                           r"nice|good|\*?unintelligible\*?)[\s.!?,]*$", re.I)
# Reactive conversation archetypes: question types each can carry and whether they need scene audio.
REACTIVE_ARCHETYPES = (
    ({"howto", "temporal", "next_step", "count", "spatial", "negative", "procedural_mistake", "missing_step",
      "verify"}, False),
    ({"sound", "recall", "who_speaks", "verify", "negative", "count"}, True),
    ({"who_speaks", "recall", "temporal", "count", "negative", "verify"}, False),
    ({"object", "spatial", "count", "identify", "negative", "verify"}, False),
)
GENERIC_GOLD = re.compile(r"^(yes|no|yeah|nope)\b", re.I)
STRIP_Q = re.compile(
    r"^(did i (already|ever)?|didn'?t i|did i not|did you (hear|see)|have i|has .*? (said|spoken)|"
    r"did the other participant (say|do)|was there|is there|do you hear|"
    r"where('?s| is| are| did i (put|leave|place|set))( the| that| this| my| a| an)?|"
    r"what did i do right before i started to|what did i do before|"
    r"what step (am i doing|did i)|what should i do|who just said,?)\s*", re.I)
SINGLE_BAD = re.compile(r"<bbox|bounding box|which of these", re.I)
SELF_COUNT = re.compile(r"how many (questions|things).*(asked|ask you)|questions have i asked", re.I)


def speak_s(text: str) -> float:
    """Rough seconds needed to say `text` aloud."""
    return len((text or "").split()) / WORDS_PER_SEC


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def is_degenerate_q(question: str, answer: str) -> bool:
    q = (question or "").strip()
    if not q:
        return False
    if BACKCHANNEL_Q.match(q) or len(q.split()) <= 1:
        return True
    return q.lower().rstrip(" .!?") == (answer or "").strip().lower().rstrip(" .!?")


def is_generic(answer: str) -> bool:
    g = (answer or "").strip().lower()
    return bool(GENERIC_GOLD.match(g)) or "you did that earlier" in g or "that was the" in g or "has spoken" in g


def touched_events(qa: dict[str, Any]) -> set[str]:
    """Underlying events/steps a turn reveals: meta step/sound/segment keys plus its answer content.

    Spatial questions and generic yes/no answers are identified by the question's subject instead of the answer.
    Two turns touching the same event make the second redundant (no re-asking an answered event).
    """
    meta = qa.get("meta") or {}
    events = {normalize(meta[k]) for k in ("step", "cur_step", "prev_step", "sound_class", "segment_id") if meta.get(k)}
    answer = qa.get("answer") or ""
    if qa.get("skill") == "spatial" or is_generic(answer):
        subject = normalize(STRIP_Q.sub("", (qa.get("question") or "").strip()).strip(" ?.\"'"))[:80]
        if subject:
            events.add(subject)
    else:
        events.add(normalize(answer))
    return {e for e in events if e}


def has_audio(src: dict[str, Any] | None) -> bool:
    src = src or {}
    return bool(src.get("audio_path")) or bool((src.get("meta") or {}).get("has_audio", True))


def usable_reactive(qa: dict[str, Any], src: dict[str, Any] | None) -> bool:
    """Whether a QA can be a turn of a chronological conversation."""
    q, a = qa.get("question") or "", qa.get("answer") or ""
    meta = qa.get("meta") or {}
    if not (q and a and (meta.get("lang") or "en") == "en"):
        return False
    if (qa.get("dataset"), qa.get("skill")) in SOURCE_TYPE_EXCLUDE or QUALITY_BAD.search(q) or is_degenerate_q(q, a):
        return False
    if not (src or {}).get("video_path"):
        return False
    return any(qa.get("skill") in types and (not need_audio or has_audio(src)) for types, need_audio in
               REACTIVE_ARCHETYPES)


def video_key(qa: dict[str, Any]) -> str:
    return str((qa.get("meta") or {}).get("video_uid") or qa["source_id"])


def long_reactive(items: list[dict[str, Any]], max_turns: int = 60) -> list[dict[str, Any]]:
    """Greedy time-ordered pick of distinct-content turns that respect the speaking gap (no per-type caps)."""
    items = sorted(items, key=lambda r: (r["question_time_s"], r.get("skill") or ""))
    picked: list[dict[str, Any]] = []
    revealed: set[str] = set()
    for it in items:
        if len(picked) >= max_turns:
            break
        events = touched_events(it)
        if not events or events & revealed:
            continue
        if picked:
            prev = picked[-1]
            need = speak_s(prev.get("answer", "")) + GAP_BUFFER_S + speak_s(it.get("question", ""))
            if it["question_time_s"] - prev["question_time_s"] < max(MIN_GAP_S, need):
                continue
        picked.append(it)
        revealed |= events
    return picked


def single_backfill(items: list[dict[str, Any]], src: dict[str, Any] | None, limit: int = 5) -> list[dict[str, Any]]:
    """Up to `limit` single-turn QA of a video without a chronological conversation (distinct answers)."""
    seen: set[str] = set()
    picked = []
    for r in sorted(items, key=lambda r: r.get("question_time_s", 0)):
        q = r.get("question") or ""
        if not (q and r.get("answer") and ((r.get("meta") or {}).get("lang") or "en") == "en"
                and (src or {}).get("video_path") and not SINGLE_BAD.search(q)):
            continue
        key = (r.get("answer") or "").lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= limit:
            break
    return picked


def chronological_plan(pool: list[dict[str, Any]], sources: dict[str, dict[str, Any]],
                       st: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(long conversations as {conv_id, source_id, video_key, turns: [QA]}, single-turn QA back-fill)."""
    by_video: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for qa in pool:
        by_video[video_key(qa)].append(qa)
    convs, singles = [], []
    for vid in sorted(by_video):
        items = by_video[vid]
        src = sources.get(items[0]["source_id"])
        usable = [qa for qa in items if usable_reactive(qa, src)]
        picked = long_reactive(usable, st["max_turns"])
        if len(picked) >= st["min_turns"]:
            short = hashlib.md5(vid.encode()).hexdigest()[:12]
            convs.append({"conv_id": f"chrono:{items[0].get('dataset')}:{short}", "source_id": items[0]["source_id"],
                          "video_key": vid, "turns": picked})
        else:
            singles += single_backfill(items, src, st["single_per_video"])
    return convs, singles


# ---- follow-up rewrite (LLM generator -> verifier -> regenerate) ------------------------------------------------

BANNED_CALLBACK = re.compile(
    r"\byou (said|told me|mentioned|were saying|just (said|told)|already told|pointed out|noted)\b"
    r"|\bas you (said|mentioned|noted|described)\b|\bbased on (the|what|that|your|our)\b"
    r"|\bfrom what you (said|told|mentioned)\b|\bearlier you\b|\baccording to (you|what you)\b", re.I)
NUMBER_WORDS = {i: w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                           "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                                           "twenty".split())}


def _num_ok(n: int, text: str) -> bool:
    t = (text or "").lower()
    return str(n) in t or bool(n in NUMBER_WORDS and re.search(r"\b" + NUMBER_WORDS[n] + r"\b", t))


def deterministic_overrides(verdict: dict[str, Any], original: list[dict[str, Any]],
                            candidate: dict[str, Any]) -> dict[str, Any]:
    """Turn an `accept` into `fix` on a narration callback, a lost number or a flipped before/after."""
    orig = {t["turn_index"]: t for t in original}
    cand = {t.get("turn_index"): t for t in candidate.get("turns", []) if isinstance(t, dict)}
    for v in verdict.get("turns", []):
        if not isinstance(v, dict):
            continue
        c, o = cand.get(v.get("turn_index"), {}), orig.get(v.get("turn_index"), {})
        q, a, raw = str(c.get("question") or ""), str(c.get("answer") or ""), str(o.get("gold_answer") or "")
        bad = None
        if BANNED_CALLBACK.search(q):
            bad = "banned_explicit_callback"
        numbers = re.findall(r"\d+", raw)
        if numbers and not _num_ok(int(numbers[0]), a):
            bad = "number_changed"
        if raw.strip().lower().startswith(("before", "after")):
            if ("before" if "before" in raw.lower() else "after") not in a.lower():
                bad = "order_flipped"
        if bad and v.get("decision") == "accept":
            v["decision"] = "fix"
            v["issue"] = (str(v.get("issue") or "") + "; " + bad).strip("; ")
    return verdict


def naturalize(turns: list[dict[str, Any]], generate: Callable[[str], dict[str, Any]],
               verify: Callable[[str], dict[str, Any]], max_rounds: int = 3) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rewrite the follow-ups of one conversation; returns (candidate, final verdict)."""
    gen_prompt, ver_prompt = load_prompt("step3_follow_up_generate"), load_prompt("step3_follow_up_verify")
    conv = json.dumps({"turns": [{k: t.get(k) for k in ("turn_index", "need_type", "question", "gold_answer",
                                                         "is_followup")} for t in turns]}, ensure_ascii=False)
    attempt = generate(f"{gen_prompt}\n\nINPUT:\n{conv}")
    verdict: dict[str, Any] = {"turns": []}
    for r in range(max_rounds):
        verdict = verify(f"{ver_prompt}\n\nORIGINAL:\n{conv}\n\nCANDIDATE:\n{json.dumps(attempt, ensure_ascii=False)}")
        verdict.setdefault("turns", [])
        deterministic_overrides(verdict, turns, attempt)
        fixes = [v for v in verdict["turns"] if isinstance(v, dict) and v.get("decision") == "fix"]
        if not fixes or r == max_rounds - 1:
            break
        attempt = generate(f"{gen_prompt}\n\nINPUT:\n{conv}\n\nYOUR PREVIOUS OUTPUT:\n"
                           f"{json.dumps(attempt, ensure_ascii=False)}\n\nFIX exactly these turns "
                           f"(keep the accepted ones unchanged):\n{json.dumps(fixes, ensure_ascii=False)}")
    return attempt, verdict


def follow_up_turns(conv: dict[str, Any]) -> list[dict[str, Any]]:
    """Naturalizer input for one chronological conversation (stream order)."""
    return [{"turn_index": i, "need_type": qa.get("skill"), "question": qa.get("question"),
             "gold_answer": qa.get("answer"), "is_followup": i > 0} for i, qa in enumerate(conv["turns"])]


def accepted_rewrites(result: dict[str, Any] | None) -> dict[int, str]:
    """turn_index -> rewritten follow-up question, for turns whose final verdict is `accept`."""
    if not result or result.get("error"):
        return {}
    decisions = {v.get("turn_index"): v.get("decision") for v in (result.get("verdict") or {}).get("turns", [])
                 if isinstance(v, dict)}
    out = {}
    for t in (result.get("rewrite") or {}).get("turns", []) or []:
        if not isinstance(t, dict):
            continue
        ti, q = t.get("turn_index"), str(t.get("question") or "").strip()
        if isinstance(ti, int) and ti > 0 and q and decisions.get(ti) == "accept":
            out[ti] = q
    return out


def _json_caller(client: Any, temperature: float) -> Callable[[str], dict[str, Any]]:
    def call(prompt: str) -> dict[str, Any]:
        text = client.chat([{"role": "user", "content": prompt}], temperature=temperature,
                           response_format={"type": "json_object"})
        value = extract_json(text)
        return value if isinstance(value, dict) else {}
    return call


def fix_self_count(turns: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
    """Recompute "how many questions have I asked" answers from the turn position; drop such a turn at index 0.

    The count covers the user questions kept before the turn (a dropped opener is not counted).
    """
    kept, recomputed, dropped = [], 0, 0
    for i, t in enumerate(turns):
        if SELF_COUNT.search(t.get("question") or ""):
            if i == 0:
                dropped += 1
                continue
            n = sum(1 for x in kept if x.get("mode", "reactive") != "proactive" and x.get("skill") != "none")
            t = {**t, "answer": f"You've asked {n} {'question' if n == 1 else 'questions'} so far.",
                 "meta": {**t.get("meta", {}), "answer_recomputed_from_position": True}}
            recomputed += 1
        kept.append(t)
    for k, t in enumerate(kept):
        t["depends_on"] = list(range(k))
    return kept, recomputed, dropped


def qa_turn(qa: dict[str, Any], k: int) -> dict[str, Any]:
    turn = _turn(qa["qa_id"], qa.get("question") or "", qa.get("answer") or "", qa.get("question_time_s") or 0.0, k,
                 qa.get("task_family", ""), qa.get("skill", ""), qa.get("mode", "reactive"), qa.get("evidence"),
                 dict(qa.get("meta") or {}))
    if qa.get("answer_window") and qa.get("mode") in ("proactive", "silent"):
        turn["answer_window"] = qa["answer_window"]  # decision window of proactive / silent turns
    return turn


def chronological_conversation(plan: dict[str, Any], result: dict[str, Any] | None,
                               src: dict[str, Any] | None) -> dict[str, Any] | None:
    turns = [qa_turn(qa, k) for k, qa in enumerate(plan["turns"])]
    rewrites = accepted_rewrites(result)
    for ti, q in rewrites.items():
        if ti < len(turns):
            turns[ti]["question"] = q
            turns[ti]["meta"]["follow_up_rewrite"] = True
    turns, recomputed, dropped = fix_self_count(turns)
    if not turns:
        return None
    meta = {"builder": "chronological", **media_meta(src, plan["turns"][0].get("dataset", "")),
            "question_anchor": "start", "video_key": plan["video_key"],
            "follow_up": {"rewritten": len(rewrites), "status": "missing" if result is None else
                          ("error" if result.get("error") else "ok")}}
    return _conversation(plan["conv_id"], plan["source_id"], "multi", turns, meta)


# ================================================================================================================
# Single conversations and audio-only dialogues
# ================================================================================================================

def qa_conversation(qa: dict[str, Any], src: dict[str, Any] | None, st: dict[str, Any],
                    builder: str = "single") -> dict[str, Any]:
    """One conversation per QA.

    `meta.turns` describes either a written dialogue (entries with `user` / `assistant`: one turn each, e.g. the
    audio-only conversations) or the spoken questions of one item (entries `{t, question}`: the QA is one turn
    whose request is spoken at the last entry's time, earlier entries are spoken before it as
    `context_requests` and stay unanswered, as in multi-question and "tell me when" items).
    """
    meta = qa.get("meta") or {}
    audio_only = qa.get("dataset") == "audio_only" or (src or {}).get("view") == "audio_only"
    listed = meta.get("turns") if isinstance(meta.get("turns"), list) and meta.get("turns") else []
    if listed and any("assistant" in t or "answer" in t for t in listed):
        turns = []
        for k, t in enumerate(listed):
            question = str(t.get("user") or t.get("question") or "")
            answer = str(t.get("assistant") or t.get("answer") or "")
            extra = {key: v for key, v in t.items() if key not in ("user", "question", "assistant", "answer", "t",
                                                                   "time_s")}
            when = t.get("time_s", t.get("t", float(k) if audio_only else qa.get("question_time_s") or 0.0))
            turns.append(_turn(f"{qa['qa_id']}:t{k}", question, answer, float(when), k, qa.get("task_family", ""),
                               qa.get("skill", ""), qa.get("mode", "reactive"), None, extra))
    else:
        turns = [qa_turn(qa, 0)]
        if audio_only:
            turns[0]["question_time_s"] = 0.0
        elif listed and listed[-1].get("t") is not None:
            turns[0]["request_time_s"] = round(float(listed[-1]["t"]), 3)
            turns[0]["context_requests"] = [{"time_s": round(float(t["t"]), 3), "question": str(t["question"])}
                                            for t in listed[:-1] if t.get("question")]
    conv_meta = {"builder": "audio_dialogue" if audio_only else builder, **media_meta(src, qa.get("dataset", "")),
                 "generator": qa.get("generator"),
                 "question_anchor": "end" if qa.get("generator") in st["anchor_end_generators"] else "start"}
    for key in ("system", "requirements", "ambient", "category", "type", "spec_id", "clip_start_s", "rewrite"):
        if key in meta:
            conv_meta[key] = meta[key]
    kind = "audio_only" if audio_only else "single"
    return _conversation(f"{'audio' if audio_only else 'single'}:{qa['qa_id']}", qa["source_id"], kind, turns,
                         conv_meta)


# ================================================================================================================
# Multi-turn video dialogues: shared pieces
# ================================================================================================================

DIALOGUE_SEED = 20261026
TAIL_S = 0.3  # the answer comes this long after the last question time (turn clips end there)
# Paraphrased real-time assistant system prompts (one per dialogue, seeded).
SYSTEM_PROMPTS = [
    "You are a real-time video assistant watching a live audio-visual stream with the user. You only know what has "
    "been shown and heard so far. Answer the user's current question directly and briefly.",
    "You are an assistant that watches and listens to a live video stream together with the user. Use only what has "
    "appeared in the stream up to now, and keep each answer short and direct.",
    "You are watching a streaming video with the user and can hear its audio. Answer the latest question concisely, "
    "based only on what the stream has shown so far.",
    "Live assistant mode: you see and hear the stream as it plays. Respond to the user's newest question with a "
    "direct, concise answer grounded in what has happened so far.",
]


def substream(name: str) -> random.Random:
    """Deterministic RNG per named stream."""
    return random.Random(int(hashlib.sha1(f"{DIALOGUE_SEED}:{name}".encode()).hexdigest()[:12], 16))


def spacing_problem(item: dict[str, Any], video_s: float) -> str:
    """Turn timing rules of a dialogue clip: first turn >= 3 s in, turns >= 2.9 s apart, answer inside the video."""
    t0 = float(item["clip_start_s"])
    ts = [float(t["t"]) for t in item["turns"]]
    if ts[0] - t0 < 3.0 or any(b - a < 2.9 for a, b in zip(ts, ts[1:])):
        return "turn_spacing"
    if video_s and ts[-1] + TAIL_S > video_s + 0.05:
        return "video_too_short"
    return ""


def dialogue_conversation(item: dict[str, Any], source_id: str, src_meta: dict[str, Any],
                          st: dict[str, Any]) -> dict[str, Any]:
    family = st["dialogue"]["family"][item["type"]]
    skill = "recall" if item["type"] == "md" else "object"
    turns = []
    for k, t in enumerate(item["turns"]):
        extra = {key: t[key] for key in ("polarity", "kind", "solver_answer") if key in t}
        extra["evidence_text"] = t.get("evidence", "")  # the facts / annotated segments the reference rests on
        turns.append(_turn(f"{item['id']}:t{k}", t["question"], t["reference"], t["t"], k, family, skill, "reactive",
                           [float(item["clip_start_s"]), float(t["t"])], extra))
    meta = {"builder": item["type"], **src_meta, "question_anchor": "end", "tail_s": TAIL_S,
            "clip_start_s": item["clip_start_s"], "system": item["system"], "subtype": item.get("subtype"),
            "mixed": bool(item.get("mixed")), "entity": item.get("entity", ""), "perspective": item.get("perspective")}
    for key in ("gen_model", "verify_model", "slot", "n_turns_written"):
        if key in item:
            meta[key] = item[key]
    return _conversation(item["id"], source_id, "multi", turns, meta)


# ================================================================================================================
# Perception Test dialogues (deterministic, human action segments; train split only)
# ================================================================================================================

MIN_SEG_S = 0.8
DIALOGUE_MIN_GAP_S = 3.0
LEAD = (0.5, 1.8)  # a question is asked this long after the segment it refers to ends
BAD_LABELS = {"person", "hand", "hands", "finger", "fingers", "leg", "face", "head", "other", "object"}
CAPLIKE = re.compile(r"\b(cap|lid)\b")
# action label -> (past-tense phrase, object question for the first turn, state key, state value)
VERB = {
    "Putting something into something": ("put the {x} into the {y}", "put into the {y}", "loc", "in"),
    "Putting something on top of something": ("put the {x} on the {y}", "put on the {y}", "loc", "on"),
    "Dropping something on top of something": ("dropped the {x} onto the {y}", "drop onto the {y}", "loc", "on"),
    "Taking something out of something": ("took the {x} out of the {y}", "take out of the {y}", "loc", "out"),
    "Opening something": ("opened the {x}", "open", "open", True),
    "Closing something": ("closed the {x}", "close", "open", False),
    "Turning something on": ("turned on the {x}", "turn on", "power", True),
    "Turning something off": ("turned off the {x}", "turn off", "power", False),
    "Folding something": ("folded the {x}", "fold", "fold", True),
    "Unfolding something": ("unfolded the {x}", "unfold", "fold", False),
    "Covering something with something": ("covered the {x} with the {y}", "cover with the {y}", "cover", True),
    "Showing something to the camera": ("showed the {x} to the camera", "show to the camera", None, None),
    "Lifting something and placing it back down": ("lifted the {x} and put it back down", "lift and put back down",
                                                   None, None),
    "Hitting something against/with something": ("hit the {x} against the {y}", "hit against the {y}", None, None),
    "Tearing something into pieces": ("tore the {x} into pieces", "tear up", None, None),
    "Rotating something": ("rotated the {x}", "rotate", None, None),
    "Tying something": ("tied the {x}", "tie", None, None),
    "Plugging something into something": ("plugged the {x} into the {y}", "plug into the {y}", None, None),
    "Unplugging something from something": ("unplugged the {x} from the {y}", "unplug from the {y}", None, None),
    "Buttoning up a button": ("buttoned up the {x}", "button up", None, None),
}
DISTURB = {"Moving object(s) around", "Shuffling objects"}
STATE_WORDS = {"open": ("open", "closed"), "power": ("on", "off"), "fold": ("folded", "unfolded"),
               "cover": ("covered", "uncovered")}
PLURAL_OK = {"glass", "dress", "box", "bus", "lens", "chess", "mattress", "class", "grass"}


def plural(noun: str) -> bool:
    last = noun.split()[-1]
    return last.endswith("s") and not last.endswith(("ss", "us")) and last not in PLURAL_OK


def be(noun: str) -> str:
    return "are" if plural(noun) else "is"


def pron(noun: str) -> str:
    return "they" if plural(noun) else "it"


def obj_pron(noun: str) -> str:
    return "them" if plural(noun) else "it"


def clean_label(label: str) -> str | None:
    lab = (label or "").strip().lower()
    if not lab or "--" in lab or lab.count("-") > 1 or lab in BAD_LABELS or "flow" in lab or "water" in lab:
        return None
    if not re.fullmatch(r"[a-z][a-z\- ]*[a-z]", lab):
        return None
    return lab.replace("-", " ")


class Persp:
    """First-person ("I" / "you") or observer ("the person" / "they") wording."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.subj_q = "I" if kind == "first" else "the person"
        self.agent = "you" if kind == "first" else "they"
        self.agent_cap = self.agent.capitalize()
        self.had = "had I" if kind == "first" else "had they"

    def did(self) -> str:
        return f"did {self.subj_q}"


def seg_phrase(seg: dict[str, Any], agent: str, use_pronoun: bool = False) -> str:
    """'you put the book into the bag' (with a pronoun for x: 'you put it into the bag')."""
    tpl = VERB[seg["label"]][0]
    x, y = seg["x"], seg.get("y") or ""
    if seg["label"] == "Opening something" and y and CAPLIKE.search(y):
        tpl = "took the {y} off the {x}"
    if seg["label"] == "Closing something" and y and CAPLIKE.search(y):
        tpl = "put the {y} back on the {x}"
    if use_pronoun:
        tpl = tpl.replace("the {x}", obj_pron(x))
    return f"{agent} " + tpl.format(x=x, y=y)


def pt_load_videos(annotations: dict[str, Any], video_dir: Path, valid: set[str],
                   check_files: bool = True) -> list[dict[str, Any]]:
    """Usable action segments per train video (unique, cleanly labelled argument objects; >= MIN_SEG_S long)."""
    out = []
    for vid, v in sorted(annotations.items(), key=lambda kv: int(kv[0].split("_")[1])):
        md = v["metadata"]
        if md.get("split") != "train" or vid in valid:
            raise ValueError(f"{vid}: only Perception Test train videos may be used")
        path = str(video_dir / f"{vid}.mp4")
        if check_files and not os.path.isfile(path):
            continue
        dur = md["num_frames"] / md["frame_rate"]
        objs = {o["id"]: clean_label(o["label"]) for o in v["object_tracking"]}
        first_seen = {o["id"]: min(o.get("timestamps") or [1e12]) / 1e6 for o in v["object_tracking"]}
        counts = collections.Counter(clean_label(o["label"]) or f"?{o['id']}" for o in v["object_tracking"])
        segs, disturb = [], []
        for a in v["action_localisation"]:
            t0, t1 = a["timestamps"][0] / 1e6, a["timestamps"][1] / 1e6
            if a["label"] in DISTURB:
                disturb.append({"start": t0, "end": t1, "objs": list(a["parent_objects"])})
                continue
            spec = VERB.get(a["label"])
            po = [i for i in a["parent_objects"] if i >= 0]
            need = 2 if (spec and "{y}" in spec[0]) else 1
            ok = (spec is not None and len(po) >= need and t1 - t0 >= MIN_SEG_S
                  and all(objs.get(i) and counts[objs[i]] == 1 for i in po[:need]))
            if a["label"] in ("Opening something", "Closing something") and len(po) >= 2:
                ok = ok and bool(objs.get(po[1])) and counts[objs.get(po[1]) or "?"] == 1
            seg = {"label": a["label"], "start": round(t0, 3), "end": round(t1, 3), "objs": po, "usable": ok}
            if ok and len(po) >= 2 and objs.get(po[1]):
                a_, b_ = objs[po[0]], objs[po[1]]
                ok = not (a_ in b_ or b_ in a_)  # "sugar jar" into "jar": two names for one referent
                seg["usable"] = ok
            if ok:
                seg["x"], seg["xid"] = objs[po[0]], po[0]
                if len(po) >= 2 and objs.get(po[1]):
                    seg["y"], seg["yid"] = objs[po[1]], po[1]
            segs.append(seg)
        segs.sort(key=lambda s: (s["end"], s["start"]))
        out.append({"video_id": vid, "path": path, "dur": dur, "segs": segs, "disturb": disturb, "objs": objs,
                    "first_seen": first_seen})
    return out


def pt_evidence(video: dict[str, Any], t: float) -> str:
    """The annotated segments that ended by `t` (for the judge and hints)."""
    lines = [f"{s['start']:.1f}-{s['end']:.1f}s: " + seg_phrase(s, "the person")
             for s in video["segs"] if s["end"] <= t + 1e-6 and s.get("x")]
    return "\n".join(lines[-25:])


class Balance:
    """Greedy yes/no balancer for boolean questions."""

    def __init__(self) -> None:
        self.c: collections.Counter = collections.Counter()

    def want_yes(self, rng: random.Random) -> bool:
        if abs(self.c["yes"] - self.c["no"]) <= 1:
            return rng.random() < 0.5
        return self.c["yes"] < self.c["no"]

    def add(self, pol: str) -> None:
        self.c[pol] += 1


def state_timelines(video: dict[str, Any]) -> tuple[dict[tuple[int, str], list], dict[int, list]]:
    """{(object, state key): [(event segment, value)...]} and per-object touch segments (for location)."""
    tl: dict[tuple[int, str], list] = collections.defaultdict(list)
    touch: dict[int, list] = collections.defaultdict(list)
    for s in video["segs"]:
        for i in s["objs"]:
            touch[i].append(s)
        if not s["usable"]:
            continue
        spec = VERB[s["label"]]
        if spec[2]:
            tl[(s["xid"], spec[2])].append((s, spec[3]))
    keys: dict[int, set] = collections.defaultdict(set)
    for (xid, key) in tl:
        keys[xid].add(key)
    for xid, ks in keys.items():
        if "open" in ks and "cover" in ks:  # two vocabularies for one state
            tl.pop((xid, "open"), None)
            tl.pop((xid, "cover"), None)
    return tl, touch


def intervals(video: dict[str, Any], xid: int, key: str, events: list, touch: dict[int, list]) -> list[tuple]:
    """Known-state intervals [(lo, hi, value, cause segment)] of one object/state key."""
    out = []
    first_seg, first_val = events[0]
    if key == "loc":
        init: Any = ("in", first_seg["y"]) if first_val == "out" else (f"not_{first_val}", first_seg["y"])
    else:
        init = not first_val
    if init is not None:
        out.append((1.5, first_seg["start"] - 0.4, init, None))
    for j, (s, val) in enumerate(events):
        lo = s["end"] + LEAD[0]
        hi = events[j + 1][0]["start"] - 0.4 if j + 1 < len(events) else video["dur"] - 0.3
        v = (val, s.get("y")) if key == "loc" else val
        if key == "loc":
            # any other segment touching the object, or an argument-less shuffle, ends what we know
            cut = [t["start"] for t in touch[xid] if t is not s and t["start"] > s["end"] - 0.1]
            cut += [d["start"] for d in video["disturb"]
                    if d["start"] > s["end"] - 0.1 and (not d["objs"] or xid in d["objs"])]
            if cut:
                hi = min(hi, min(cut) - 0.4)
            if val == "out":
                v = ("out", s.get("y"))
        out.append((lo, hi, v, s))
    return [(lo, hi, v, c) for lo, hi, v, c in out if hi - lo >= 0.3]


def sg_question(key: str, x: str, value: Any, prev_value: Any, turn_idx: int, persp: Persp, rng: random.Random,
                bal: Balance, use_pronoun: bool, alts: Iterable[str] = ()) -> tuple[str, str, str, str]:
    """(question, reference, polarity, kind) for the state of `x` at one turn."""
    noun = pron(x) if use_pronoun else f"the {x}"
    b = "are" if plural(x) else "is"
    agent = persp.agent
    still = turn_idx > 0 and prev_value == value
    changed = turn_idx > 0 and prev_value is not None and prev_value != value
    if key == "loc":
        kind, y = value[0], value[1]
        if kind in ("in", "on"):
            prep = kind
            if rng.random() < 0.4 and not still:
                q = rng.choice([f"Where {b} the {x} now?", f"Where {b} the {x} right now?"])
                return q, f"{pron(x).capitalize()} {b} {prep} the {y}.", "open", "loc_where"
            alt = [a for a in alts if a not in (x, y)]
            if bal.want_yes(rng) or not alt:
                if still:
                    q = f"{b.capitalize()} {noun} still {prep} the {y}?"
                    ref = f"Yes, {pron(x)} {b} still {prep} the {y}."
                else:
                    q = f"{b.capitalize()} the {x} {prep} the {y} now?"
                    ref = (f"Yes, {agent} put {obj_pron(x)} {prep} the {y}." if changed else
                           f"Yes, {pron(x)} {b} {prep} the {y}.")
                return q, ref, "yes", "loc_still" if still else "loc_yes"
            y2 = rng.choice(alt)
            return f"{b.capitalize()} {noun} {prep} the {y2} now?", f"No, {pron(x)} {b} {prep} the {y}.", "no", \
                "loc_other_place"
        if kind.startswith("not_"):
            prep = kind[4:]
            return f"{b.capitalize()} the {x} {prep} the {y} right now?", f"No, {pron(x)} {b}n't {prep} the {y}.", \
                "no", "loc_not_yet"
        prev_in = prev_value is not None and prev_value[0] in ("in", "on")
        q = f"{b.capitalize()} {noun} still in the {y}?" if prev_in else f"{b.capitalize()} the {x} in the {y} now?"
        return q, f"No, {agent} took {obj_pron(x)} out of the {y}.", "no", "loc_taken_out"
    tw, fw = STATE_WORDS[key]
    actual = tw if value else fw
    yes = bal.want_yes(rng)
    asked = actual if yes else (fw if value else tw)
    if still:
        q = f"{b.capitalize()} {noun} still {asked}?"
    elif turn_idx > 0 and rng.random() < 0.3:
        q = f"What about now, {b} {noun} {asked}?"
    else:
        q = rng.choice([f"{b.capitalize()} {noun} {asked} right now?",
                        f"{b.capitalize()} {noun} {asked} at the moment?"])
    o = obj_pron(x)
    verb = {("open", True): "opened {o}", ("open", False): "closed {o}", ("power", True): "turned {o} on",
            ("power", False): "turned {o} off", ("fold", True): "folded {o}", ("fold", False): "unfolded {o}",
            ("cover", True): "covered {o}", ("cover", False): "uncovered {o}"}[(key, value)].format(o=o)
    if yes:
        ref = (f"Yes, {pron(x)} {b} still {actual}." if still else
               f"Yes, {agent} {verb}, so {pron(x)} {b} {actual} now." if changed else f"Yes, {pron(x)} {b} {actual}.")
    else:
        ref = f"No, {agent} {verb}, so {pron(x)} {b} {actual} now." if changed else f"No, {pron(x)} {b} {actual}."
    return q, ref, "yes" if yes else "no", f"{key}_{'still' if still else 'changed' if changed else 'state'}"


def make_sg(video: dict[str, Any], rng: random.Random, bal: Balance, persp: Persp,
            used: Iterable = frozenset()) -> dict[str, Any] | None:
    """State-grounding dialogue: 2-3 questions about one object's state, with a change between two of them."""
    used = set(used)
    tl, touch = state_timelines(video)
    cands = [(k, ev) for k, ev in tl.items() if ev and ("sg", k[0]) not in used]
    rng.shuffle(cands)
    for (xid, key), events in cands:
        ivs = intervals(video, xid, key, events, touch)
        if len(ivs) < 2:
            continue
        x = video["objs"][xid]
        alts = sorted({s["y"] for s in video["segs"] if s.get("y") and VERB[s["label"]][2] == "loc"})
        pairs = [(i, j) for i in range(len(ivs)) for j in range(i + 1, len(ivs)) if ivs[i][2] != ivs[j][2]]
        if not pairs:
            continue
        i, j = rng.choice(pairs)
        picks = [i, j]
        if rng.random() < 0.5:
            later = [k for k in range(j + 1, len(ivs)) if ivs[k][2] != ivs[j][2]]
            if later:
                picks.append(rng.choice(later))
            elif ivs[j][1] - ivs[j][0] >= DIALOGUE_MIN_GAP_S + 0.6:
                picks.append(j)  # persistence: same interval, later moment
        times: list[float] = []
        t_prev = -1.0
        seen = video["first_seen"].get(xid, 1e12)
        ys = {v[1] for _, _, v, _ in ivs if key == "loc" and v}
        yseen = max([video["first_seen"].get(i_, 1e12) for i_, lab in video["objs"].items() if lab in ys] or [0.0])
        for n, k in enumerate(picks):
            lo, hi = ivs[k][0], ivs[k][1]
            lo = max(lo, t_prev + DIALOGUE_MIN_GAP_S, seen + 0.5, yseen + 0.5)
            if n == 0:
                lo = max(lo, 4.0)
            if hi < lo:
                break
            t = round(rng.uniform(lo, min(hi, lo + 2.5)), 2)
            times.append(t)
            t_prev = t
        if len(times) < 2:
            continue
        picks = picks[:len(times)]
        turns, prev = [], None
        for n, (k, t) in enumerate(zip(picks, times)):
            val = ivs[k][2]
            use_pronoun = n > 0 and rng.random() < 0.6
            q, ref, pol, kind = sg_question(key, x, val, prev, n, persp, rng, bal, use_pronoun, alts)
            if pol != "open":
                bal.add(pol)
            turns.append({"t": t, "question": q, "reference": ref, "polarity": pol, "kind": kind,
                          "evidence": pt_evidence(video, t)})
            prev = val
        if not any(ivs[a][2] != ivs[b][2] for a, b in zip(picks, picks[1:])):
            continue
        return {"type": "sg", "subtype": f"sg_{key}", "entity": x, "turns": turns, "used": ["sg", xid]}
    return None


def latest_ended(segs: list[dict[str, Any]], t: float) -> dict[str, Any] | None:
    done = [s for s in segs if s["end"] <= t]
    return done[-1] if done else None


def t1_turn(seg: dict[str, Any], persp: Persp, rng: random.Random, ask_object: bool) -> tuple[str, str]:
    """First turn about `seg`: its object ("What did I just put into the bag?") or the action."""
    spec = VERB[seg["label"]]
    if ask_object:
        q = f"What {persp.did()} just {spec[1].format(y=seg.get('y', ''))}?"
    else:
        q = rng.choice([f"What {persp.did()} just do?", f"What {persp.did()} just do there?"])
    return q, f"{persp.agent_cap} just {seg_phrase(seg, '').strip()}."


def verb_past(seg: dict[str, Any]) -> str:
    """Past-tense action without its object: 'put into the bag', 'showed to the camera', 'opened'."""
    tpl = VERB[seg["label"]][0].replace("the {x} ", "").replace(" the {x}", "").replace(" it back", " back")
    return tpl.format(y=seg.get("y", ""))


def make_md(video: dict[str, Any], rng: random.Random, persp: Persp,  # noqa: C901 - one rule per dependency kind
            used: Iterable = frozenset()) -> dict[str, Any] | None:
    """Multi-turn dependency dialogue over the video's usable segments in time order."""
    used = set(used)
    segs = [s for s in video["segs"] if s["usable"]]
    allsegs = video["segs"]
    if len(segs) < 2:
        return None
    kinds = ["md_next", "md_after", "md_before", "md_same", "md_restate", "md_where"]
    rng.shuffle(kinds)
    for kind in kinds:
        order = list(range(len(segs)))
        rng.shuffle(order)
        # "Showing something to the camera" dominates Perception Test; try other actions first most of the time
        if rng.random() < 0.7:
            order.sort(key=lambda i: segs[i]["label"] == "Showing something to the camera")
        for ai in order:
            a = segs[ai]
            if ("md", ai) in used:
                continue
            t1 = round(a["end"] + rng.uniform(*LEAD), 2)
            if t1 < 2.0 or t1 > video["dur"] - 0.3 or latest_ended(allsegs, t1) is not a:
                continue
            ask_obj = kind in ("md_next", "md_same", "md_where") or rng.random() < 0.5
            q1, r1 = t1_turn(a, persp, rng, ask_obj)
            turns = [{"t": t1, "question": q1, "reference": r1, "polarity": "open", "kind": "md_first"}]
            b = None
            if kind in ("md_next", "md_restate", "md_where"):
                nxt = [s for s in allsegs if s["start"] >= a["end"] - 0.2 and a["xid"] in s["objs"] and s is not a]
                if not nxt or not nxt[0]["usable"] or nxt[0]["xid"] != a["xid"]:
                    if kind != "md_where":
                        continue
                b = nxt[0] if nxt else None
            if kind == "md_after":
                later = [s for s in allsegs if s["start"] >= a["end"] - 0.2]
                if not later or not later[0]["usable"] or (len(later) > 1 and later[1]["start"] < later[0]["end"]):
                    continue
                b = later[0]
            if kind in ("md_next", "md_after", "md_restate"):
                t2 = round(b["end"] + rng.uniform(*LEAD), 2)
                if t2 - t1 < DIALOGUE_MIN_GAP_S or t2 > video["dur"] - 0.3:
                    continue
                if kind == "md_next":
                    q2 = rng.choice([f"What {persp.did()} do with {obj_pron(a['x'])} after that?",
                                     f"And what happened to {obj_pron(a['x'])} next?"])
                    r2 = f"{seg_phrase(b, persp.agent, use_pronoun=True).capitalize()}."
                elif kind == "md_after":
                    q2 = rng.choice([f"And what {persp.did()} do right after that?", "What came right after that?"])
                    r2 = f"Right after that, {seg_phrase(b, persp.agent)}."
                else:
                    q2 = (f"After {seg_phrase(a, persp.subj_q)}, what did {'I' if persp.kind == 'first' else 'they'} "
                          f"do next?")
                    r2 = f"Next, {seg_phrase(b, persp.agent)}."
                turns.append({"t": t2, "question": q2, "reference": r2, "polarity": "open", "kind": kind})
            elif kind == "md_before":
                prev = [s for s in allsegs if s["end"] <= a["start"] + 0.2]
                if not prev or not prev[-1]["usable"]:
                    continue
                p = prev[-1]
                t2 = round(t1 + rng.uniform(DIALOGUE_MIN_GAP_S, DIALOGUE_MIN_GAP_S + 1.5), 2)
                if t2 > video["dur"] - 0.3 or latest_ended(allsegs, t2) is not a:
                    continue
                turns.append({"t": t2, "question": f"And what {persp.had} done just before that?",
                              "reference": f"Just before that, {seg_phrase(p, persp.agent)}.", "polarity": "open",
                              "kind": kind})
            elif kind == "md_same":
                same = [s for s in segs if s["label"] == a["label"] and s["start"] >= a["end"] - 0.2 and s is not a]
                if not same:
                    continue
                b = same[0]
                t2 = round(b["end"] + rng.uniform(*LEAD), 2)
                if t2 - t1 < DIALOGUE_MIN_GAP_S or t2 > video["dur"] - 0.3 or latest_ended(allsegs, t2) is not b:
                    continue
                q2 = rng.choice([f"Is what {persp.subj_q} just {verb_past(b)} the same thing as before?",
                                 f"Was that the same thing {persp.subj_q} {verb_past(a)} earlier?"])
                if b["xid"] == a["xid"]:
                    r2, pol = f"Yes, it's the {b['x']} again.", "yes"
                else:
                    r2, pol = f"No, this time it's the {b['x']}; before it was the {a['x']}.", "no"
                turns.append({"t": t2, "question": q2, "reference": r2, "polarity": pol, "kind": kind})
            elif kind == "md_where":
                spec = VERB[a["label"]]
                if spec[2] != "loc" or spec[3] not in ("in", "on"):
                    continue
                prep = "in" if spec[3] == "in" else "on"
                if b is not None and b["usable"] and b["label"] == "Taking something out of something" \
                        and b.get("yid") == a.get("yid"):
                    t2 = round(b["end"] + rng.uniform(*LEAD), 2)
                    q2 = rng.choice([f"Is {pron(a['x'])} still there?",
                                     f"{be(a['x']).capitalize()} {pron(a['x'])} still {prep} the {a['y']}?"])
                    r2, pol = f"No, {persp.agent} took {obj_pron(a['x'])} out of the {a['y']}.", "no"
                else:
                    stop = b["start"] - 0.4 if b is not None else video["dur"] - 0.3
                    dist = [d["start"] - 0.4 for d in video["disturb"]
                            if d["start"] > a["end"] and (not d["objs"] or a["xid"] in d["objs"])]
                    stop = min([stop] + dist)
                    lo = t1 + DIALOGUE_MIN_GAP_S
                    if stop < lo:
                        continue
                    t2 = round(rng.uniform(lo, min(stop, lo + 3.0)), 2)
                    q2 = rng.choice([f"Is {pron(a['x'])} still there?",
                                     f"{be(a['x']).capitalize()} {pron(a['x'])} still {prep} the {a['y']}?",
                                     f"Where {be(a['x'])} {pron(a['x'])} now?"])
                    if q2.startswith("Where"):
                        r2, pol = f"{pron(a['x']).capitalize()} {be(a['x'])} still {prep} the {a['y']}.", "open"
                    else:
                        r2, pol = f"Yes, {pron(a['x'])} {be(a['x'])} still {prep} the {a['y']}.", "yes"
                if t2 - t1 < DIALOGUE_MIN_GAP_S or t2 > video["dur"] - 0.3:
                    continue
                turns.append({"t": t2, "question": q2, "reference": r2, "polarity": pol, "kind": kind})
            # optional third turn: "And after that?" on the next segment (no overlap)
            if len(turns) == 2 and rng.random() < 0.4 and kind in ("md_next", "md_after", "md_restate"):
                later = [s for s in allsegs if s["start"] >= b["end"] - 0.2]
                if later and later[0]["usable"] and (len(later) == 1 or later[1]["start"] >= later[0]["end"]):
                    c = later[0]
                    t3 = round(c["end"] + rng.uniform(*LEAD), 2)
                    if t3 - turns[-1]["t"] >= DIALOGUE_MIN_GAP_S and t3 <= video["dur"] - 0.3:
                        turns.append({"t": t3, "question": "And after that?",
                                      "reference": f"After that, {seg_phrase(c, persp.agent)}.", "polarity": "open",
                                      "kind": "md_after"})
            for tt in turns:
                tt["evidence"] = pt_evidence(video, tt["t"])
            return {"type": "md", "subtype": kind, "mixed": kind == "md_where", "entity": a["x"], "turns": turns,
                    "used": ["md", ai]}
    return None


def pt_round(videos: list[dict[str, Any]], rnd: dict[str, Any], skip: set[str]) -> tuple[list[dict], dict]:
    """One build round of Perception Test dialogues (each round starts from the same seeded video order)."""
    videos = list(videos)
    rng = substream("pt_items")
    rng.shuffle(videos)
    bal, items, stats = Balance(), [], collections.Counter()
    want = {"sg": rnd["pt_sg"], "md": rnd["pt_md"]}
    have: collections.Counter = collections.Counter()
    if not any(want.values()):
        return items, dict(stats)
    for v in videos:
        if v["path"] in skip:
            continue
        used: set = set()
        order = ["sg", "md"] if rng.random() < 0.5 else ["md", "sg"]
        for n in range(rnd["pt_max_per_video"]):
            typ = order[n % 2]
            if have[typ] >= want[typ]:
                typ = order[(n + 1) % 2]
                if have[typ] >= want[typ]:
                    break
            r = substream(f"pt:{v['video_id']}:{typ}" + (f":{n}" if n >= 2 else ""))
            persp = Persp("first" if r.random() < 0.5 else "observer")
            conv = make_sg(v, r, bal, persp, used) if typ == "sg" else make_md(v, r, persp, used)
            if not conv:
                stats[f"{typ}:none"] += 1
                continue
            used.add(tuple(conv.pop("used")))
            cid = f"perception_test:pt_{typ}_{v['video_id']}" + (f"_{n}" if n >= 2 else "")
            items.append({"id": cid, "video_id": v["video_id"], "video_src": v["path"], "clip_start_s": 0.0,
                          "duration_s": round(v["dur"], 2), "perspective": persp.kind,
                          "system": SYSTEM_PROMPTS[r.randrange(len(SYSTEM_PROMPTS))], **conv})
            have[typ] += 1
            stats[f"{typ}:ok"] += 1
        if all(have[k] >= want[k] for k in want):
            break
    return items, dict(stats)


def perception_test_dialogues(cfg: dict[str, Any], st: dict[str, Any], sources: dict[str, dict[str, Any]]
                              ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from data_gen import sources as source_lib

    if not st["dialogue"]["perception_test"]["enabled"] or "perception_test" not in source_lib.enabled(cfg):
        return [], {"skipped": "disabled"}
    # The adapter loads the official train annotations and asserts the split, the disjointness from the valid-split
    # id lists and that every video is on disk.
    ctx = source_lib.Context(cfg, "perception_test", paths.data_dir(STEP) / "perception_test")
    annotations, _, layout = source_lib.adapter("perception_test")._load_split(ctx)
    videos = pt_load_videos(annotations, layout["videos"], set(), check_files=False)
    by_native = {(s.get("meta") or {}).get("native_id"): s for s in sources.values()
                 if s.get("dataset") == "perception_test"}
    convs, report, skip = [], {}, set()
    for i, rnd in enumerate(st["dialogue"]["rounds"]):
        items, stats = pt_round(videos, rnd, skip)
        report[f"round{i}"] = stats
        skip |= {it["video_src"] for it in items}
        for it in items:
            problem = spacing_problem(it, it["duration_s"])
            if problem:
                report[f"round{i}"][problem] = report[f"round{i}"].get(problem, 0) + 1
                continue
            src = by_native.get(it["video_id"]) or {"source_id": f"perception_test:{it['video_id']}",
                                                    "dataset": "perception_test", "view": "third_person",
                                                    "video_path": it["video_src"], "audio_path": None,
                                                    "duration_s": it["duration_s"]}
            convs.append(dialogue_conversation(it, src["source_id"], media_meta(src, "perception_test"), st))
    return convs, report


# ================================================================================================================
# Ego-Exo4D dialogues (LLM writer + independent LLM verifier over the verified timeline)
# ================================================================================================================

ASK_BACK = re.compile(r"\byou (said|mentioned|told me( about)?|just said|named|described|pointed out)\b", re.I)
DEP_KINDS = {
    "next_action": "what the user did with the thing / place / person named in an earlier answer AFTER that",
    "previous_action": "what the user did right BEFORE the action named in an earlier answer",
    "same_or_different": "whether something now is the same one (object, place, hand, tool) as in an earlier answer; "
                         "the answer starts with \"Yes\" or \"No\" and says what differs",
    "attribute_followup": "a detail (color, side, which hand, where) of the thing named in an earlier answer",
    "where_now": "where the thing named in an earlier answer is now, or whether it is still there / still held",
    "restate": "the question restates the earlier answer in its own words and asks what came next or before (\"After "
               "I put the lid on the pot, what did I grab?\")",
}


def text_gate(q: str, a: str) -> str:
    """`sources.text_ok`, except that a follow-up may refer to the assistant's earlier answer ("the one you said")."""
    return text_ok([ASK_BACK.sub("it was said", q)], a)


def polarity(answer: str) -> str:
    a = answer.strip().lower()
    return "yes" if a.startswith("yes") else "no" if a.startswith("no") else "open"


def make_ee_item(slot: dict[str, Any], track: dict[str, Any], events: list[dict[str, Any]], writer: Any,
                 checker: Any) -> tuple[dict[str, Any] | None, str]:
    """Write + verify one Ego-Exo4D dialogue for a slot; returns (item | None, status)."""
    rng = random.Random(f"mt_ee:{slot['seed']}")
    typ, view, dur = slot["type"], track["view"], float(track["duration_s"])
    lo, hi = slot["seg"]
    floor = min(25.0, dur * 0.5)  # the last turn comes >= 25 s into the take when possible
    ev_times = [V.event_time(e) for e in events if lo <= V.event_time(e) <= hi and V.event_time(e) >= floor]
    if not ev_times:
        return None, "no_events_in_slot"
    tq = min(round(rng.choice(ev_times) + rng.uniform(0.5, 2.0), 2), dur - 0.5)
    t0 = max(0.0, tq - rng.choice([45.0, 60.0, 90.0, 120.0]))
    facts = V.render_facts(events, t0, tq)
    if len(facts.splitlines()) < 6:
        return None, "too_few_facts"
    if typ == "md":
        n_turns = rng.choice([2, 3, 3, 4])
        deps = [rng.choice(list(DEP_KINDS)) for _ in range(n_turns - 1)]
        same_rule = (f'A same_or_different turn must have the correct answer "{rng.choice(["Yes", "No"])}".'
                     if "same_or_different" in deps else "")
        task = load_prompt("step3_dialogue_md").format(
            n_turns=n_turns, deps=", ".join(deps), same_rule=same_rule,
            dep_desc="\n".join(f"- {k}: {v}" for k, v in DEP_KINDS.items()))
    else:
        n_turns = rng.choice([2, 2, 3])
        deps = []
        task = load_prompt("step3_dialogue_sg").format(n_turns=n_turns, yn=rng.choice(["Yes", "No"]))
    w = V.ask_json(writer, load_prompt("step2_egoexo_common").format(view_hdr=V.view_header(view), facts=facts)
                   + "\n\n" + task, temperature=0.7, max_tokens=2048)
    turns = w.get("turns") or []
    if not w.get("ok") or not isinstance(turns, list) or len(turns) < 2:
        return None, "write_declined"
    try:
        ats = [float(x.get("at", 0)) for x in turns]
    except (TypeError, ValueError, AttributeError):
        return None, "bad_turn_times"
    # Repair instead of drop: the last turn is the anchor (<= 0), earlier turns move back to keep >= 4 s gaps and the
    # window start moves back when needed; every turn is then verified on the facts up to its repaired moment.
    if ats[-1] > 0.01 or any(b < a for a, b in zip(ats, ats[1:])):
        return None, "bad_turn_times"
    for j in range(len(ats) - 2, -1, -1):
        ats[j] = min(ats[j], ats[j + 1] - 4.0)
    if tq + ats[0] < 4.0:
        return None, "bad_turn_times"
    t0 = min(t0, round(tq + ats[0] - 4.0, 2))
    qs = [str(x.get("question") or "").strip() for x in turns]
    ans = [str(x.get("answer") or "").strip() for x in turns]
    if not all(qs) or not all(ans):
        return None, "write_declined"
    for q, a in zip(qs, ans):
        bad = text_gate(q, a)
        if bad:
            return None, bad
    # Every turn is re-answered by the checker from the facts up to its own moment plus the earlier dialogue; the
    # longest agreeing prefix is kept.
    written = [{"question": q, "answer": a, "question_time_s": tq + at} for at, q, a in zip(ats, qs, ans)]
    _, log = V.verified_prefix(checker, written, events, view, t0, min_turns=2, max_tokens=4096)
    kept = []
    for k, entry in enumerate(x for x in log if x["status"] == "ok"):
        tk = written[k]["question_time_s"]
        kept.append({"t": round(tk, 2), "question": qs[k], "reference": ans[k], "polarity": polarity(ans[k]),
                     "kind": "first" if k == 0 else (deps[k - 1] if typ == "md" and k - 1 < len(deps) else typ),
                     "solver_answer": entry["solver_answer"], "evidence": V.render_facts(events, t0, tk, ref=tk)})
    if len(kept) < 2:
        return None, "verify_failed_turn%d" % (len(kept) + 1)
    return {"type": typ, "subtype": f"ee_{typ}", "mixed": typ == "md" and "where_now" in deps[:len(kept) - 1],
            "entity": w.get("entity", ""), "turns": kept, "clip_start_s": round(t0, 2),
            "gen_model": getattr(writer, "model", ""), "verify_model": getattr(checker, "model", ""),
            "n_turns_written": len(turns)}, "ok"


def plan_slots(tracks: list[dict[str, Any]], every_s: float, types: list[str], tag: str = "") -> list[dict[str, Any]]:
    """One slot per `every_s` seconds of each track (>= 1); the type alternates by a seeded draw."""
    slots = []
    for t in tracks:
        dur = float(t["duration_s"])
        n = max(1, int(round(dur / every_s)))
        for i in range(n):
            typ = types[int(substream(f"slot:{t['video_uid']}:{tag}{i}").random() * len(types))]
            slots.append({"video_uid": t["video_uid"], "type": typ, "seed": f"{t['video_uid']}:{tag}{i}",
                          "seg": [round(dur * i / n, 2), round(dur * (i + 1) / n, 2)]})
    return slots


def ee_tracks(sources: dict[str, dict[str, Any]], timelines: dict[str, list], dataset: str) -> list[dict[str, Any]]:
    tracks = []
    for sid in sorted(sources):
        s = sources[sid]
        if s.get("dataset") != dataset or s.get("view") not in V.VIEW_PROMPT or sid not in timelines:
            continue
        if s.get("split", "train") != "train":
            raise ValueError(f"{sid}: only training-split takes may be used")
        meta = s.get("meta") or {}
        tracks.append({"video_uid": sid, "view": s["view"], "duration_s": float(s.get("duration_s") or 0.0),
                       "take_uid": meta.get("take_uid") or meta.get("native_id"), "source": s})
    return tracks


def ee_round_plan(tracks: list[dict[str, Any]], rnd: dict[str, Any], used: list[dict[str, Any]]) -> list[dict]:
    """Shuffled slot plan of one round, skipping slots (and optionally footage) used by earlier rounds."""
    slots = plan_slots(tracks, rnd["ee_every_s"], ["md", "sg"], rnd["ee_seed_tag"])
    skip = {it["slot"] for it in used}
    windows: dict[str, list] = collections.defaultdict(list)
    for it in used:
        windows[it["video_id"]].append((float(it["clip_start_s"]), max(float(x["t"]) for x in it["turns"])))
    slots = [s for s in slots if s["seed"] not in skip]
    if rnd["ee_skip_overlap"]:
        slots = [s for s in slots if not any(s["seg"][0] < b and s["seg"][1] > a for a, b in windows[s["video_uid"]])]
    substream("ee_slots").shuffle(slots)
    return slots[: rnd["ee_max_slots"]]


def _shard_tag(shard: int, num_shards: int) -> str:
    return f"shard-{shard:03d}-of-{num_shards:03d}"


def ee_round_files(work: Path, i: int) -> list[str]:
    return sorted(glob.glob(str(work / f"dialogue_egoexo.r{i}.shard-*.jsonl")))


def ee_round_done(work: Path, i: int) -> bool:
    """A round is complete when every shard that worked on it left its done marker."""
    markers = glob.glob(str(work / f"dialogue_egoexo.r{i}.shard-*.done"))
    if not markers:
        return False
    n = int(re.search(r"-of-(\d+)", markers[0]).group(1))
    return len(markers) == n


def ee_kept(work: Path, i: int, plan: list[dict[str, Any]], rnd: dict[str, Any]) -> list[dict[str, Any]]:
    """Items of round i: per type, the first `ee_<type>` successes in plan order."""
    results = {}
    for path in ee_round_files(work, i):
        for r in io.read_jsonl(path):
            if r.get("item"):
                results[r["slot"]] = r["item"]
    have: collections.Counter = collections.Counter()
    want = {"md": rnd["ee_md"], "sg": rnd["ee_sg"]}
    out = []
    for slot in plan:
        item = results.get(slot["seed"])
        if item and have[item["type"]] < want[item["type"]]:
            have[item["type"]] += 1
            out.append(item)
    return out


def run_ee_dialogues(cfg: dict[str, Any], st: dict[str, Any], data: dict[str, Any], work: Path, shard: int,
                     num_shards: int, limit: int, dry_run: bool, clients: dict[str, Any] | None = None) -> None:
    """Write + verify Ego-Exo4D dialogues for this shard, round by round (resumable per slot)."""
    from omnistream import llm

    spec = st["dialogue"]["egoexo4d"]
    if not spec["enabled"]:
        return
    tracks = ee_tracks(data["sources"], data["timelines"], spec["dataset"])
    by_uid = {t["video_uid"]: t for t in tracks}
    events_cache: dict[str, list] = {}
    used: list[dict[str, Any]] = []
    for i, rnd in enumerate(st["dialogue"]["rounds"]):
        if not (rnd["ee_md"] or rnd["ee_sg"]):
            continue
        if i and not all(ee_round_done(work, j) for j in range(i) if st["dialogue"]["rounds"][j]["ee_md"]
                         or st["dialogue"]["rounds"][j]["ee_sg"]):
            print(f"[dialogue] round {i}: waiting for every shard to finish the earlier rounds", flush=True)
            return
        plan = ee_round_plan(tracks, rnd, used)
        mine = plan[shard::num_shards] if num_shards > 1 else plan
        mine = mine[:limit] if limit else mine
        out = work / f"dialogue_egoexo.r{i}.{_shard_tag(shard, num_shards)}.jsonl"
        done = {r["slot"]: r for r in io.read_jsonl(out)} if out.exists() else {}
        quota = {t: math.ceil(rnd[f"ee_{t}"] / num_shards) for t in ("md", "sg")}
        have = collections.Counter(r["item"]["type"] for r in done.values() if r.get("item"))
        todo = [s for s in mine if s["seed"] not in done]
        print(f"[dialogue] round {i}: plan {len(plan)} slots, shard {len(mine)}, todo {len(todo)}, have {dict(have)}",
              flush=True)
        if dry_run:
            continue
        if clients is None:
            clients = {role: llm.client(cfg["llm"][spec[role]]) for role in ("writer", "checker")}

        def one(slot: dict[str, Any]) -> dict[str, Any]:
            track = by_uid[slot["video_uid"]]
            uid = slot["video_uid"]
            if uid not in events_cache:
                events_cache[uid] = sorted(data["timelines"].get(uid, []), key=V.event_time)
            try:
                item, why = make_ee_item(slot, track, events_cache[uid], clients["writer"], clients["checker"])
            except Exception as error:  # noqa: BLE001 - not recorded below: the slot is retried by the next run
                return {"slot": slot["seed"], "status": f"error:{type(error).__name__}", "item": None}
            if item:
                src = track["source"]
                r = substream(f"ee_sys:{slot['seed']}")
                item = {"id": f"egoexo4d:ee_{slot['type']}_{slot['seed'].replace(':', '_')}", "slot": slot["seed"],
                        "video_id": uid, "take_uid": track["take_uid"], "perspective": "first",
                        "system": SYSTEM_PROMPTS[r.randrange(len(SYSTEM_PROMPTS))], "source_id": src["source_id"],
                        **item}
            return {"slot": slot["seed"], "status": why, "item": item}

        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as handle:
            for start in range(0, len(todo), spec["workers"]):
                chunk = [s for s in todo[start:start + spec["workers"]] if have[s["type"]] < quota[s["type"]]]
                for res in parallel_map(one, chunk, spec["workers"]):
                    if res["status"].startswith("error:"):
                        continue  # not recorded: retried by the next run
                    if res.get("item"):
                        have[res["item"]["type"]] += 1
                    handle.write(json.dumps(res, ensure_ascii=False) + "\n")
                    done[res["slot"]] = res
                handle.flush()
        # The shard's share of the round is finished when every slot was tried or its type quota is full.
        left = [s for s in mine if s["seed"] not in done and have[s["type"]] < quota[s["type"]]]
        if not left and not limit:
            (work / f"dialogue_egoexo.r{i}.{_shard_tag(shard, num_shards)}.done").write_text("")
        if not ee_round_done(work, i):
            print(f"[dialogue] round {i}: {len(left)} slots left in this shard; rerun to continue", flush=True)
            return
        used += ee_kept(work, i, plan, rnd)


def egoexo_dialogues(st: dict[str, Any], data: dict[str, Any], work: Path) -> tuple[list[dict[str, Any]], dict]:
    """Assemble the Ego-Exo4D dialogues of every finished round (quota in plan order + timing rules)."""
    spec = st["dialogue"]["egoexo4d"]
    if not spec["enabled"]:
        return [], {}
    tracks = ee_tracks(data["sources"], data["timelines"], spec["dataset"])
    by_uid = {t["video_uid"]: t for t in tracks}
    convs, report, used = [], {}, []
    for i, rnd in enumerate(st["dialogue"]["rounds"]):
        if not (rnd["ee_md"] or rnd["ee_sg"]):
            continue
        plan = ee_round_plan(tracks, rnd, used)
        items = ee_kept(work, i, plan, rnd)
        used += items
        report[f"round{i}"] = {"items": len(items), "complete": ee_round_done(work, i)}
        for it in items:
            track = by_uid.get(it["video_id"])
            if track is None or spacing_problem(it, track["duration_s"]):
                report[f"round{i}"]["timing_drop"] = report[f"round{i}"].get("timing_drop", 0) + 1
                continue
            convs.append(dialogue_conversation(it, track["source"]["source_id"],
                                               media_meta(track["source"], spec["dataset"]), st))
    return convs, report


# ================================================================================================================
# Stages
# ================================================================================================================

def run_follow_up(cfg: dict[str, Any], st: dict[str, Any], data: dict[str, Any], work: Path, shard: int,
                  num_shards: int, limit: int, dry_run: bool, clients: dict[str, Any] | None = None) -> None:
    spec = st["follow_up"]
    plans, _ = chronological_plan(data["chronological"], data["sources"], st["chronological"])
    mine = plans[shard::num_shards] if num_shards > 1 else plans
    mine = mine[:limit] if limit else mine
    print(f"[follow_up] {len(plans)} chronological conversations, {len(mine)} in this shard", flush=True)
    if dry_run or not spec["enabled"] or not mine:
        return
    if clients is None:
        from omnistream import llm
        clients = {"generator": llm.client(cfg["llm"][spec["generator"]]),
                   "verifier": llm.client(cfg["llm"][spec["verifier"]])}
    generate = _json_caller(clients["generator"], spec["temperature"])
    verify = _json_caller(clients["verifier"], spec["temperature"])

    def one(plan: dict[str, Any]) -> dict[str, Any]:
        rewrite, verdict = naturalize(follow_up_turns(plan), generate, verify, spec["max_rounds"])
        return {"conv_id": plan["conv_id"], "rewrite": rewrite, "verdict": verdict}

    # a failed conversation is not recorded and is retried by the next run
    V.resumable_results(mine, "conv_id", work, "follow_up", one, shard, num_shards, spec["workers"])


def assemble(cfg: dict[str, Any], st: dict[str, Any], data: dict[str, Any], work: Path, limit: int = 0,
             dry_run: bool = False) -> dict[str, Any]:
    """Build every conversation and write conversations.jsonl (+ a report)."""
    sources = data["sources"]
    report: dict[str, Any] = collections.defaultdict(dict)
    results = V.cached_results(work, "follow_up", "conv_id")
    plans, singles = chronological_plan(data["chronological"], sources, st["chronological"])
    convs: list[dict[str, Any]] = []
    for plan in plans:
        conv = chronological_conversation(plan, results.get(plan["conv_id"]), sources.get(plan["source_id"]))
        if conv:
            convs.append(conv)
    for qa in singles:
        if SELF_COUNT.search(qa.get("question") or ""):
            continue  # a question-count question cannot open a conversation
        conv = qa_conversation(qa, sources.get(qa["source_id"]), st, builder="chronological")
        conv["conv_id"] = f"chrono_single:{qa['qa_id']}"
        convs.append(conv)
    report["chronological"] = {"conversations": len(plans), "singles": len(singles),
                               "follow_up_results": sum(1 for p in plans if p["conv_id"] in results)}
    for qa in data["qa"]:
        convs.append(qa_conversation(qa, sources.get(qa["source_id"]), st))
    report["single"] = {"qa": len(data["qa"])}
    pt, report["perception_test"] = perception_test_dialogues(cfg, st, sources)
    ee, report["egoexo4d"] = egoexo_dialogues(st, data, work)
    convs += pt + ee
    if limit:
        convs = convs[:limit]
    report["totals"] = {"conversations": len(convs), "turns": sum(len(c["turns"]) for c in convs),
                        "by_builder": dict(collections.Counter(c["meta"]["builder"] for c in convs)),
                        "by_kind": dict(collections.Counter(c["kind"] for c in convs))}
    if not dry_run:
        io.write_jsonl(work / "conversations.jsonl", convs)
        (work / "conversations.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["totals"], indent=1), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "follow_up", "dialogue", "assemble"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: at most N conversations / slots per stage")
    ap.add_argument("--dry_run", action="store_true", help="print the plan; no LLM calls, no outputs")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.num_shards:
        ap.error("--shard must be in [0, --num_shards)")
    cfg = config_lib.load(a.config)
    st = settings(cfg)
    work = paths.data_dir(STEP)
    data = load_inputs(st)
    print(f"[inputs] sources {len(data['sources'])}, timelines {len(data['timelines'])}, chronological QA "
          f"{len(data['chronological'])}, other QA {len(data['qa'])}", flush=True)
    if a.stage in ("all", "follow_up"):
        run_follow_up(cfg, st, data, work, a.shard, a.num_shards, a.limit, a.dry_run)
    if a.stage in ("all", "dialogue"):
        run_ee_dialogues(cfg, st, data, work, a.shard, a.num_shards, a.limit, a.dry_run)
    if a.stage == "assemble" or (a.stage == "all" and a.num_shards == 1):
        assemble(cfg, st, data, work, a.limit, a.dry_run)
    elif a.stage == "all":
        print("[assemble] run `--stage assemble` once every shard has finished", flush=True)


if __name__ == "__main__":
    main()
