#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-turn context-use verifier for streaming conversations.

Judges whether the assistant's latest answer in a multi-turn conversation correctly uses the
conversation so far: references to earlier turns ("that one", "the second thing you mentioned"),
follow-ups ("then", "again"), running counts ("so far"), constraints set earlier, and corrections.
The judge (local gpt-oss-20b, the same backend `rewards/judge.py` uses) sees only the text transcript
(earlier user questions and assistant answers), the latest question, the candidate answer, and the
reference answer when one exists. It never sees the video.

Two uses:

1. Data filter for multi-turn SFT rows.
2. GRPO reward: rows with `reward_type: "context"` are scored by `context_reward` from
   `rewards.judge.score_one`; reward = the judge's score in [0, 1].

A cheap rule (`needs_context`) first decides whether the latest turn depends on earlier turns at
all. Turns it rejects are marked `uses_context="na"` and skip the judge (reward 1.0, `judged=False`);
the first turn of a conversation is always "na".
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Sequence

CONTEXT_REWARD_TYPE = "context"
CONTEXT_VERSION = 4

# Strong history cues: running counts, explicit back-references, repetition, corrections, and
# references to the assistant's or user's own earlier turns.
_STRONG_CUES = re.compile(
    r"(?ix)\b("
    r"so\s+far|until\s+now|up\s+to\s+now|again|earlier|before|already|previous(ly)?|last\s+time|"
    r"you\s+(just\s+)?(said|mentioned|told|answered|suggested|listed|recommended)|"
    r"(that|the\s+other|the\s+same|the\s+first|the\s+second|the\s+third|the\s+last)\s+one|"
    r"instead|anymore|any\s+more|still|"
    r"how\s+many\s+(times|questions|things)|what\s+did\s+i\s+(just\s+)?(ask|say|tell)|"
    r"(my|the)\s+(last|previous|first|earlier)\s+(question|request|answer)|"
    r"first\s+thing|second\s+thing|next\s+step|after\s+that|as\s+i\s+said|like\s+i\s+said|"
    r"remember|correction|actually|change\s+(that|it)|update\s+(that|it)|final\s+plan|so\s+the\s+plan|(is|are)\s+left|remaining|in\s+total|altogether|now(?=\s*\?)"
    r")\b"
)
# Weak cues only count at the start of the question (conversational follow-up connectors).
_LEADING_CONNECTOR = re.compile(r"(?i)^\s*(and|then|so|also|ok(ay)?,?\s+(so|and)|what\s+about|how\s+about|and\s+then)\b")


def needs_context(question: str, turn_index: int) -> bool:
    """Return True when the latest question plausibly depends on earlier conversation turns."""

    if turn_index <= 0:
        return False
    text = str(question or "")
    return bool(_STRONG_CUES.search(text) or _LEADING_CONNECTOR.search(text))


CONTEXT_JUDGE_SYSTEM = """You check whether the assistant's latest answer in a multi-turn conversation about a live audio-video stream correctly uses the conversation so far. You do NOT see the video: judge only against the transcript, and against the reference answer when one is given.
Return exactly one JSON object and no prose. Schema:
{"uses_context": "yes|no|na", "evidence_turn": <number of the earlier turn the answer must rely on, or null>, "consistent_with_history": "yes|no", "contradiction": "<EXACT quote copied from the transcript that the answer cannot be true together with, or null>", "score": <number between 0 and 1>, "reason": "<brief>"}
Definitions:
- uses_context = "yes" if the latest question depends on earlier turns (a reference to something said before, a follow-up, a running count "so far", a correction, or a constraint/rule set earlier) and the answer resolves that dependency correctly.
- uses_context = "no" if the latest question depends on earlier turns but the answer ignores, forgets, or misresolves them (for example answers as if there were no earlier turns, refers to the wrong earlier item, or breaks a rule the user set earlier).
- uses_context = "na" if the latest question does not depend on earlier turns at all.
- consistent_with_history = "no" if the answer contradicts a fact, count, choice, or rule stated or accepted in earlier turns (including an earlier assistant answer) without acknowledging a correction; otherwise "yes".
- When a reference answer is given it is the correct answer to the latest question. An answer that disagrees with the reference because it ignored or contradicted the history must get uses_context="no" or consistent_with_history="no".
- score: 1.0 when the answer uses the context correctly and is consistent; 0.0 when it contradicts the history or clearly ignores it; partial credit for partially correct use.
Important: the assistant watches the video and you do not. Facts in the answer that are absent from the transcript come from the video: they are NOT a contradiction and NOT ignoring context. A question about earlier events in the video (what did I do before X, the first thing I did, what am I hearing now, where is the thing I picked up) does not depend on the conversation unless the transcript already states the relevant fact; mark it "na". A new question about a different sound, object, or moment is not a contradiction of earlier answers about other moments. Only flag (uses_context="no" or consistent_with_history="no") when the answer conflicts with something explicitly stated in the transcript, or when the question explicitly relies on the conversation (an earlier answer, list, count, choice, or rule) and the answer gets that wrong or forgets it.
Judge context use and consistency only, not style, length, or tone."""


def render_transcript(history: Sequence[tuple[str, str]]) -> str:
    """Render earlier (user, assistant) turns as a plain transcript."""

    parts: list[str] = []
    for number, (user, assistant) in enumerate(history, start=1):
        parts.append(f"Turn {number} User: {str(user or '').strip()}")
        parts.append(f"Turn {number} Assistant: {str(assistant or '').strip()}")
    return "\n".join(parts) if parts else "(no earlier turns)"


def build_context_messages(
    history: Sequence[tuple[str, str]],
    question: str,
    candidate: str,
    reference: str | None = None,
) -> list[dict[str, str]]:
    """Build the judge conversation for one candidate answer."""

    lines = [
        "Conversation so far:",
        render_transcript(history),
        "",
        f"Latest question: {str(question or '').strip()}",
    ]
    if reference:
        lines.append(f"Reference answer (correct): {str(reference).strip()}")
    lines.append(f"Assistant's latest answer: {str(candidate or '').strip()}")
    return [
        {"role": "system", "content": CONTEXT_JUDGE_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _yes_no(value: Any, allowed: Iterable[str]) -> str:
    text = str(value or "").strip().lower()
    if text not in set(allowed):
        raise ValueError(f"unexpected label {value!r}")
    return text


def parse_context_verdict(text: str) -> dict[str, Any]:
    """Parse the last JSON object with the verifier schema from a judge completion."""

    decoder = json.JSONDecoder()
    raw = str(text or "")
    found: dict[str, Any] | None = None
    for candidate_text in (raw, raw.replace("\\'", "'")):
        for index, char in enumerate(candidate_text):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(candidate_text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and "uses_context" in value and "score" in value:
                found = value
        if found is not None:
            break
    if found is None:
        raise ValueError(f"judge output has no verifier JSON: {raw[-200:]!r}")
    score = float(found["score"])
    if math_isnan(score):
        raise ValueError("score is NaN")
    contradiction = found.get("contradiction")
    if contradiction in ("", "null", "None"):
        contradiction = None
    return {
        "evidence_turn": found.get("evidence_turn"),
        "uses_context": _yes_no(found["uses_context"], ("yes", "no", "na")),
        "consistent_with_history": _yes_no(found.get("consistent_with_history", "yes"), ("yes", "no")),
        "contradiction": None if contradiction is None else str(contradiction)[:300],
        "score": min(1.0, max(0.0, score)),
        "reason": str(found.get("reason") or "")[:300],
    }


def _norm(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", " ", str(text or "").lower()).strip()


def verify_verdict(verdict: dict[str, Any], history: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Keep a flag only when the judge's evidence checks out against the transcript.

    * consistent_with_history="no" needs a contradiction quote of >= 2 words whose words occur in the
      transcript (>= 80% of them, so light paraphrase passes); otherwise it is reset to "yes".
    * uses_context="no" needs an `evidence_turn` that exists in the history; otherwise "na".
    The score is capped at 0.2 for a verified flag and floored at 0.8 when all flags were dropped.
    """

    transcript = _norm(" ".join(f"{u} {a}" for u, a in history))
    transcript_words = set(transcript.split())
    out = dict(verdict)
    dropped = False
    quote = _norm(out.get("contradiction") or "")
    words = quote.split()
    quote_ok = len(words) >= 2 and (quote in transcript or
                                    sum(w in transcript_words for w in words) / len(words) >= 0.8)
    if out.get("consistent_with_history") == "no" and not quote_ok:
        out["consistent_with_history"], out["contradiction"], dropped = "yes", None, True
    turn = out.get("evidence_turn")
    try:
        turn_ok = turn is not None and 1 <= int(turn) <= len(history)
    except (TypeError, ValueError):
        turn_ok = False
    if out.get("uses_context") == "no" and not turn_ok:
        out["uses_context"], dropped = "na", True
    if is_flagged(out):
        out["score"] = min(float(out["score"]), 0.2)
    elif dropped:
        out["score"] = max(float(out["score"]), 0.8)
    out["evidence_dropped"] = dropped
    return out


def math_isnan(value: float) -> bool:
    return value != value


def is_flagged(verdict: Mapping[str, Any]) -> bool:
    """A verdict flags the answer when it ignores the context or contradicts the history."""

    return verdict.get("uses_context") == "no" or verdict.get("consistent_with_history") == "no"


def na_verdict() -> dict[str, Any]:
    return {
        "uses_context": "na",
        "consistent_with_history": "yes",
        "contradiction": None,
        "score": 1.0,
        "reason": "rule prefilter: latest turn does not depend on earlier turns",
        "judged": False,
    }


def _generate_many(backend: Any, batch: list[list[dict[str, str]]]) -> list[str]:
    many = getattr(backend, "generate_many", None)
    outputs = list(many(batch)) if callable(many) else [backend.generate(messages) for messages in batch]
    if len(outputs) != len(batch):
        raise ValueError(f"judge returned {len(outputs)} outputs for {len(batch)} prompts")
    return outputs


def judge_items(
    items: Sequence[Mapping[str, Any]], backend: Any, retries: int = 3, force: bool = False
) -> list[dict[str, Any]]:
    """Judge many items in batched rounds.

    Each item needs `history` (list of [user, assistant]), `question`, `candidate`, and optionally
    `reference`. Items whose latest turn fails `needs_context` get `na_verdict()` unless `force`.
    """

    results: list[dict[str, Any] | None] = [None] * len(items)
    pending: list[int] = []
    for index, item in enumerate(items):
        history = [tuple(turn) for turn in item.get("history") or []]
        if not force and not needs_context(str(item.get("question") or ""), len(history)):
            results[index] = na_verdict()
        else:
            pending.append(index)
    attempts = 0
    failures: dict[int, list[str]] = {}
    while pending and attempts < retries:
        attempts += 1
        suffix = "" if attempts == 1 else "\nA previous answer was not valid JSON. Return only the JSON object."
        batch = []
        for index in pending:
            item = items[index]
            messages = build_context_messages(
                [tuple(turn) for turn in item.get("history") or []],
                str(item.get("question") or ""),
                str(item.get("candidate") or ""),
                item.get("reference"),
            )
            messages[-1]["content"] += suffix
            batch.append(messages)
        outputs = _generate_many(backend, batch)
        still: list[int] = []
        for index, output in zip(pending, outputs):
            try:
                verdict = parse_context_verdict(output)
            except (ValueError, KeyError, TypeError) as error:
                failures.setdefault(index, []).append(str(error)[:200])
                still.append(index)
                continue
            verdict = verify_verdict(verdict, [tuple(turn) for turn in items[index].get("history") or []])
            verdict["judged"] = True
            verdict["attempts"] = attempts
            results[index] = verdict
        pending = still
    for index in pending:
        results[index] = {"status": "failed", "judged": True, "failures": failures.get(index, [])}
    return [dict(result or {}) for result in results]


def context_history_from_prompt(prompt: Mapping[str, Any]) -> tuple[list[tuple[str, str]], str]:
    """Return (earlier (user, assistant) turns, latest question) for a GRPO `context` prompt row.

    Rows carry `user_transcripts` (one per user turn, latest last) and `messages` whose assistant
    turns are the earlier answers (the same layout as rubric rows).
    """

    transcripts = [str(item or "").strip() for item in prompt.get("user_transcripts") or []]
    if not transcripts and prompt.get("metadata"):
        transcripts = [str(item or "").strip() for item in (prompt["metadata"].get("user_transcripts") or [])]
    assistants = [
        str(message.get("content") or "").strip()
        for message in prompt.get("messages") or []
        if message.get("role") == "assistant"
    ]
    if not transcripts or len(transcripts) != len(assistants) + 1:
        raise ValueError(
            f"context row needs one transcript per user turn: transcripts={len(transcripts)} "
            f"history_assistant_turns={len(assistants)}"
        )
    return list(zip(transcripts[:-1], assistants)), transcripts[-1]


def context_reward(
    prompt: Mapping[str, Any], candidate: str, backend: Any, retries: int
) -> dict[str, Any]:
    """Score one GRPO candidate with the context verifier; reward = verifier score in [0, 1]."""

    history, question = context_history_from_prompt(prompt)
    reference = prompt.get("reference")
    verdict = judge_items(
        [{"history": history, "question": question, "candidate": candidate, "reference": reference}],
        backend,
        retries=retries,
        force=bool(prompt.get("context_force_judge", False)),
    )[0]
    if verdict.get("status") == "failed":
        return {"status": "failed", "attempts": retries, "failures": verdict.get("failures", [])}
    return {"status": "ok", "reward": float(verdict["score"]), "verdict": verdict}
