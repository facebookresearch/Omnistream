#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training targets for one backbone: reference answers (SFT) or Verified Sampling Fine-Tuning targets (VSFT).

Paper: VSFT and Appendix "Verified Sampling Supervision". For every training example of the collection
(`sft/mixture.py` builds one per kept turn) the frozen backbone, served behind an OpenAI-compatible
endpoint (vLLM serves all three backbones with video and audio inputs), answers exactly the input it is trained on
(greedy, 256 new tokens), and a judge (gpt-oss-20b) verifies the answer against the verified reference. The target
rule of an example comes from how its conversation was built (`mixture.rule_for`):

* `qa` (spoken single-turn QA and the turns of chronological streaming-QA conversations). Own answer -> style gate +
  judge; else one regeneration with the reference turned into terse facts inside a note hidden from the user
  (appended to the system prompt for generation only) -> hint filters + judge; else the reference answer. Silent
  turns keep the silence token; proactive turns (no spoken question) skip the first attempt.
* `dialogue` (multi-turn video dialogue; the earlier turns are verified references). Own answer -> gate + judge that
  sees the earlier turns and the annotated facts; else one hinted regeneration -> gate + judge; else the reference.
* `audio` (audio-only conversations). Own greedy answer -> code checks + judge (correct, complete, standing
  instructions kept, score >= 7); else, for the memory conversation types, three sampled answers (best of 4) and the
  accepted one with the best judge score; else the reference.

Every example of the collection gets a target (full-data training): a verified own response (audio:
the best of up to four answers), else a verified hinted response (`qa`, `dialogue`), else the reference answer.
Examples are dropped only by the leak policy (omnistream/leakindex.py, decontamination): a single-turn example whose
spoken question hits a test benchmark (`question_leak`); a `qa` target sharing an 8-gram with test-benchmark text falls
back to the next option and the example is dropped when the reference leaks too (`reference_leak`); `audio` answers
sharing an 8-gram with any benchmark fail the code checks, so the next sample or the reference is used
(`reference_leak` when the reference leaks); a `dialogue` target (own, hinted or reference) sharing an 8-gram with any
benchmark drops the example (`answer_leak`). For an explicit-audio backbone (Gemma-4) a clip without a soundtrack
cannot carry the spoken question and its example is dropped as well (`no_audio_track`).

`targets.mode: reference` (the SFT recipe) keeps every reference answer under the same row and leak rules.

Two settings are config knobs (configs/sft/recipe.yaml): `targets.qa.hint_passes` (number and form of hinted
regenerations) and `targets.leak_check.question_hits` (how a question that hits benchmark text is handled).

Usage:
    python -m sft.targets --config configs/sft/vsft_qwen3_omni.yaml [--shard 0 --num_shards 4]
        [--limit N] [--dry_run] [--workers 32]

Writes ${OMNISTREAM_WORKSPACE}/training/<recipe>/<backbone>/targets.jsonl (targets.<i>-of-<n>.jsonl when sharded):
one record per example, appended as examples finish, so a rerun resumes and only redoes unfinished examples. An
example whose backbone or judge request fails is not written (retried by the next run; the exit code is 1).
targets.report.json counts target sources and drops per target rule.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from omnistream import config as config_lib
from omnistream import io, llm
from sft import mixture

SILENT = mixture.SILENT
POLICY_MAX_TOKENS = 256  # own answers use the evaluation decoding: greedy, 256 new tokens

"""
Rule `qa`: spoken single-turn QA
"""

# Judge prompt: is the candidate a correct answer given the verified reference (judge: gpt-oss-20b, temperature 0).
QA_JUDGE = """A user watching a video asked a spoken question. We have a verified reference answer and a \
candidate answer.

Question: {q}
Reference answer: {ref}
Candidate answer: {cand}

Is the candidate a correct answer to the question? It must agree with the reference on every fact the question
asks about (names, yes/no, objects, counts, actions) and must not state anything that contradicts the reference.
Extra detail is fine if it does not contradict the reference. A refusal, a non-answer or a hedge is incorrect.
Reply with JSON only: {{"correct": true|false}}"""
# Judge question for a proactive turn (the assistant speaks without a spoken question).
NO_QUESTION = "(no spoken question: the assistant should make a timely remark about what is happening now)"
# The judge turns the reference into terse fact fragments, so the hinted model composes its own reply instead of
# copying a ready sentence (with a ready sentence the model copied it verbatim in most pilot rows).
QA_FACTS = """Turn the assistant reply below into a list of bare facts for a private note.
Each fact is a terse note-style fragment of 2-8 words: drop articles, pronouns ("you", "I", "we") and filler, and do
not write full sentences (e.g. "red mug, left of sink", "turned head right", "advice: wait for boil"). Keep every fact
the reply states and add nothing.

Reply: {gold}

Reply with JSON only: {{"facts": ["...", "..."]}}"""
_RULES = (
    "The user cannot see this note, so never refer to it. Answer in your own words and your usual style, as if you "
    "worked this out yourself from what you see and hear in the stream: state every fact, add nothing that "
    "contradicts them, and do not repeat the question back. Never write phrases like 'the reference', 'the hint', "
    "'the note' or 'the correct answer is'."
)
_ASKED = (
    "\n\n[Note hidden from the user] The user has just asked you, out loud in the stream: \"{q}\"\n"
    "Answer this question now; do not reply '<no need to response>'. "
)
_PERSPECTIVE = (
    "You are the assistant, not the user: when a fact is about what the user did, has, hears or should do, address "
    "the user as \"you\" (for example \"You added the salt.\" or \"No, you haven't added it yet.\"); never describe "
    "the user's actions or belongings with \"I\", \"me\" or \"my\".\n"
)
# Hidden notes of the hinted regenerations, appended to the system prompt. `facts` form when the fact list is usable,
# else the `sentence` form. `targets.qa.hint_passes` lists the passes tried in order until one is accepted:
#   perspective  the spoken question quoted + the facts + "address the user as you" (the unified recipe: one pass)
#   facts        the facts only;  question  the spoken question quoted + the facts  (earlier passes of a 3-pass form)
HINT_PASSES = {
    "facts": {
        "facts": "\n\n[Note hidden from the user] Your reply right now must convey these facts: {facts}\n"
                 "The user cannot see this note, so never refer to it. Answer in your own words and your usual "
                 "style, as if you worked these facts out yourself from what you see and hear in the stream: state "
                 "every fact, add nothing that contradicts them. Never write phrases like 'the reference', 'the "
                 "hint', 'the note' or 'the correct answer is'.",
        "sentence": "\n\n[Note hidden from the user] The right reply right now is: {gold}\n"
                    "The user cannot see this note, so never refer to it. Say this reply the way you would naturally "
                    "answer, in your own words (do not copy the note word for word), as if you worked it out "
                    "yourself from what you see and hear in the stream: keep every fact it states and add nothing "
                    "that contradicts it. Never write phrases like 'the reference', 'the hint', 'the note' or 'the "
                    "correct answer is'.",
    },
    "question": {"facts": _ASKED + "Your reply must convey these facts: {facts}\n" + _RULES,
                 "sentence": _ASKED + "The right reply is: {gold}\n" + _RULES},
    "perspective": {"facts": _ASKED + "Your reply must convey these facts: {facts}\n" + _PERSPECTIVE + _RULES,
                    "sentence": _ASKED + "The right reply is: {gold}\n" + _PERSPECTIVE + _RULES},
}
QA_META_TALK = re.compile(r"\b(reference|hint|the note|hidden note|correct (answer|reply)|right reply|as instructed|"
                          r"(the|these) facts)\b", re.I)
QA_CJK = re.compile(r"[㐀-鿿]")

# Style gate (checked before the judge; the judge accepted such answers in pilots): an answer spoken from the user's
# side, a bare fragment copied from the facts, an extra question, an echo of the spoken question, "the user".
FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'd|i'll|me|my|mine|we|we're|we've|our|us)\b", re.I)
SECOND_PERSON = re.compile(r"\b(you|your|you're|you've|yours|yourself)\b", re.I)
META_USER = re.compile(r"\b(the user|user's)\b", re.I)
SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")
# Near-copy of the reference: same normalized tokens, or token F1 >= 0.9 (references of >= 4 tokens only; shorter
# ones such as "Sarah" or "Yes, two." cannot be restyled, so copies are fine there).
COPY_F1 = 0.9
MIN_COPY_TOKENS = 4


def norm_tokens(text: str | None) -> list[str]:
    """Lower-cased alphanumeric tokens (punctuation and hyphen variants ignored)."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def token_f1(a: str, b: str) -> float:
    """Bag-of-tokens F1 between two strings (1.0 = same multiset of normalized tokens)."""
    ta, tb = norm_tokens(a), norm_tokens(b)
    common = sum((collections.Counter(ta) & collections.Counter(tb)).values())
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def near_copy(text: str, gold: str) -> bool:
    """True when `text` repeats `gold` (same normalized tokens, or token F1 >= COPY_F1) and gold has >= 4 tokens."""
    if len(norm_tokens(gold)) < MIN_COPY_TOKENS:
        return False
    return norm_tokens(text) == norm_tokens(gold) or token_f1(text, gold) >= COPY_F1


def style_reason(cand: str, gold: str, q: str) -> str | None:
    """Mechanical reason an answer cannot be a target regardless of the judge, or None.

    `perspective` = first person with no second person while the reference has no first person ("I have added
    something six times" for "How many times have I added something?"); `fragment` = no sentence-final punctuation;
    `question` = a question mark the reference does not have; `echo` = the spoken question (>= 4 words) repeated
    inside the answer; `meta_user` = "the user" (wording of the hint's fact list).
    """
    c = cand.strip()
    if FIRST_PERSON.search(c) and not SECOND_PERSON.search(c) and not FIRST_PERSON.search(gold):
        return "perspective"
    if not SENTENCE_END.search(c):
        return "fragment"
    if "?" in c and "?" not in gold:
        return "question"
    nq = " ".join(norm_tokens(q))
    if len(nq.split()) >= 4 and nq in " ".join(norm_tokens(c)):
        return "echo"
    if META_USER.search(c) and not META_USER.search(gold):
        return "meta_user"
    return None


"""
Rule `dialogue`: multi-turn video dialogue
"""

DIALOGUE_JUDGE = """A user is talking with a real-time video assistant while a video stream plays. Verified facts \
about the stream
up to the moment of the current question (times in seconds; may be incomplete):
{facts}

Earlier turns of the conversation (the assistant answers shown are verified correct):
{history}
Current question: {q}
Verified reference answer: {ref}
Candidate answer: {cand}

Is the candidate a correct answer to the CURRENT question? It must agree with the reference on every fact the question
asks about (yes/no, which object or person, where something is now, what state it is in, what was done, the order of
actions) and must not contradict the reference, the earlier verified answers or the facts. Words like "it", "that" or
"the same one" refer to things in the earlier turns. Extra detail is fine only if it contradicts nothing above. A
refusal, a non-answer, a hedge, or an answer about a different object or moment is incorrect.
Reply with JSON only: {{"correct": true|false}}"""
# Fact list for multi-turn hints: keeps a leading yes/no and who acted, so the hinted answer keeps them too.
DIALOGUE_FACTS = """Turn the assistant reply below into a list of bare facts for a private note.
Each fact is a terse note-style fragment of 2-8 words: drop articles and filler and do not write full sentences.
Keep a leading yes/no answer as its own fact ("no"), keep counts, names and times exactly, and keep who did each
action: write "user" for the person the reply addresses as "you" (e.g. "no", "user picked it up from counter",
"user's next step: stir ramekin cup", "user added something five times"). Keep every fact the reply states and add
nothing.

Reply: {gold}

Reply with JSON only: {{"facts": ["...", "..."]}}"""
_DIALOGUE_COMMON = (
    "The user cannot see this note, so never refer to it. Answer the user's latest question now in one short, complete "
    "sentence in your own words and usual style, as if you worked it out yourself from what you have seen and heard in "
    "the stream so far. Keep every fact and add nothing that contradicts it. Never write "
    "phrases like 'the reference', 'the hint', 'the note', 'the facts', 'the user' or 'the correct answer is'."
)
DIALOGUE_HINT = {
    "sentence": "\n\n[Note hidden from the user] The right reply right now says: {gold}\n" + _DIALOGUE_COMMON,
    "facts": ("\n\n[Note hidden from the user] Your reply right now must convey these facts: {facts}\n"
              + _DIALOGUE_COMMON),
}
# Appended to the multi-turn note by the conversation's perspective (egocentric user vs. a person in the stream).
PERSPECTIVE_TAIL = {
    "first": " The user's own actions are 'you ...', never 'I' or 'we'.",
    "observer": " The user is asking about the person in the stream: call them 'the person' or 'they', never 'you'.",
}
DIALOGUE_MAX_WORDS = 60
DIALOGUE_CJK = re.compile(r"[㐀-鿿぀-ヿ가-힯]")
DIALOGUE_META_TALK = re.compile(r"\b(reference|hint|the note|hidden note|correct (answer|reply)|right reply|"
                                r"as instructed|(the|these) facts|annotat\w*|caption\w*)\b", re.I)


def words(text: str | None) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text or ""))


"""
Rule `audio`: audio-only conversations
"""

AUDIO_JUDGE = """You are grading one reply of a voice assistant in a multi-turn conversation. The user spoke each turn \
(transcripts below); earlier assistant replies are shown as they were given.

CONVERSATION SO FAR:
{history}

CURRENT USER TURN:
{user}

STANDING INSTRUCTIONS IN FORCE FOR THIS REPLY (given earlier by the user and not withdrawn):
{rules}

THE REPLY MUST ALSO:
{checks}
{extra}{reference}
REPLY TO GRADE:
{candidate}

Grade the reply:
- "correct": no factual or state error vs. the conversation (names, values, items, times, totals, the draft text, \
corrected details); it does not contradict the assistant's own earlier statements unless the user gave new \
information; it does not invent specific facts that are neither in the conversation nor common knowledge.
- "complete": it addresses every part of the current user turn; when a read-back or final version is asked for, it \
includes all of it. Use the "must" list as guidance: items about required content or correct values count; items \
that only ask to repeat incidental details the user did not ask about, or that name specifics the conversation \
had not fixed (the reference's own choices), can be ignored. A reply that differs from the reference is fine when \
it is correct, consistent with the conversation and follows the instructions. If the current request \
conflicts with a standing instruction (e.g. asks for a list when only one suggestion is allowed), obeying the \
standing instruction is correct and complete.
- "constraints_ok": it obeys every standing instruction listed above and any other user instruction from the \
conversation that is still in force.
- "score": 1-10 overall quality as a spoken reply to this turn{score_ref}.
A reply that talks about audio or transcripts, refuses, asks the user to repeat, or speaks as if it were the user \
is incorrect.
Reply with JSON only: {{"correct": true|false, "complete": true|false, "constraints_ok": true|false, "score": N, \
"issue": "<the main problem in at most 12 words, or empty>"}}"""
# Final-turn judge of multi-turn dialogues that carry a requirement checklist (`requirements`).
DIALOGUE_FINAL_JUDGE = """You are grading the FINAL reply of a voice assistant in a multi-turn conversation. \
The user spoke each \
turn (transcripts below). Earlier assistant turns are given.

CONVERSATION SO FAR:
{history}

FINAL USER REQUEST:
{final_user}

REFERENCE FINAL REPLY (verified, one acceptable answer):
{reference}

REQUIREMENTS any correct final reply must satisfy:
{requirements}

CANDIDATE FINAL REPLY:
{candidate}

Grade the candidate:
- "correct": no factual/state error vs. the conversation (values, items, totals, names, corrected details), and it \
does not use outdated values the user corrected, and it does not invent specific facts that are neither in the \
conversation nor common knowledge (made-up model numbers, specs, prices, dates, names, addresses).
- "complete": it answers every part of the final request and, where a read-back/final version/summary is asked, \
includes ALL of it (no dropped items, edits or points). Wording may differ from the reference.
- "constraints_ok": it obeys every standing instruction from earlier turns that is still in force (format, \
persona, length, words to avoid, preferences such as diet or budget) and every listed requirement.
- "score": 1-10 overall quality as the final reply (10 = as good as or better than the reference).
A candidate that talks about audio/transcripts, refuses, or asks the user to repeat is incorrect.
Reply with JSON only: {{"correct": true|false, "complete": true|false, "constraints_ok": true|false, "score": N}}"""
AUDIO_ACCEPT_SCORE = 7  # accepted = correct, complete and constraints_ok all true and score >= 7
AUDIO_META = re.compile(r"\b(audio|transcript|recording|can'?t hear|cannot hear|didn'?t catch|say that again|"
                        r"repeat (that|your question)|as an ai)\b", re.I)
USER_STYLE = re.compile(r"^\W*(hey|hi|okay so|um+)\b[^.?!]{0,40}\b(can you|could you|i need|i want|help me)\b",
                        re.I)
SELF_COHERENCE_OPEN_CHECKS = ["respond helpfully to the request and commit to concrete specifics (choices, order, "
                              "numbers)"]

# Standing rules of `retention` conversations that code verifies on every reply they govern (LLM judges are lenient
# on counting and word bans); the other rules are left to the judge.
IMPERIAL = re.compile(r"\b(miles?|mph|pounds?|lbs?|feet|foot|inch(es)?|ounces?|oz|fahrenheit|gallons?|yards?)\b|°\s*F",
                      re.I)
LIST_LINE = re.compile(r"(^|\n)\s*([-*•]|\d+[.)])\s+")


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if re.search(r"[A-Za-z]", s)])


def check_rule(rule: dict[str, Any], answer: str) -> bool | None:
    """True / False for a mechanically checkable standing rule, None when only the judge can decide."""
    a = (answer or "").strip()
    tail = a.rstrip(" \"'”’)]")
    rid, p = rule["id"], rule.get("params") or {}
    if rid == "max_words":
        return len(re.findall(r"[A-Za-z0-9']+", a)) < p["n"]
    if rid == "two_sentences":
        return _sentences(a) == 2
    if rid == "end_question":
        return tail.endswith("?")
    if rid == "start_name":
        return bool(re.match(r"^\W*" + re.escape(p["name"]) + r"\b", a, re.I))
    if rid == "no_digits":
        return not re.search(r"\d", a)
    if rid == "ban_word":
        return not re.search(r"\b" + re.escape(p["w"]) + r"\b", a, re.I)
    if rid == "sign_off":
        return tail.lower().endswith(p["s"].rstrip(".").lower()) or tail.lower().endswith(p["s"].lower())
    if rid == "no_lists":
        return not LIST_LINE.search(a)
    if rid == "metric":
        return not IMPERIAL.search(a)
    if rid == "time_24h":
        return not re.search(r"\b\d{1,2}(:\d\d)?\s*(a\.?m\.?|p\.?m\.?)(?=\W|$)", a, re.I)
    if rid == "no_exclaim":
        return "!" not in a
    return None


def active_rules(spec: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """Standing rules in force for the reply to user turn `turn` (0-based): stated at or before it, not revoked."""
    return [r for r in spec.get("rules", []) if r["turn"] <= turn and (r.get("revoked_at") is None
                                                                        or r["revoked_at"] > turn)]


"""
Leak check, judge and backbone clients
"""

# Benchmarks whose text blocks a target (held-out-only hits are kept and counted); names as in the leak index
# (wearable = facebook/wearable-ai, the EgoConv benchmark).
TEST_BENCHMARKS = ("wearable", "omnimmi", "audiomc", "qivd")


def _norm_text(s: str) -> str:
    s = s.lower().replace("‑", "-").replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _ngrams(tokens: list[str], n: int) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


class LeakCheck:
    """Benchmark-leak reasons of a text (`8gram:<bench>`, `exact:<bench>`, `5gram_containment:<bench>`).

    Wraps the decontamination index of omnistream/leakindex.py. Every reason is collected (not only the first
    8-gram), so a held-out hit cannot mask a test-benchmark hit.

    Example:
        leak = LeakCheck(index, TEST_BENCHMARKS)
        leak.test_hits(leak.reasons("what am I holding right now?"))   # [] or e.g. ["exact:qivd"]
    """

    def __init__(self, index: Any, benchmarks: tuple[str, ...] | list[str] = TEST_BENCHMARKS) -> None:
        self.index, self.benchmarks = index, tuple(benchmarks)

    def reasons(self, text: str) -> list[str]:
        idx = self.index
        if not all(hasattr(idx, name) for name in ("grams8", "questions", "q5")):
            return list(idx.check_user_text(text))
        toks, out = _norm_text(text).split(), set()
        out |= {f"8gram:{idx.grams8[g]}" for g in _ngrams(toks, 8) if g in idx.grams8}
        if " ".join(toks) in idx.questions:
            out.add(f"exact:{idx.questions[' '.join(toks)]}")
        mine = _ngrams(toks, 5) if 0 < len(toks) <= 12 else set()
        for cand in set().union(*(idx.q5.get(g, set()) for g in mine)) if mine else ():
            if len(mine & _ngrams(cand.split(), 5)) / len(mine) >= 0.6:
                out.add(f"5gram_containment:{idx.questions[cand]}")
        return sorted(out)

    def test_hits(self, reasons: list[str]) -> list[str]:
        return [x for x in reasons if any(b in x.split(":", 1)[-1] for b in self.benchmarks)]

    def answer_leak(self, text: str, scope: str) -> bool:
        """Whether `text` shares an 8-gram with test text (`scope` = test: test benchmarks only; any: any benchmark)."""
        hits = [x for x in self.reasons(text) if x.startswith("8gram")]
        return bool(self.test_hits(hits) if scope == "test" else hits)


def load_leak_check(spec: dict[str, Any]) -> LeakCheck | None:
    if not spec.get("enabled", True):
        return None
    try:
        from omnistream import leakindex
    except ImportError as exc:
        raise SystemExit("targets.leak_check needs omnistream/leakindex.py (set targets.leak_check.enabled: false "
                         f"to build without it): {exc}")
    return LeakCheck(leakindex.LeakIndex.build(), spec.get("benchmarks") or TEST_BENCHMARKS)


class Deferred(RuntimeError):
    """A backbone or judge request failed after its retries; the example is retried by the next run."""


class Judge:
    """The verifier (gpt-oss-20b behind an OpenAI-compatible server), temperature 0."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def _reply(self, prompt: str, **params: Any) -> str:
        for attempt in range(2):
            try:
                return self.client.chat([{"role": "user", "content": prompt}], **params) or ""
            except Exception as exc:  # noqa: BLE001 - transport errors: retried once, then the example is deferred
                if attempt:
                    raise Deferred(f"judge: {type(exc).__name__}: {exc}") from exc
        return ""

    def correct(self, prompt: str) -> bool:
        obj = llm.extract_json(self._reply(prompt, max_tokens=1024, temperature=0.0))
        return bool(obj.get("correct")) if isinstance(obj, dict) else False

    def facts(self, prompt: str) -> list[str]:
        """Fact fragments of a reference ([] when the call fails; the hint then uses the sentence form)."""
        try:
            obj = llm.extract_json(self._reply(prompt, max_tokens=2048, temperature=0.0, reasoning_effort="low"))
        except Deferred:
            return []
        facts = obj.get("facts") if isinstance(obj, dict) else None
        return [str(f) for f in facts] if isinstance(facts, list) else []

    def grade(self, prompt: str) -> dict[str, Any]:
        """Audio-only verdict object; an unparsable reply is retried once, then `{"judge_error": "unparsed"}`."""
        for _ in range(2):
            obj = llm.extract_json(self._reply(prompt, max_tokens=3000, temperature=0.0))
            if isinstance(obj, dict) and "correct" in obj:
                return obj
        return {"judge_error": "unparsed"}


class PolicyClient(llm.Client):
    """`llm.Client` that also returns the finish reason (an answer cut at the token cap counts as truncated)."""

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[str, str | None]:
        params = {**self.defaults, **kwargs}
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(model=self.model, messages=messages, **params)
                choice = resp.choices[0]
                return choice.message.content or "", choice.finish_reason
            except Exception:  # noqa: BLE001 - transport errors are retried
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt))
        return "", None


# Explicit greedy decoding: overrides the sampling defaults vLLM takes from a checkpoint's generation config.
GREEDY = {"temperature": 0.0, "top_p": 1.0}
GREEDY_EXTRA = {"top_k": -1, "repetition_penalty": 1.0}


class Policy:
    """The frozen backbone answering an example's rendered training input (plus an optional hidden note)."""

    def __init__(self, client: Any, fmt: dict[str, Any], media: mixture.Media,
                 extra_body: dict[str, Any] | None = None) -> None:
        self.client, self.fmt, self.media = client, fmt, media
        self.extra_body = {**GREEDY_EXTRA, **(extra_body or {})}

    def answer(self, ex: dict[str, Any], hint: str = "", sampling: dict[str, Any] | None = None
               ) -> tuple[str, str | None]:
        row = mixture.render(ex, self.fmt, self.media)
        messages = mixture.openai_messages(row, system_suffix=hint)
        params: dict[str, Any] = {"max_tokens": POLICY_MAX_TOKENS, **GREEDY, **(sampling or {})}
        extra = copy.deepcopy(self.extra_body)
        if not row.get("videos"):  # audio-only requests: no video options
            extra.pop("mm_processor_kwargs", None)
            extra.pop("media_io_kwargs", None)
        params["extra_body"] = extra
        try:
            if hasattr(self.client, "complete"):
                text, finish = self.client.complete(messages, **params)
            else:
                text, finish = self.client.chat(messages, **params), None
        except Exception as exc:  # noqa: BLE001
            raise Deferred(f"backbone: {type(exc).__name__}: {exc}") from exc
        return visible_text(text), finish


def visible_text(text: str | None) -> str:
    """The user-visible answer: text after a closed reasoning block; an unclosed block yields ""."""
    text = (text or "").strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return "" if text.startswith("<think>") else text


"""
Settings
"""

TARGET_KEYS = {"mode", "workers", "qa", "dialogue", "audio", "leak_check"}
QA_KEYS = {"hint_passes"}
DIALOGUE_KEYS = {"hint"}
AUDIO_KEYS = {"best_of_k", "best_of_k_types", "temperature", "top_p"}
LEAK_KEYS = {"enabled", "benchmarks", "question_hits"}
# Unified-recipe values (the defaults; configs/sft/recipe.yaml states them explicitly).
DEFAULTS: dict[str, Any] = {
    "mode": "vsft",
    "workers": 16,
    "qa": {"hint_passes": ["perspective"]},
    "dialogue": {"hint": True},
    "audio": {"best_of_k": 4, "best_of_k_types": ["implicit_memory", "ambient_memory"], "temperature": 0.8,
              "top_p": 0.95},
    "leak_check": {"enabled": True, "benchmarks": list(TEST_BENCHMARKS), "question_hits": "drop"},
}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """The `targets:` section with the unified defaults filled in (unknown keys are an error)."""
    raw = cfg.get("targets") or {}
    mixture.check_keys(raw, TARGET_KEYS, "targets")
    for key, allowed in (("qa", QA_KEYS), ("dialogue", DIALOGUE_KEYS), ("audio", AUDIO_KEYS),
                         ("leak_check", LEAK_KEYS)):
        mixture.check_keys(raw.get(key), allowed, f"targets.{key}")
    out = config_lib.merge(copy.deepcopy(DEFAULTS), raw)
    if out["mode"] not in ("vsft", "reference"):
        raise ValueError("targets.mode must be vsft or reference")
    unknown = set(out["qa"]["hint_passes"]) - set(HINT_PASSES)
    if unknown:
        raise ValueError(f"targets.qa.hint_passes: unknown pass {sorted(unknown)}; known {sorted(HINT_PASSES)}")
    if out["leak_check"]["question_hits"] not in ("drop", "reference", "ignore"):
        raise ValueError("targets.leak_check.question_hits must be drop, reference or ignore")
    return out


class Context:
    """Everything a target rule needs: settings, the clients and the leak check."""

    def __init__(self, opts: dict[str, Any], judge: Judge | None, policy: Policy | None,
                 leak: LeakCheck | None) -> None:
        self.opts, self.judge, self.policy, self.leak = opts, judge, policy, leak


def _result(rec: dict[str, Any], target: str | None, source: str | None, drop: str | None = None) -> dict[str, Any]:
    rec.update(target=target, target_source=source, drop=drop)
    return rec


def _question_drop(ex: dict[str, Any], ctx: Context) -> tuple[bool, list[str]]:
    """(drop the example, question leak reasons) for a single-turn example under `leak_check.question_hits`."""
    if ctx.leak is None or not ex["question"] or ctx.opts["leak_check"]["question_hits"] == "ignore":
        return False, []
    hits = ctx.leak.reasons(ex["question"])
    return ctx.opts["leak_check"]["question_hits"] == "drop" and bool(ctx.leak.test_hits(hits)), hits


"""
Target rules
"""


def qa_base_verdict(ans: str, gold: str, q: str, judge: Judge) -> str:
    if not ans:
        return "no_answer"
    if ans == SILENT or SILENT in ans:
        return "silent"
    why = style_reason(ans, gold, q)
    if why:
        return f"style_{why}"
    return "ok" if judge.correct(QA_JUDGE.format(q=q, ref=gold, cand=ans)) else "rejected"


def qa_hint_verdict(ans: str, gold: str, q: str, judge: Judge) -> str:
    if not ans:
        return "no_hint_answer"
    if near_copy(ans, gold):
        return "hint_copy"
    why = style_reason(ans, gold, q)
    if why:
        return f"hint_style_{why}"
    meta_talk = QA_META_TALK.search(ans) and not QA_META_TALK.search(gold)
    if ("<think>" in ans or "</think>" in ans or ans == SILENT or meta_talk or QA_CJK.search(ans)
            or len(ans.split()) > 2 * len(gold.split()) + 10):
        return "hint_filtered"
    return "ok" if judge.correct(QA_JUDGE.format(q=q or NO_QUESTION, ref=gold, cand=ans)) else "hint_rejected"


def hint_facts(gold: str, judge: Judge, prompt: str) -> tuple[str, list[str] | None]:
    """(`facts` | `sentence`, fact list): the sentence form when the facts fail or still read like the reference."""
    facts = [f.strip().rstrip(".") for f in judge.facts(prompt.format(gold=gold))]
    facts = [f for f in facts if f]
    joined = "; ".join(facts)
    if not facts or near_copy(joined, gold) or len(norm_tokens(joined)) > 2 * len(norm_tokens(gold)) + 10:
        return "sentence", facts or None
    return "facts", facts


def target_qa(ex: dict[str, Any], ctx: Context) -> dict[str, Any]:
    """Own answer -> hinted own answer(s) -> reference."""
    q, gold, opts, rec = ex["question"], ex["reference"], ctx.opts["qa"], {}
    if gold == SILENT:
        return _result(rec, SILENT, "silent")
    drop, q_hits = _question_drop(ex, ctx)
    if drop:
        return _result(rec, None, None, "question_leak")
    candidates: list[tuple[str, str, str]] = []
    if not (q_hits and ctx.opts["leak_check"]["question_hits"] == "reference"):
        verdict = "no_question"  # proactive turn: no spoken question to answer, straight to the hinted answer
        if q:
            base, _ = ctx.policy.answer(ex)
            verdict = qa_base_verdict(base, gold, q, ctx.judge)
            rec["base"] = {"answer": base, "verdict": verdict}
            candidates.append(("own_base", base, verdict))
        if verdict != "ok" and opts["hint_passes"]:
            kind, facts = hint_facts(gold, ctx.judge, QA_FACTS)
            rec.update(hint_kind=kind, facts=facts, hints=[])
            for name in opts["hint_passes"] if q else ["facts"]:  # no question to quote on a proactive turn
                note = HINT_PASSES[name][kind].format(q=q, gold=gold, facts="; ".join(facts or []))
                ans, _ = ctx.policy.answer(ex, hint=note)
                verdict = qa_hint_verdict(ans, gold, q, ctx.judge)
                rec["hints"].append({"pass": name, "answer": ans, "verdict": verdict})
                candidates.append(("own_hint", ans, verdict))
                if verdict == "ok":
                    break
    candidates.append(("reference", gold, "ok"))
    for source, ans, verdict in candidates:
        if verdict != "ok":
            continue
        if ctx.leak is not None and ctx.leak.answer_leak(ans, "test"):
            rec.setdefault("leak_blocked", []).append(source)
            continue
        return _result(rec, ans, source)
    return _result(rec, None, None, "reference_leak")


def dialogue_history(ex: dict[str, Any]) -> str:
    if not ex["history"]:
        return "(none: this is the first question)"
    return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in zip(ex["questions"], ex["history"]))


def dialogue_verdict(ans: str, ex: dict[str, Any], variant: str, judge: Judge) -> str:
    a = (ans or "").strip()
    if not a:
        return "empty"
    if "<think>" in a or "</think>" in a or SILENT in a:
        return "think_or_silent"
    if DIALOGUE_CJK.search(a):
        return "cjk"
    if words(a) > DIALOGUE_MAX_WORDS:
        return "too_long"
    why = style_reason(a, ex["reference"], ex["question"])
    if why:
        return f"style_{why}"
    if variant == "hint" and DIALOGUE_META_TALK.search(a):
        return "note_talk"
    prompt = DIALOGUE_JUDGE.format(facts=ex.get("facts") or "(none)", history=dialogue_history(ex), q=ex["question"],
                                   ref=ex["reference"], cand=a)
    return "accepted" if judge.correct(prompt) else "rejected"


def target_dialogue(ex: dict[str, Any], ctx: Context) -> dict[str, Any]:
    """Own answer -> hinted own answer -> reference."""
    gold, opts, rec = ex["reference"], ctx.opts["dialogue"], {}
    if gold == SILENT:
        return _result(rec, SILENT, "silent")
    base, _ = ctx.policy.answer(ex)
    verdict = dialogue_verdict(base, ex, "base", ctx.judge)
    rec["base"] = {"answer": base, "verdict": verdict}
    candidates = [("own_base", base)] if verdict == "accepted" else []
    if not candidates and opts["hint"]:
        kind, facts = hint_facts(gold, ctx.judge, DIALOGUE_FACTS)
        note = DIALOGUE_HINT[kind].format(gold=gold, facts="; ".join(facts or [])) + PERSPECTIVE_TAIL.get(
            ex.get("perspective") or "", "")
        ans, _ = ctx.policy.answer(ex, hint=note)
        verdict = dialogue_verdict(ans, ex, "hint", ctx.judge)
        rec.update(hint_kind=kind, facts=facts, hints=[{"pass": "dialogue", "answer": ans, "verdict": verdict}])
        if verdict == "accepted":
            candidates.append(("own_hint", ans))
    candidates.append(("reference", gold))
    for source, ans in candidates:  # a target that shares test text falls back to the next option, as for qa
        if ctx.leak is not None and ctx.leak.answer_leak(ans, "any"):
            rec.setdefault("leak_blocked", []).append(source)
            continue
        return _result(rec, ans, source)
    return _result(rec, None, None, "reference_leak")


def audio_type(ex: dict[str, Any]) -> str:
    info = ex["audio"]
    return f"p3_{info.get('category') or ''}" if info.get("requirements") else info["type"]


def _audio_users(ex: dict[str, Any]) -> list[str]:
    return list(ex["questions"]) + [ex["question"]]


def _audio_user_line(ex: dict[str, Any], j: int) -> str:
    """User transcript of turn j; an audio-cue turn carries a note of the background sound the model heard."""
    ambient = ex["audio"].get("ambient")
    note = (f" [background sound audible while the user spoke: {ambient['caption']}]"
            if ambient and ambient.get("turn") == j else "")
    return _audio_users(ex)[j] + note


def audio_prompt(ex: dict[str, Any], cand: str) -> str:
    info, k, kind = ex["audio"], ex["turn"], audio_type(ex)
    if info.get("requirements"):
        hist = []
        for q, a in zip(ex["questions"], ex["history"]):
            hist += [f"USER: {q}", f"ASSISTANT: {a}"]
        return DIALOGUE_FINAL_JUDGE.format(history="\n".join(hist) or "(none)", final_user=ex["question"],
                                           reference=ex["reference"],
                                           requirements="\n".join(f"- {r}" for r in info["requirements"]),
                                           candidate=cand)
    last = k == info["n_user_turns"] - 1
    extra = ""
    if kind == "voice_editing":
        extra = (f"\nTHE DRAFT TEXT AFTER THIS TURN SHOULD BE (wording may vary only where the user asked):\n"
                 f"{info['current_text']}\n")
    if kind == "inference_memory" and last:
        extra = f"\nCORRECT ANSWER TO THE FINAL QUESTION: {info['answer_key']}\n"
    if kind == "voice_repair":
        extra = (f"\nWHAT THE USER FINALLY WANTS IN THIS TURN (after their own spoken corrections; retracted values "
                 f"are wrong): {info['final_intent']}\n")
    if kind in ("implicit_memory", "ambient_memory") and last:
        extra = (f"\nTHE REPLY MUST TAKE INTO ACCOUNT (from earlier in the conversation, not restated by the user): "
                 f"{info['must_account_for']}\n")
    reference = f"\nREFERENCE REPLY (one acceptable answer, not the only one):\n{ex['reference']}\n"
    checks = info["checks"]
    if kind == "self_coherence" and k <= (info["spec"] or {}).get("commit_turn", 0):
        # The commitment turn is open: the reply makes its own choices (later turns are judged for consistency).
        checks, reference = SELF_COHERENCE_OPEN_CHECKS, ""
    spec = info["spec"] or {}
    rules = active_rules(spec, k) if (spec.get("type") or info["type"]) == "retention" else []
    history = []
    for j, a in enumerate(ex["history"]):
        history += [f"USER: {_audio_user_line(ex, j)}", f"ASSISTANT: {a}"]
    return AUDIO_JUDGE.format(
        history="\n".join(history) or "(this is the first turn)", user=_audio_user_line(ex, k),
        rules=("\n".join(f"- {r['say'][0].upper() + r['say'][1:]}." for r in rules)
               or "- (none beyond the conversation)"),
        checks="\n".join(f"- {c}" for c in checks), extra=extra, reference=reference, candidate=cand,
        score_ref=" (10 = as good as or better than the reference)")


def audio_mech_reason(ex: dict[str, Any], ans: str, finish: str | None, leak: LeakCheck | None) -> str | None:
    """First mechanical reason an audio-only answer cannot be a target, or None."""
    a = (ans or "").strip()
    if not a:
        return "empty"
    if finish == "length":
        return "truncated"
    if "<think>" in a or "</think>" in a:
        return "think_tag"
    if AUDIO_META.search(a):
        return "meta"
    kind = audio_type(ex)
    nu, na = re.findall(r"[a-z0-9']+", ex["question"].lower()), re.findall(r"[a-z0-9']+", a.lower())
    if len(nu) >= 6:
        grams = {tuple(nu[i:i + 6]) for i in range(len(nu) - 5)}
        grams_a = {tuple(na[i:i + 6]) for i in range(len(na) - 5)}
        if grams and len(grams & grams_a) / len(grams) >= 0.5 and kind != "voice_editing":
            return "echo"
    if USER_STYLE.search(a):
        return "as_user"
    if kind == "retention":
        for rule in active_rules(ex["audio"]["spec"] or {}, ex["turn"]):
            if check_rule(rule, a) is False:
                return f"rule_{rule['id']}"
    if leak is not None and leak.answer_leak(a, "any"):
        return "leak_8gram"
    return None


def _score(verdict: dict[str, Any]) -> float:
    try:
        return float(verdict.get("score") or 0)
    except (TypeError, ValueError):
        return 0.0


def audio_accepted(verdict: dict[str, Any]) -> bool:
    return (not verdict.get("judge_error") and verdict.get("correct") is True and verdict.get("complete") is True
            and verdict.get("constraints_ok") is True and _score(verdict) >= AUDIO_ACCEPT_SCORE)


def target_audio(ex: dict[str, Any], ctx: Context) -> dict[str, Any]:
    """Own greedy answer -> best accepted of 3 sampled answers (memory types) -> reference."""
    opts, rec = ctx.opts["audio"], {"answers": []}
    if ex["reference"] == SILENT:
        return _result(rec, SILENT, "silent")

    def attempt(sample: int) -> dict[str, Any]:
        sampling = None
        if sample:
            seed = int(hashlib.sha1(f"{ex['conv_id']}:{ex['turn']}:{sample}".encode()).hexdigest()[:8], 16)
            sampling = {"temperature": opts["temperature"], "top_p": opts["top_p"], "seed": seed}
        ans, finish = ctx.policy.answer(ex, sampling=sampling)
        why = audio_mech_reason(ex, ans, finish, ctx.leak)
        verdict = {} if why else ctx.judge.grade(audio_prompt(ex, ans))
        out = {"sample": sample, "answer": ans, "mech": why, "verdict": verdict,
               "accepted": why is None and audio_accepted(verdict)}
        rec["answers"].append(out)
        return out

    tries = [attempt(0)]
    if not tries[0]["accepted"] and audio_type(ex) in opts["best_of_k_types"]:
        tries += [attempt(s) for s in range(1, int(opts["best_of_k"]))]
    ok = [t for t in tries if t["accepted"]]
    if not ok:
        if ctx.leak is not None and ctx.leak.answer_leak(ex["reference"], "any"):
            return _result(rec, None, None, "reference_leak")
        return _result(rec, ex["reference"], "reference")
    best = min(ok, key=lambda t: (t["sample"] != 0, -_score(t["verdict"]), t["sample"]))
    return _result(rec, best["answer"], "own_base" if best["sample"] == 0 else "own_sample")


def target_reference(ex: dict[str, Any], ctx: Context) -> dict[str, Any]:
    """SFT: the reference answer, under the same row and leak rules as VSFT."""
    gold, rec = ex["reference"], {}
    if gold == SILENT:
        return _result(rec, SILENT, "silent")
    if ex["rule"] == "qa" and _question_drop(ex, ctx)[0]:
        return _result(rec, None, None, "question_leak")
    if ctx.leak is not None and ctx.leak.answer_leak(gold, "test"):
        return _result(rec, None, None, "reference_leak")
    return _result(rec, gold, "reference")


RULE_TARGETS: dict[str, Callable[[dict[str, Any], Context], dict[str, Any]]] = {
    "qa": target_qa, "dialogue": target_dialogue, "audio": target_audio}


def decide(ex: dict[str, Any], ctx: Context, fp: str) -> dict[str, Any]:
    """The target record of one example."""
    fn = target_reference if ctx.opts["mode"] == "reference" else RULE_TARGETS[ex["rule"]]
    try:
        detail = fn(ex, ctx)
    except mixture.NoAudioTrack as exc:  # permanent: the spoken question cannot reach this backbone
        detail = _result({"error": str(exc)}, None, None, "no_audio_track")
    return {"example_id": ex["example_id"], "target": detail.pop("target"),
            "target_source": detail.pop("target_source"),
            "drop": detail.pop("drop"), "component": ex["rule"], "rule": ex["rule"], "mode": ctx.opts["mode"],
            "conv_id": ex["conv_id"], "turn": ex["turn"], "fingerprint": fp, "detail": detail}


"""
Driver
"""


def make_clients(cfg: dict[str, Any], media: mixture.Media | None = None) -> tuple[Judge, Policy]:
    """Judge and backbone clients from `llm.judge` / `llm.policy` (policy model defaults to the backbone path)."""
    specs = cfg.get("llm") or {}
    for name in ("judge", "policy"):
        if not (specs.get(name) or {}).get("base_url"):
            raise SystemExit(f"set llm.{name}.base_url (OpenAI-compatible endpoint; see configs/sft/README.md)")
    judge = Judge(llm.client(dict(specs["judge"])))
    spec = dict(specs["policy"])
    extra = spec.pop("extra_body", None)
    spec.setdefault("model", cfg["model"])
    client = PolicyClient(spec.pop("base_url"), spec.pop("model"), **spec)
    fmt = mixture.backbone_format(cfg)
    media = media or mixture.Media(root=mixture.media_root(cfg), blank_video=fmt.get("blank_video"))
    return judge, Policy(client, fmt, media, extra)


def write_report(directory: Path, examples: list[dict[str, Any]], targets_cfg: dict[str, Any]) -> dict[str, Any]:
    recs = mixture.load_targets(directory, examples, targets_cfg)
    by_rule: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for ex in examples:
        rec = recs.get(ex["example_id"])
        key = "pending" if rec is None else rec["target_source"] or f"drop_{rec['drop']}"
        by_rule[ex["rule"]][key] += 1
    report = {"examples": len(examples), "finished": len(recs),
              "by_rule": {k: dict(v) for k, v in by_rule.items()}}
    path = directory / "targets.report.json"
    tmp = path.with_suffix(f".json.tmp{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=1) + "\n")
    os.replace(tmp, path)
    return report


def run(cfg: dict[str, Any], *, shard: int = 0, num_shards: int = 1, limit: int = 0, dry_run: bool = False,
        workers: int | None = None, judge: Any = None, policy: Any = None, leak: Any = "load",
        media: mixture.Media | None = None, log: Callable[[str], None] = print) -> int:
    """Build the missing targets of one (recipe, backbone); returns 0, or 1 when some examples failed.

    `judge` / `policy` / `leak` / `media` replace the configured clients (tests); `policy` is the raw backbone client.
    """
    opts = settings(cfg)
    targets_cfg = cfg.get("targets") or {}
    directory = mixture.out_dir(cfg)
    rows = list(io.read_jsonl(mixture.collection_path(cfg)))
    examples, skipped = mixture.build_examples(rows)
    mine = io.shard(examples, shard, num_shards)
    done = mixture.load_targets(directory, mine, targets_cfg) if directory.is_dir() else {}
    todo = [ex for ex in mine if ex["example_id"] not in done]
    if limit:
        todo = todo[:limit]
    plan = {"backbone": cfg["backbone"], "recipe": cfg.get("recipe"), "mode": opts["mode"], "examples": len(examples),
            "shard": f"{shard}/{num_shards}", "shard_examples": len(mine), "finished": len(done), "todo": len(todo),
            "todo_by_rule": dict(collections.Counter(ex["rule"] for ex in todo)), "skipped": skipped,
            "out": str(directory)}
    log(json.dumps(plan, ensure_ascii=False))
    if dry_run or not todo:
        return 0

    """
    Step 1: clients (none for reference targets), leak check
    """
    if opts["mode"] == "vsft":
        if judge is None or policy is None:
            judge_c, policy_c = make_clients(cfg, media)
            judge, policy = judge or judge_c, policy or policy_c
        if not isinstance(judge, Judge):
            judge = Judge(judge)
        if not isinstance(policy, Policy):
            fmt = mixture.backbone_format(cfg)
            policy = Policy(policy, fmt, media or mixture.Media(root=mixture.media_root(cfg),
                                                                blank_video=fmt.get("blank_video")),
                            ((cfg.get("llm") or {}).get("policy") or {}).get("extra_body"))
    leak = load_leak_check(opts["leak_check"]) if leak == "load" else leak
    ctx = Context(opts, judge, policy, leak)

    """
    Step 2: examples in parallel, each record appended as it finishes
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("targets.jsonl" if num_shards <= 1 else f"targets.{shard:02d}-of-{num_shards:02d}.jsonl")
    fps = {ex["example_id"]: mixture.fingerprint(ex, targets_cfg) for ex in todo}
    failed, written, t0 = collections.Counter(), 0, time.time()
    with open(path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(workers or int(opts["workers"])) as pool:
        futures = {pool.submit(decide, ex, ctx, fps[ex["example_id"]]): ex for ex in todo}
        for fut in as_completed(futures):
            ex = futures[fut]
            try:
                rec = fut.result()
            except Deferred as exc:
                failed["deferred"] += 1
                log(f"[targets] deferred {ex['example_id']}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - one bad example must not stop the run
                failed["error"] += 1
                log(f"[targets] error {ex['example_id']}: {type(exc).__name__}: {exc}")
                continue
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if written % 100 == 0:
                log(f"[targets] {written}/{len(todo)} ({(time.time() - t0) / written:.2f}s/example)")
    report = write_report(directory, examples, targets_cfg)
    log(json.dumps({"written": written, "failed": dict(failed), "report": report}, ensure_ascii=False))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="configs/sft/{sft,vsft}/<backbone>.yaml")
    parser.add_argument("--shard", type=int, default=0, help="0-based shard index")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="process at most N unfinished examples (smoke test)")
    parser.add_argument("--dry_run", action="store_true", help="print the plan; no requests, nothing written")
    parser.add_argument("--workers", type=int, default=None, help="examples in flight (default targets.workers)")
    args = parser.parse_args(argv)
    cfg = config_lib.load(args.config)
    return run(cfg, shard=args.shard, num_shards=args.num_shards, limit=args.limit, dry_run=args.dry_run,
               workers=args.workers)


if __name__ == "__main__":
    sys.exit(main())
