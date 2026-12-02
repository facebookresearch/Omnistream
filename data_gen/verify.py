# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 6, "Verification" (data pipeline and Appendix "Data verification"): rule gates, a weighted quality score,
cross-model answer verification, cross-turn consistency and visual checks.

Used by step 2 (generation-time gates on QA records) and by `data_gen/step6_verification.py`.

1. Rule gates and weighted score (`deterministic_verifier`, `score`, `keep_policy`, `dedup_pool`): evidence ends
   before the question time, proactive and silent windows, decision and answer-type consistency; ten weighted aspect
   scores (`SCORE_WEIGHTS`) whose judge-dependent aspects start from priors and the source-reliability prior
   (`GT_STRENGTH`); tiers gold >= 0.85, silver >= 0.75, train_only >= 0.65, the rest is dropped.
2. LLM judge (`judge_subscores`): grounding, uniqueness, naturalness and taxonomy ratings replace the priors.
3. Cross-model answer verification (`reanswer`): a second model answers the question from the captions; the item is
   kept only if the two answers agree.
4. Cross-turn consistency (`verified_prefix`): every turn of a multi-turn conversation is re-answered from the facts
   up to its own moment plus the earlier dialogue; the longest agreeing prefix (at least two turns) is kept.
5. Audio-only conversations (`audio_judge_turn`, `audio_salvage`): every reference assistant turn is judged against
   the conversation so far and the standing instructions; a failing turn drops the conversation unless a verified
   prefix may be kept.
6. Strict-judge rules for caption-grounded video QA (`action_repeat`, `temporal_check`, `sound_check`, ...): the
   deterministic halves of the strict second judge, used by step 2's Ego4D video-window generator.
7. Frame check and exo audit (`frame_check`, `exo_audit_judge`): a vision-language model compares contact sheets of
   the clip with the answer; only contradicted items are dropped.

Field names follow `omnistream/schema.py` (QA): question, answer, question_time_s, evidence, answer_window, skill
(fine-grained question type), mode (reactive | proactive | silent), answer_type (answer | proactive_alert |
no_response), required_modality ("" | visual | audio | audio_visual), gt_source, subscores, score, quality, meta.
Prompts, thresholds and weights are the ones that built OmniStream-Instruct.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable

from omnistream.llm import extract_json
from data_gen.sources import SILENT

# ======================================================================================================================
# 1. Rule gates and weighted quality score
# ======================================================================================================================

# Weighted-score composition (sums to 1.0). `source_gt_strength` is the annotation-source reliability prior.
SCORE_WEIGHTS: dict[str, float] = {
    "grounding": 0.18, "temporal_alignment": 0.15, "decision_correctness": 0.14,
    "answer_uniqueness": 0.12, "modality_necessity": 0.12, "taxonomy_correctness": 0.10,
    "naturalness": 0.08, "source_gt_strength": 0.06, "no_leakage": 0.03, "diversity": 0.02,
}
# Strength of the ground-truth signal per `gt_source` (feeds `source_gt_strength` and gold gating).
GT_STRENGTH: dict[str, float] = {
    "native_label": 1.0,        # the dataset ships the exact label / timestamp
    "real_human_qa": 1.0,       # a real human-authored or spoken QA
    "derived_rule": 0.8,        # deterministic rule over native annotations (e.g. counts)
    "synthetic_verified": 0.6,  # LLM-generated, then cross-model verified
    "sampled_negative": 0.7,    # a sampled silent / negative window
}
# Neutral prior for judge-dependent subscores until the LLM judge fills them.
_JUDGE_PRIOR = 0.70
# Tier thresholds (score >= threshold); silent decisions use a stricter gold bar.
GOLD_MIN, SILVER_MIN, TRAIN_ONLY_MIN, SILENT_GOLD_MIN, MODALITY_OK_MIN = 0.85, 0.75, 0.65, 0.90, 0.80
TIERS = ("gold", "silver", "train_only", "drop")

FUTURE_EPS_S = 0.05     # evidence may reach the question time but not beyond
PROACTIVE_MAX_S = 3.0   # a proactive alert must fire within [onset, onset + 3 s]
SILENT_BUFFER_S = 10.0  # a silent window must be >= 10 s from any positive event

MODALITIES = ("", "visual", "audio", "audio_visual")  # "" = no modality required
NO_RESPONSE, PROACTIVE_ALERT, ANSWER = "no_response", "proactive_alert", "answer"
_STRONG_GT = ("native_label", "real_human_qa", "derived_rule")


def _pair(value: Any) -> tuple[float, float]:
    """[t0, t1] as floats; a missing window is (0, 0)."""
    if not value:
        return 0.0, 0.0
    return float(value[0]), float(value[1])


def _meta(qa: dict[str, Any]) -> dict[str, Any]:
    return qa.get("meta") or {}


def deterministic_verifier(qa: dict[str, Any], positives: Iterable[float] | None = None) -> list[str]:
    """Return the hard-gate failures of one QA record ([] = passes every gate).

    Args:
        qa: QA record (omnistream/schema.py field names).
        positives: times of positive events (questions, alerts) on the same source timeline; used only for the
            silent-window separation gate.
    """
    fails: list[str] = []
    es, ee = _pair(qa.get("evidence"))
    t = float(qa.get("question_time_s") or 0.0)

    # time / schema legality
    if t < 0 or es < 0 or ee < 0 or es > ee:
        fails.append("bad_time")
    if ee > t + FUTURE_EPS_S:
        fails.append("future_leak")  # the answer must not use evidence after the question time
    if (qa.get("required_modality") or "") not in MODALITIES:
        fails.append("bad_modality")

    # mode <-> answer_type consistency
    mode, kind = qa.get("mode"), qa.get("answer_type")
    if mode == "silent" and kind != NO_RESPONSE:
        fails.append("silent_needs_no_response")
    if mode == "proactive" and kind != PROACTIVE_ALERT:
        fails.append("proactive_needs_alert")
    if mode == "reactive" and kind != ANSWER:
        fails.append("reactive_needs_answer")

    if kind != NO_RESPONSE and not (qa.get("answer") or "").strip():
        fails.append("empty_answer")
    query_audio = qa.get("query_audio_path") or _meta(qa).get("query_audio_path") or ""
    if mode == "reactive" and not ((qa.get("question") or "").strip() or query_audio.strip()):
        fails.append("reactive_no_query")

    # a proactive alert must land in [onset, onset + PROACTIVE_MAX_S]; onset ~= question time
    if mode == "proactive":
        ws, we = _pair(qa.get("answer_window"))
        if not (we > ws) or ws < t - FUTURE_EPS_S or we > t + PROACTIVE_MAX_S + FUTURE_EPS_S:
            fails.append("proactive_window")

    # a silent window must be far from every positive event
    positives = list(positives or [])
    if mode == "silent" and positives:
        if min(abs(t - p) for p in positives) < SILENT_BUFFER_S:
            fails.append("silent_too_close")
    return fails


def _deterministic_subscores(qa: dict[str, Any]) -> dict[str, float]:
    """Subscores computable from the record alone; judge subscores override them."""
    gt = qa.get("gt_source")
    is_real = gt in ("native_label", "real_human_qa")
    # an item that already passed cross-model verification is credited as a prior verifier pass
    verified = _meta(qa).get("verified") in (True, "correct", "yes", "pass")
    judge_prior = 0.85 if verified else _JUDGE_PRIOR
    answer_type = qa.get("answer_type")
    return {
        "source_gt_strength": GT_STRENGTH.get(gt, 0.5),
        "no_leakage": 1.0,  # survivors already passed the future_leak gate
        "temporal_alignment": 0.9 if is_real else 0.8,  # native / real timings are trustworthy
        "answer_uniqueness": 0.85 if (answer_type == NO_RESPONSE or len((qa.get("answer") or "").split()) >= 2)
        else 0.5,
        "decision_correctness": 0.9 if is_real else (0.85 if gt == "sampled_negative" else 0.78),
        "naturalness": 0.95 if gt == "real_human_qa" else (0.82 if verified else _JUDGE_PRIOR),
        "grounding": judge_prior,
        "taxonomy_correctness": judge_prior,
        # no required modality => trivially 1.0; an audio / visual claim needs the judge
        "modality_necessity": 1.0 if not qa.get("required_modality") else 0.6,
        "diversity": 1.0,  # set at pool level
    }


def score(qa: dict[str, Any]) -> float:
    """Compute and store `qa["score"]` and `qa["subscores"]`; subscores already on the record (judge) win."""
    sub = _deterministic_subscores(qa)
    sub.update(qa.get("subscores") or {})
    qa["subscores"] = sub
    qa["score"] = round(sum(SCORE_WEIGHTS[k] * sub.get(k, 0.0) for k in SCORE_WEIGHTS), 4)
    return qa["score"]


def keep_policy(qa: dict[str, Any]) -> str:
    """Assign and return `qa["quality"]` (gold | silver | train_only | drop) from score, GT strength and modality."""
    s = qa["score"] if qa.get("score") is not None else score(qa)
    strong_gt = qa.get("gt_source") in _STRONG_GT
    modality_ok = (qa.get("subscores") or {}).get("modality_necessity", 0.0) >= MODALITY_OK_MIN
    audio_or_vision_eval = bool(qa.get("required_modality"))
    if qa.get("mode") == "silent":
        q = ("gold" if s >= SILENT_GOLD_MIN else "silver" if s >= SILVER_MIN else
             "train_only" if s >= TRAIN_ONLY_MIN else "drop")
    elif s >= GOLD_MIN and strong_gt and (not audio_or_vision_eval or modality_ok):
        q = "gold"
    elif s >= SILVER_MIN:
        q = "silver"
    elif s >= TRAIN_ONLY_MIN:
        q = "train_only"
    else:
        q = "drop"
    qa["quality"] = q
    return q


def dedup_key(qa: dict[str, Any]) -> tuple:
    """(dataset, video, ~time, skill, question+answer hash): the highest-scored item per key is kept."""
    meta = _meta(qa)
    video = meta.get("video_uid") or qa.get("source_id")
    sem = hashlib.md5(f"{(qa.get('question') or '').strip().lower()}|{(qa.get('answer') or '').strip().lower()}"
                      .encode()).hexdigest()[:8]
    return (qa.get("dataset") or meta.get("dataset") or "", video,
            round(float(qa.get("question_time_s") or 0.0), 1), qa.get("skill"), sem)


def dedup_pool(qas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop duplicates by `dedup_key`, keeping the highest `score` (a missing score counts as -1)."""
    best: dict[tuple, dict[str, Any]] = {}
    for qa in qas:
        k = dedup_key(qa)
        cur = best.get(k)
        if cur is None or (qa.get("score") or -1) > (cur.get("score") or -1):
            best[k] = qa
    return list(best.values())


def window_start(t: float, evidence: Any, window_s: float, max_window_s: float) -> tuple[float, bool]:
    """Start of the causal context window of a question at `t`.

    The window is `window_s` long and moves back to the evidence start when the evidence begins earlier, up to
    `max_window_s`. Returns `(start, evidence_inside)`; `evidence_inside` is False when the evidence starts more than
    `max_window_s` before the question.
    """
    es, _ = _pair(evidence) if evidence else (t, t)
    start = max(0.0, min(es, t - window_s))
    if t - start > max_window_s:
        return max(0.0, t - max_window_s), False
    return start, True


# ======================================================================================================================
# Prompts (prompts shared with other steps are read from data_gen/prompts/)
# ======================================================================================================================

# --- LLM judge ---
JUDGE_PROMPT = """You grade one QA item for a streaming spoken-assistant benchmark. Rate 0.0-1.0 each:
- grounding: is the gold answer well-supported / plausible for the question (not hallucinated)?
- uniqueness: does the question have a single clear answer (not vague/multi-answer)?
- naturalness: would a real person actually speak this to an assistant?
- taxonomy: does the answer match the stated need_type "{need}"?
Question: {q}
Gold answer: {a}
Reply ONLY compact JSON: {{"grounding":x,"uniqueness":x,"naturalness":x,"taxonomy":x}}"""
# judge reply key -> subscore name
JUDGE_KEYS = {"grounding": "grounding", "uniqueness": "answer_uniqueness", "naturalness": "naturalness",
              "taxonomy": "taxonomy_correctness"}

# --- cross-model re-answer, agreement and cross-turn consistency: prompt files shared with steps 2 and 3
# (data_gen/prompts/step2_egoexo_solve, step2_egoexo_same, step3_dialogue_solve, step2_egoexo_view_<view>).
VIEW_PROMPT = {"ego": "step2_egoexo_view_ego", "exo": "step2_egoexo_view_exo"}


def _prompt(name: str) -> str:
    from data_gen.sources import load_prompt

    return load_prompt(name)


def view_header(view: str) -> str:
    """Camera / perspective header of the solve prompts (ego and exo views only)."""
    return _prompt(VIEW_PROMPT[view]) if view in VIEW_PROMPT else ""


# --- audio-only reference-turn judge ---
AUDIO_JUDGE_PROMPT = """You are grading one reply of a voice assistant in a multi-turn conversation. \
The user spoke each turn \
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

# --- strict second judge rules; the judge calls run in
# step 2's Ego4D video-window generator (data_gen/sources/ego4d.py) with these deterministic checks ---
SOUND_RE = re.compile(r"\b(sound\w*|nois\w*|hear\w*|audibl\w*|hum|humming|buzz\w*|click\w*|clank\w*|clink\w*|thud\w*|"
                      r"bang\w*|rustl\w*|crinkl\w*|crunch\w*|beep\w*|ring\w*|bark\w*|music\w*|speech|talk\w*|speak\w*|"
                      r"spoke|voice\w*|laugh\w*|chatter\w*|conversation\w*|whir\w*|hiss\w*|sizzl\w*|splash\w*|"
                      r"squeak\w*|creak\w*|knock\w*|footsteps?|scrap(e|es|ing)|chirp\w*|siren\w*|rumbl\w*|whistl\w*|"
                      r"rattl\w*|tapping|thump\w*|loud\w*|quiet\w*|silen\w*|engine|motor|echo\w*|sigh\w*|breath\w*)\b",
                      re.I)
STOP = set("""a an the of to in at by for from with into onto over under and or but then next
before after while during once when immediately right just first again also around through its his her
their them they he she it this that these those is are was were be been being do does did doing what which who
person camera wearer another other man woman someone something some one two video clip start end beginning near
has have had there here right left hand hands both""".split())
NEG_RE = re.compile(r"\b(does not|doesn't|did not|didn't|do not|no (further|other|more|additional) \w+|nothing|"
                    r"not (perform|do|seen|shown|visible))\b", re.I)
SPAN_RE = re.compile(r"^\[(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s\]\s*([^:]*):")
IMMEDIATE_RE = re.compile(r"\b(immediately|right|just|directly)\s+(after|before)\b|\bnext\b|\bthen\b", re.I)
META2_RE = re.compile(r"\b(sound|speech|audio|visual|action|scene) (line|lines|observation|note)s?\b|"
                      r"\blines? (indicates?|says|states?|mentions?)\b|"
                      r"\b(stated|listed|given|provided|mentioned) (in|by) the\b", re.I)
# Hedges and simile source guesses ("like a plastic bag", "characteristic of a motor") copied from Qwen sound lines.
HEDGE_RE = re.compile(r"\b(likely|possibly|probably|perhaps|maybe|might|may|could|suggest\w*|as if|as though|seems?|"
                      r"appears? to be|like|similar to|characteristic of|resembl\w*|"
                      r"consistent with)\b", re.I)
TIME_WORDS = {"start", "later", "end", "begin", "video", "again", "second", "time", "instance", "earlier", "last",
              "final", "clip"}
SIMILE_RE = re.compile(r"\b(?:possibly|probably|likely|perhaps|like|such as|suggest\w*|as if|as though|similar to|"
                       r"consistent with|resembl\w*|characteristic of)\b[^,.;()]*", re.I)
STRICT_KEYS = ("answers_question", "temporal_ok", "audio_ok", "speaker_ok", "supported", "answerable")

# --- frame check and exo audit ---
FRAME_CAM = {"ego": "the user's own head-mounted camera (first-person view)",
             "exo": "a fixed camera filming the user (the person in view) from a few meters away"}
FRAME_PROMPT = """You check one training example for a real-time video assistant. The images are contact sheets
(chronological, row-major) from the clip the assistant sees, filmed by {cam}: image 1 covers the whole clip, image 2
the last seconds before the reply. Audio is not available to you.

User turn(s), in order (the reply answers only the last one; a proactive example has no question): {questions}
Assistant reply: {answer}

Is the reply consistent with what is VISIBLE? Answer "contradicted" only when the frames clearly show something
different (a different object, state, count, hand/side from the user's own perspective, or action). Answer
"unverifiable" when the reply depends on sound or speech, expert or general knowledge, events too brief or small to
see at this resolution, or nothing visible decides it. Otherwise "supported".
Reply with JSON only: {{"verdict": "supported|contradicted|unverifiable", "notes": "<one short sentence>"}}"""
AUDIT_PROMPT = """You audit one training example for a video assistant. The images are contact sheets (chronological,
row-major) from the training clip, filmed by a FIXED THIRD-PERSON camera: image 1 covers the whole clip, image 2
the last seconds before the assistant replies. Judge ONLY from what is visible (audio is not available to you;
ignore claims that are purely about sounds or speech).

Caption facts the example was generated from (times in seconds relative to the reply moment):
{facts}

User question(s), in order (the assistant answers only the last one): {questions}
Assistant target reply: {answer}

Return JSON only: {{"caption_supported": true|false, "answer_supported": true|false, "unverifiable_audio_only":
true|false, "non_visual_advice": true|false, "notes": "<one short sentence>"}}
non_visual_advice = the reply is mainly expert advice or general knowledge (what the person should do, how a
technique or recipe should go), not a claim about what is visible; judge answer_supported only on its visible parts.
caption_supported = the visual caption facts are broadly consistent with the frames (no clearly wrong person,
object, action or body part). answer_supported = the reply (and the question's premise) is consistent with the
frames; a "no response" target is supported when nothing visible calls for a reply."""


# ======================================================================================================================
# LLM helpers (clients come from omnistream/llm.py; anything with `.chat(messages, **kw) -> str` and `.model` works)
# ======================================================================================================================

def user_message(prompt: str, images: list[str] | None = None) -> list[dict[str, Any]]:
    """A single user turn; images (JPEG paths) are attached as data URLs."""
    if not images:
        return [{"role": "user", "content": prompt}]
    return [{"role": "user", "content": [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                            base64.b64encode(Path(p).read_bytes()).decode()}} for p in images]}]


def ask_json(client: Any, prompt: str, images: list[str] | None = None, **params: Any) -> dict[str, Any]:
    """One user-turn chat; returns the first JSON object of the reply, or {} when there is none."""
    obj = extract_json(client.chat(user_message(prompt, images), **params) or "")
    return obj if isinstance(obj, dict) else {}


def model_key(name: str | None) -> str:
    """Comparable model id: 'openai/gpt-oss-20b' and 'gpt-oss-20b' are the same model."""
    return (name or "").rstrip("/").split("/")[-1].lower()


def pick_verifier(clients: list[Any], writer_model: str | None) -> Any:
    """First client whose model differs from the writer's (cross-model verification); the first client otherwise."""
    for c in clients:
        if model_key(getattr(c, "model", "")) != model_key(writer_model):
            return c
    return clients[0]


# ======================================================================================================================
# 2. LLM judge
# ======================================================================================================================

def judge_subscores(client: Any, qa: dict[str, Any], temperature: float = 0.0, max_tokens: int = 80
                    ) -> dict[str, float] | None:
    """Judge grounding / uniqueness / naturalness / taxonomy (0..1) as subscores; None when the reply is unusable."""
    q = (qa.get("question") or "(proactive alert)").strip()
    a = (qa.get("answer") or "<no response>").strip()
    try:
        d = ask_json(client, JUDGE_PROMPT.format(need=qa.get("skill"), q=q, a=a), temperature=temperature,
                     max_tokens=max_tokens)
        return {name: max(0.0, min(1.0, float(d[key]))) for key, name in JUDGE_KEYS.items()}
    except (KeyError, TypeError, ValueError):
        return None


# ======================================================================================================================
# 3. Cross-model answer verification from the captions
# ======================================================================================================================

AUDIO_MODALITIES = {"audio", "speech", "sound", "asr", "ambient"}


def event_time(e: dict[str, Any]) -> float:
    return float(e.get("t0", e.get("t", 0.0)))


def channel(e: dict[str, Any]) -> str:
    """'audio' facts are heard, 'visual' facts are seen (the facts format of the prompts)."""
    return "audio" if (e.get("modality") or e.get("channel")) in AUDIO_MODALITIES else "visual"


def render_facts(events: list[dict[str, Any]], t0: float, t_end: float, audio_only: bool = False,
                 visual_only: bool = False, max_lines: int = 120, ref: float | None = None) -> str:
    """Timeline events in [t0, t_end] as '  -12.3s (visual) text' lines, times relative to `ref` (default t_end)."""
    ref = t_end if ref is None else ref
    lines = []
    for e in sorted(events, key=event_time):
        t = event_time(e)
        if t < t0 - 1e-6 or t > t_end + 1e-6:
            continue
        ch = channel(e)
        if (audio_only and ch != "audio") or (visual_only and ch != "visual"):
            continue
        lines.append(f"  {t - ref:+.1f}s ({ch}) {e.get('text', '')}")
    return "\n".join(lines[-max_lines:])


def reanswer(client: Any, question: str, answer: str, facts: str, view: str, max_tokens: int = 2048
             ) -> tuple[str, str]:
    """Second-model answer from the facts + agreement check; returns (status, solver_answer).

    status: ok | solver_unknown (ambiguous, unknown or unsupported premise) | solver_mismatch.
    """
    sol = ask_json(client, _prompt("step2_egoexo_solve").format(view_hdr=view_header(view), facts=facts,
                                                                dialogue=f"Question: {question}"),
                   temperature=0.0, max_tokens=max_tokens)
    b = str(sol.get("answer") or "").strip()
    if sol.get("ambiguous") or not b or b.upper().startswith("UNKNOWN") or \
            sol.get("premise_supported") is False and not answer.lower().startswith("no"):
        return "solver_unknown", b
    same = ask_json(client, _prompt("step2_egoexo_same").format(question=question, a=answer, b=b), temperature=0.0,
                    max_tokens=max_tokens).get("same")
    return ("ok" if same else "solver_mismatch"), b


# ======================================================================================================================
# 4. Cross-turn consistency of multi-turn conversations
# ======================================================================================================================

def verified_prefix(client: Any, turns: list[dict[str, Any]], events: list[dict[str, Any]], view: str, t0: float,
                    min_turns: int = 2, max_tokens: int = 4096) -> tuple[int, list[dict[str, Any]]]:
    """Length of the longest prefix whose turns the verifier re-answers identically (0 if shorter than `min_turns`).

    Each turn k is answered from the facts in [t0, t_k] (times relative to t_k) plus the earlier questions and
    answers; `turns` items carry `question`, `answer` and `question_time_s`. Returns (prefix length, per-turn log).
    """
    qs = [str(t.get("question") or "").strip() for t in turns]
    ans = [str(t.get("answer") or "").strip() for t in turns]
    log: list[dict[str, Any]] = []
    for k, (q, a) in enumerate(zip(qs, ans)):
        tk = float(turns[k].get("question_time_s") or 0.0)
        facts = render_facts(events, t0, tk, ref=tk)
        dialogue = "".join(f"User: {qs[j]}\nAssistant: {ans[j]}\n" for j in range(k)) + f"User: {q}"
        sol = ask_json(client, _prompt("step3_dialogue_solve").format(view_hdr=view_header(view), facts=facts,
                                                                      dialogue=dialogue),
                       temperature=0.0, max_tokens=max_tokens)
        b = str(sol.get("answer") or "").strip()
        if sol.get("ambiguous") or not b or b.upper().startswith("UNKNOWN"):
            log.append({"turn": k, "status": "solver_unknown", "solver_answer": b})
            break
        context_q = (" / ".join(qs[:k]) + " / " + q) if k else q
        if not ask_json(client, _prompt("step2_egoexo_same").format(question=context_q, a=a, b=b), temperature=0.0,
                        max_tokens=max_tokens).get("same"):
            log.append({"turn": k, "status": "solver_mismatch", "solver_answer": b})
            break
        log.append({"turn": k, "status": "ok", "solver_answer": b})
    n = sum(x["status"] == "ok" for x in log)
    return (n if n >= min_turns else 0), log


# ======================================================================================================================
# 5. Audio-only conversations: reference-turn judge and salvage
# ======================================================================================================================

def _active_rules(spec: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """Standing rules in force for the reply to user turn `turn`: stated at or before it and not revoked."""
    return [r for r in spec.get("rules", []) if r["turn"] <= turn and
            (r.get("revoked_at") is None or r["revoked_at"] > turn)]


def audio_view(conv: dict[str, Any]) -> dict[str, Any]:
    """The judge's view of an audio-only conversation (user transcripts, reference replies, per-type fields)."""
    meta = conv.get("meta") or {}
    turns = []
    for t in conv.get("turns") or []:
        tm = t.get("meta") or {}
        turns.append({"user": t.get("spoken_text") or t.get("question") or "", "assistant": t.get("answer") or "",
                      "checks": t.get("checks") or tm.get("checks") or [],
                      "current_text": t.get("current_text") or tm.get("current_text") or "",
                      "final_intent": t.get("final_intent") or tm.get("final_intent") or ""})
    first = (conv.get("turns") or [{}])[0]
    return {"type": meta.get("type") or first.get("skill") or "", "turns": turns, "n_user_turns": len(turns),
            "spec": meta.get("spec") or {}, "answer_key": meta.get("answer_key", ""),
            "must_account_for": meta.get("must_account_for", ""), "ambient": meta.get("ambient")}


def _user_line(view: dict[str, Any], j: int) -> str:
    a = view.get("ambient")
    note = f" [background sound audible while the user spoke: {a['caption']}]" if a and a.get("turn") == j else ""
    return view["turns"][j]["user"] + note


def audio_judge_turn(client: Any, view: dict[str, Any], k: int, candidate: str, with_reference: bool = True,
                     max_tokens: int = 3000) -> dict[str, Any]:
    """Judge verdict for `candidate` as the reply to user turn `k` ({"judge_error": ...} when unusable)."""
    t = view["turns"][k]
    typ = view["type"]
    extra = ""
    if typ == "voice_editing":
        extra = f"\nTHE DRAFT TEXT AFTER THIS TURN SHOULD BE (wording may vary only where the user asked):\n" \
                f"{t['current_text']}\n"
    if typ == "inference_memory" and k == view["n_user_turns"] - 1:
        extra = f"\nCORRECT ANSWER TO THE FINAL QUESTION: {view['answer_key']}\n"
    if typ == "voice_repair":
        extra = (f"\nWHAT THE USER FINALLY WANTS IN THIS TURN (after their own spoken corrections; retracted values "
                 f"are wrong): {t['final_intent']}\n")
    if typ in ("implicit_memory", "ambient_memory") and k == view["n_user_turns"] - 1:
        extra = (f"\nTHE REPLY MUST TAKE INTO ACCOUNT (from earlier in the conversation, not restated by the user): "
                 f"{view['must_account_for']}\n")
    ref = (f"\nREFERENCE REPLY (one acceptable answer, not the only one):\n{t['assistant']}\n"
           if with_reference else "")
    checks = t["checks"]
    if typ == "self_coherence" and k <= view["spec"].get("commit_turn", 0):
        # the commitment turn is open: later turns are judged for consistency with what the history committed to
        checks = ["respond helpfully to the request and commit to concrete specifics (choices, order, numbers)"]
        ref = ""
    rules = _active_rules(view["spec"], k) if typ == "retention" else []
    rules_text = "\n".join(f"- {r['say'][0].upper() + r['say'][1:]}." for r in rules) or \
        "- (none beyond the conversation)"
    history = "\n".join(f"USER: {_user_line(view, j)}\nASSISTANT: {view['turns'][j]['assistant']}"
                        for j in range(k)) or "(this is the first turn)"
    prompt = AUDIO_JUDGE_PROMPT.format(history=history, user=_user_line(view, k), rules=rules_text,
                                       checks="\n".join(f"- {c}" for c in checks), extra=extra, reference=ref,
                                       candidate=candidate,
                                       score_ref=" (10 = as good as or better than the reference)"
                                       if with_reference else "")
    err = None
    for _ in range(2):  # one retry on a failed or unparseable call
        try:
            obj = ask_json(client, prompt, temperature=0.0, max_tokens=max_tokens)
            if "correct" in obj:
                return obj
            err = "unparsed"
        except Exception as e:  # noqa: BLE001 - transport errors become a judge error
            err = type(e).__name__
    return {"judge_error": err}


def audio_accepted(v: dict[str, Any]) -> bool:
    """correct, complete and constraints_ok all true and score >= 7."""
    return (not v.get("judge_error") and v.get("correct") is True and v.get("complete") is True
            and v.get("constraints_ok") is True and float(v.get("score") or 0) >= 7)


def audio_salvage(view: dict[str, Any], verdicts: list[dict[str, Any]]) -> tuple[int, str]:
    """Turns to keep after the reference-turn judge: (n_turns, status).

    A failing turn drops the conversation, except that a verified prefix of at least two turns is kept for types
    whose value does not hinge on the final turn (self_coherence also needs a turn after its commitment), and never
    when the failure is a judge error.
    """
    bad = [k for k, v in enumerate(verdicts) if not audio_accepted(v)]
    if not bad:
        return len(verdicts), "kept"
    cut = min(bad)
    errors = any(verdicts[k].get("judge_error") for k in bad)
    need = {"retention": 2, "voice_editing": 2, "voice_repair": 2,
            "self_coherence": view["spec"].get("commit_turn", 0) + 2}
    if view["type"] in need and cut >= need[view["type"]] and not errors:
        return cut, "kept_truncated"
    return 0, "ref_judge_error" if errors else "ref_judge_fail"


# ======================================================================================================================
# 6. Strict-judge rules for caption-grounded video QA (deterministic checks)
# ======================================================================================================================

def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 3 and w[-1] == w[-2] else w  # cutting -> cutt -> cut


def content(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


def action_repeat(q: str, a: str) -> bool:
    """True for after/before/next questions whose answer's main clause repeats the question's reference action.

    The reference action's leading verb + next content word (+ object after a particle like up / off) must appear
    in the answer once its restating "After ...," / "... after ..." sub-clause is removed, or the answer continues it.
    """
    ql = re.sub(r"\bnext to\b", "beside", q.lower())
    if not re.search(r"\b(after|before|next)\b", ql) or " or " in ql or re.match(r"(did|does|do|is|was)\b", ql):
        return False
    ref = re.split(r"\b(?:after|before)\b", ql, maxsplit=1)
    ref = ref[1] if len(ref) > 1 else ql
    main = re.sub(r"^\s*(right |immediately |just )?(after|before|once|when|having)\b[^,]*,", "", a.lower())
    main = re.split(r"\b(?:after|before)\b", main, maxsplit=1)[0]
    ref, main = content(ref), content(main)
    particles = {"up", "down", "on", "off", "out", "away", "back", "continu"}
    lead = tuple(ref[:3] if len(ref) >= 3 and ref[1] in particles else ref[:2])  # "pick up knife", "open drawer"
    if len(lead) >= 2 and any(tuple(main[i:i + len(lead)]) == lead for i in range(len(main))):
        return True
    # same leading verb plus 2 shared object words, or "continues <ref verb>": a continuation, not a next action
    shared = (set(main[1:]) & set(ref[1:])) - particles
    return bool(ref and main) and ((main[0] == ref[0] and len(shared) >= 2)
                                   or (main[0] == "continu" and ref[0] in main))


def find_line(lines: list[str], s: str) -> str | None:
    """The evidence line the judge copied (prefix match after whitespace / case normalisation)."""
    s = re.sub(r"\s+", " ", (s or "").strip().lower()).rstrip(". ")
    if len(s) < 12:
        return None
    hits = [x for x in lines if re.sub(r"\s+", " ", x.lower()).startswith(s)]
    return hits[0] if hits else None


def temporal_check(ev: str, q: str, earlier: str, later: str) -> str:
    """Deterministic verdict on the judge-located lines ('' = ok).

    Both must be distinct action lines found verbatim with non-overlapping ranges in the asserted order;
    "immediately / right / next" also needs a gap of at most 10 s and no other action line of the same actor between.
    """
    lines = [x.strip() for x in ev.split("\n") if x.strip()]
    a, b = find_line(lines, earlier), find_line(lines, later)
    if a is None or b is None:
        return "ts_line_not_found"
    if a == b:
        return "ts_same_line"
    ma, mb = SPAN_RE.match(a), SPAN_RE.match(b)
    if not ma or not mb or "action" not in ma.group(3) or "action" not in mb.group(3):
        return "ts_not_action_lines"
    a0, a1, b0, b1 = float(ma.group(1)), float(ma.group(2)), float(mb.group(1)), float(mb.group(2))
    if not (a1 <= b0 and a0 < b0):
        return "ts_overlap_or_wrong_order"
    if IMMEDIATE_RE.search(q):
        if b0 - a1 > 10:
            return "ts_not_immediate_gap"
        for x in lines:
            m = SPAN_RE.match(x)
            if m and x not in (a, b) and m.group(3) == mb.group(3) and a1 <= float(m.group(1)) \
                    and float(m.group(2)) <= b0:
                return "ts_not_immediate_between"
    return ""


def degenerate_options(q: str) -> bool:
    """True for "which happens first: X or Y" questions whose options are the same action up to time words."""
    if " or " not in q.lower():
        return False
    parts = re.split(r":|\bfirst,|\bfirst\b", q, maxsplit=1)[-1].split(" or ", 1)
    return len(parts) == 2 and set(content(parts[0])) - TIME_WORDS == set(content(parts[1])) - TIME_WORDS


def hedged_sound(task: str, q: str, a: str) -> bool:
    """True if a sound row hedges (or uses a simile source) anywhere, or a describe sentence mentioning a sound does."""
    if task == "sound":
        return bool(HEDGE_RE.search(q + " " + a))
    return task == "describe" and any(SOUND_RE.search(x) and HEDGE_RE.search(x) for x in re.split(r"(?<=[.!?])\s+", a))


def hedge_only_terms(ev: str, text: str) -> set[str]:
    """Content words of `text` found in the evidence only inside sound-line hedges, never in plain evidence text."""
    hedged, plain = [], []
    for x in ev.split("\n"):
        m = SPAN_RE.match(x)
        if m and "sound" in m.group(3):
            body = x.split(":", 1)[1]
            head, _, lik = body.partition("(likely:")
            spans = SIMILE_RE.findall(head)  # "like a hose or pressure washer" up to the next , . ;
            plain.append(SIMILE_RE.sub(" ", head))
            hedged += [lik] + spans
        else:
            plain.append(x)
    hedge_words = {"as", "if", "though", "like", "likely", "possibly", "probably", "perhaps", "such", "suggest",
                   "suggesting", "similar", "consistent", "resembl", "characteristic"}
    return (set(content(text)) & set(content(" ".join(hedged)))) - set(content(" ".join(plain))) - hedge_words


def sound_premise_repeat(q: str, a: str) -> bool:
    """True for sound questions whose premise is itself the sound ("when the person is humming" -> "a humming")."""
    qs = {stem(m.group(0).lower()) for m in SOUND_RE.finditer(q)}
    shared = qs & {stem(m.group(0).lower()) for m in SOUND_RE.finditer(a)}
    return bool(shared - {"sound", "heard", "hear", "nois", "audibl", "loud"})


def sound_check(ev: str, a: str, j: dict[str, Any]) -> str:
    """Deterministic verdict on the judge-located sound / event lines ('' = ok)."""
    lines = [x.strip() for x in ev.split("\n") if x.strip()]
    sl = find_line(lines, j["sound_line"])
    if sl is None or "sound" not in (SPAN_RE.match(sl).group(3) if SPAN_RE.match(sl) else ""):
        return "snd_line_not_found"
    plain = re.split(r"\(likely:", sl.split(":", 1)[1])[0]
    plain = re.split(r"\b(?:possibly|like|such as|suggesting|as if)\b", plain)[0]
    if len((set(content(plain)) & set(content(a))) - {"sound", "nois", "heard", "hear", "seri"}) < 2:
        return "snd_answer_not_in_plain_claim"
    if j["ties_to_event"]:
        el = find_line(lines, j["event_line"])
        if el is None or not SPAN_RE.match(el) or "sound" in SPAN_RE.match(el).group(3) or "speech" in el[:40]:
            return "snd_event_not_found"
        ms, me = SPAN_RE.match(sl), SPAN_RE.match(el)
        if float(ms.group(1)) >= float(me.group(2)) or float(me.group(1)) >= float(ms.group(2)):
            return "snd_event_no_overlap"
    return ""


def needs_strict_judge(task: str, a: str) -> bool:
    return task in ("temporal", "sound") or (task == "describe" and bool(SOUND_RE.search(a)))


# ======================================================================================================================
# 7. Frame check and exo audit (vision-language model on contact sheets)
# ======================================================================================================================

def contact_sheets(video: str, start_s: float, answer_t: float, out_base: str) -> list[str]:
    """Two contact sheets of [start_s, answer_t]: the whole window (5x2) and the last ~8 s at 1 fps (4x2)."""
    from omnistream.media import ffmpeg

    dur = max(0.0, answer_t - start_s)
    a, b = f"{out_base}_all.jpg", f"{out_base}_end.jpg"
    fps_all = max(0.2, 10.0 / max(dur, 1.0))
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", video, "-vf",
                    f"fps={fps_all:.3f},scale=384:-2,tile=5x2:padding=4:margin=4", "-frames:v", "1", a],
                   capture_output=True)
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{max(start_s, answer_t - 8.0):.2f}", "-t", "8.5", "-i",
                    video, "-vf", "fps=1,scale=384:-2,tile=4x2:padding=4:margin=4", "-frames:v", "1", b],
                   capture_output=True)
    return [p for p in (a, b) if os.path.isfile(p) and os.path.getsize(p) > 0]


def _with_sheets(video: str, start_s: float, answer_t: float, fn: Callable[[list[str]], dict[str, Any]]
                 ) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="omnistream_sheets_") as tmp:
        imgs = contact_sheets(video, start_s, answer_t, os.path.join(tmp, "sheet"))
        if len(imgs) < 2:
            return {"verdict": "error_no_frames"}
        return fn(imgs)


def frame_check(client: Any, video: str, start_s: float, answer_t: float, questions: list[str], answer: str,
                view: str, max_tokens: int = 512) -> dict[str, Any]:
    """supported | contradicted | unverifiable for a non-silent answer (error_* verdicts are retried later)."""
    prompt = FRAME_PROMPT.format(cam=FRAME_CAM.get(view, FRAME_CAM["exo"]), questions=json.dumps(questions),
                                 answer=answer)

    def judge(imgs: list[str]) -> dict[str, Any]:
        text = client.chat(user_message(prompt, imgs), temperature=0.0, max_tokens=max_tokens) or ""
        m = re.search(r'"verdict"\s*:\s*"(supported|contradicted|unverifiable)"', text)
        if not m:
            return {"verdict": "error_vlm"}
        note = re.search(r'"notes"\s*:\s*"([^"]*)"', text)
        return {"verdict": m.group(1), "notes": note.group(1) if note else ""}

    return _with_sheets(video, start_s, answer_t, judge)


def exo_audit_judge(client: Any, video: str, start_s: float, answer_t: float, facts: str, questions: list[str],
                    answer: str, max_tokens: int = 512) -> dict[str, Any]:
    """Audit one exo item: are the caption facts and the answer supported by the frames?"""
    prompt = AUDIT_PROMPT.format(facts=facts or "(none)", questions=json.dumps(questions),
                                 answer="(no response)" if answer == SILENT else answer)

    def judge(imgs: list[str]) -> dict[str, Any]:
        v = ask_json(client, prompt, images=imgs, temperature=0.0, max_tokens=max_tokens)
        return {"status": "judged", **v} if v else {"status": "vlm_failed"}

    out = _with_sheets(video, start_s, answer_t, judge)
    return {"status": "no_frames"} if out.get("verdict") == "error_no_frames" else out


def exo_audit_sample(items: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Seeded round-robin sample over styles (`item["style"]`) of up to `n` items."""
    rng = random.Random(seed)
    by_style: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_style.setdefault(str(it.get("style")), []).append(it)
    pick: list[dict[str, Any]] = []
    while len(pick) < min(n, len(items)):
        for s in sorted(by_style):
            if by_style[s] and len(pick) < n:
                pick.append(by_style[s].pop(rng.randrange(len(by_style[s]))))
    return pick


def exo_audit_report(results: list[dict[str, Any]], min_judged: int, min_answer: float, min_caption: float
                     ) -> dict[str, Any]:
    """PASS needs >= min_judged judged rows (answer rate over visual claims) and both support rates >= the minima."""
    j = [r for r in results if r.get("status") == "judged"]
    ans = [r for r in j if not r.get("unverifiable_audio_only") and not r.get("non_visual_advice")]
    rep = {"sampled": len(results), "judged": len(j),
           "answer_supported_rate": round(sum(bool(r.get("answer_supported")) for r in ans) / max(1, len(ans)), 3),
           "caption_supported_rate": round(sum(bool(r.get("caption_supported")) for r in j) / max(1, len(j)), 3),
           "answer_rate_denominator": len(ans)}
    rep["pass"] = bool(len(ans) >= min_judged and rep["answer_supported_rate"] >= min_answer
                       and rep["caption_supported_rate"] >= min_caption)
    return rep


# ======================================================================================================================
# Inputs and sharded, resumable result caches (step 6 and export)
# ======================================================================================================================

def workspace_rows(patterns: str | Iterable[str], keep: Callable[[dict[str, Any]], Any] | None = None
                   ) -> list[dict[str, Any]]:
    """JSONL rows of every file matching `patterns` (relative to ${OMNISTREAM_WORKSPACE}/data unless absolute)."""
    import glob

    from omnistream import paths
    from omnistream.io import read_jsonl

    root = paths.workspace() / "data"
    files: list[str] = []
    for pattern in [patterns] if isinstance(patterns, str) else patterns:
        path = pattern if os.path.isabs(pattern) else str(root / pattern)
        files += sorted(p for p in glob.glob(path) if p not in files)
    return [r for f in files for r in read_jsonl(f) if keep is None or keep(r)]


def shard_tag(shard: int, num_shards: int) -> str:
    """'' for a single process, else '.shard-003-of-008' (suffix of per-shard work files)."""
    return "" if num_shards <= 1 else f".shard-{shard:03d}-of-{num_shards:03d}"


def cached_results(work: str | Path, stem: str, key: str) -> dict[Any, dict[str, Any]]:
    """key -> result from `<stem>.jsonl` and every `<stem>.shard-*.jsonl` in `work` (the last result per key wins)."""
    from omnistream.io import read_jsonl

    work = Path(work)
    out: dict[Any, dict[str, Any]] = {}
    for path in [work / f"{stem}.jsonl"] + sorted(work.glob(f"{stem}.shard-*.jsonl")):
        if path.exists():
            for r in read_jsonl(path):
                out[r[key]] = r
    return out


def resumable_results(rows: list[dict[str, Any]], key: str, work: str | Path, stem: str,
                      fn: Callable[[dict[str, Any]], dict[str, Any] | None], shard: int = 0, num_shards: int = 1,
                      workers: int = 1) -> dict[Any, dict[str, Any]]:
    """Apply `fn` (thread pool) to the rows without a cached result in any `<stem>*` file; returns key -> result.

    New results are appended to this shard's file as they finish. `fn` returning None or raising leaves the row for
    the next run (transient endpoint or ffmpeg failures are retried instead of being recorded).
    """
    from data_gen.sources import parallel_resumable

    have = cached_results(work, stem, key)
    todo = [r for r in rows if r[key] not in have]

    def safe(row: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return fn(row)
        except Exception as e:  # noqa: BLE001 - retried on the next run
            print(f"[{stem}] retry later {row.get(key)}: {type(e).__name__}: {e}", flush=True)
            return None

    if todo:
        out = Path(work) / f"{stem}{shard_tag(shard, num_shards)}.jsonl"
        have.update({r[key]: r for r in parallel_resumable(todo, key, out, safe, workers)})
    return have
