#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score rollout candidates with resumable, replicated local gpt-oss judges."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

from rl.runtime import (
    append_jsonl,
    atomic_write_json,
    canonical_json,
    fingerprint_checkpoint,
    load_yaml,
    record_fingerprint,
    repair_incomplete_jsonl_tail,
    sha256_json,
    split_thinking_completion,
    thinking_enabled,
)

from rl.rewards import context as score_context

logger = logging.getLogger(__name__)
REWARD_SCHEMA = "batch_grpo_reward_v1"

JUDGE_SYSTEM_PROMPT = """You are a strict reference-anchored evaluator of a real-time multimodal assistant.
Return exactly one JSON object and no prose. The schema is:
{"score": <integer 0-100>, "valid": <true|false>, "verdict": "ok|incorrect|empty|hallucinated|malformed", "reason": "<brief>"}
The supplied reference utterance is the authoritative gold target, never optional background.
Compare the candidate's core answer against that reference before assigning a score. Do not reward
an answer merely because it is plausible. A contradiction, different entity/action/sound, or other
semantic mismatch must score near zero. Equivalent wording should score highly even when the
candidate echoes the question or adds a cautious explanation. Use valid=false only when there is no
well-formed answer (empty or malformed); an understandable but wrong answer is valid=true with
verdict=incorrect or hallucinated. Score bands: 90-100 equivalent, 60-89 mostly correct, 30-59
partially correct, 1-29 mostly wrong, and 0 empty/malformed/fully contradictory or hallucinated.
Judge semantic answer quality, not style, verbosity, or agreement by surface form."""
REACTIVE_RUBRIC = (
    "The reference is the gold answer to the question. Compare the candidate's core proposition "
    "directly with the reference: equivalent conclusions score highly; contradictions or a "
    "different claimed event, object, action, or sound score near zero. The question only "
    "disambiguates what is being answered."
)
PROACTIVE_RUBRIC = (
    "The reference is the expected utterance. Score relevance to the same situation and semantic "
    "compatibility with that reference. Penalize contradictions, invented facts, and intrusive or "
    "non-sequitur responses; plausibility alone is insufficient."
)
ANSWER_LABEL_RE = re.compile(r"(?im)^\s*(?:final\s+)?answer\s*:\s*")


class JudgeBackend(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str:
        ...


class VLLMJudge:
    def __init__(self, config: Mapping[str, Any]) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        judge = config["judge"]
        self.tokenizer = AutoTokenizer.from_pretrained(judge["model_path"])
        self.reasoning_effort = str(judge.get("reasoning_effort", "low"))
        self.llm = LLM(
            model=judge["model_path"],
            tensor_parallel_size=1,
            dtype="bfloat16",
            max_model_len=int(judge.get("max_model_len", 8192)),
            gpu_memory_utilization=float(judge.get("gpu_memory_utilization", 0.9)),
            trust_remote_code=bool(judge.get("trust_remote_code", False)),
        )
        self.params = SamplingParams(
            temperature=float(judge.get("temperature", 0.0)),
            max_tokens=int(judge.get("max_tokens", 256)),
        )

    def generate(self, messages: list[dict[str, str]]) -> str:
        return self.generate_many([messages])[0]

    def generate_many(self, batch: list[list[dict[str, str]]]) -> list[str]:
        """Generate one completion per conversation in a single vLLM call (rubric requirements)."""

        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=self.reasoning_effort,
            )
            for messages in batch
        ]
        outputs = self.llm.generate(prompts, self.params, use_tqdm=False)
        return [output.outputs[0].text.strip() for output in outputs]


class TransformersJudge:
    def __init__(self, config: Mapping[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        judge = config["judge"]
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(judge["model_path"])
        self.model = AutoModelForCausalLM.from_pretrained(
            judge["model_path"],
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=judge.get("attn_implementation", "sdpa"),
        ).eval()
        self.max_tokens = int(judge.get("max_tokens", 256))

    def generate(self, messages: list[dict[str, str]]) -> str:
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_tokens,
            )
        return self.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()


def load_judge(config: Mapping[str, Any]) -> JudgeBackend:
    backend = str(config["judge"].get("backend", "vllm"))
    if backend == "vllm":
        return VLLMJudge(config)
    if backend == "transformers":
        return TransformersJudge(config)
    raise ValueError(f"unsupported judge backend: {backend}")


def parse_judge_score(text: str) -> dict[str, Any]:
    """Parse a strict judge JSON object and normalize its score to [0, 1]."""

    decoder = json.JSONDecoder()
    parsed: dict[str, Any] | None = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and {"score", "valid"}.issubset(value):
            parsed = value
    if parsed is None:
        raise ValueError("judge output contains no JSON object")
    if not isinstance(parsed.get("valid"), bool):
        raise ValueError("judge JSON field 'valid' must be boolean")
    score = parsed.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("judge JSON field 'score' must be numeric")
    score = float(score)
    if not math.isfinite(score) or not 0.0 <= score <= 100.0:
        raise ValueError("judge score must be in [0, 100]")
    if not parsed["valid"]:
        score = 0.0
    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict in {"empty", "hallucinated", "malformed"}:
        score = 0.0
    return {
        "reward": score / 100.0,
        "score_100": score,
        "valid": bool(parsed["valid"]),
        "verdict": verdict or "ok",
        "reason": str(parsed.get("reason") or "").strip(),
        "parsed": parsed,
    }


parse_reward = parse_judge_score


def extract_answer_utterance(text: str) -> str:
    """Remove echoed-question wrappers while retaining the model's actual answer."""

    value = str(text or "").strip()
    matches = list(ANSWER_LABEL_RE.finditer(value))
    if matches:
        value = value[matches[-1].end() :].strip()
    return value


EXACT_REWARD_TYPES = frozenset({"exact", "option", "speaker"})
EXACT_MATCH_VERSION = 3
SILENT_ANSWER = "no need to response"
POLARITY_WORDS = frozenset({"yes", "no"})
POLARITY_WINDOW = 3
_OPTION_LETTER_RE = re.compile(
    r"^\s*(?:option\s+)?(?:\(([a-h])\)|([a-h])(?:[.:)]|\s*$))", re.IGNORECASE
)
# Words that turn a multi-candidate answer into a hedge ("red or blue", "3 or maybe 4", "both A and B").
# Without this, earliest-mention-wins gave full credit to answers that list every candidate.
_HEDGE_RE = re.compile(r"\b(or|either|both|maybe|possibly|perhaps|might|unsure|unclear)\b")
# Exact-checkable rows are scored for correctness, not completeness; cap the length-guard threshold so
# a correct "No, you haven't yet." is not halved by a 0.6x-of-long-reference rule.
EXACT_MAX_MIN_WORDS = 3.0
_STOP_WORDS = frozenset(
    "a an the of to in on at and or is are was were be by with for from that this it its "
    "their his her they he she you your i my me we our".split()
)


def _row_field(prompt: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Read a per-row reward field from the prompt top level or its source metadata."""

    if key in prompt and prompt[key] is not None:
        return prompt[key]
    metadata = (prompt.get("source") or {}).get("metadata") or {}
    value = metadata.get(key)
    return default if value is None else value


def reward_type_of(prompt: Mapping[str, Any]) -> str:
    value = str(_row_field(prompt, "reward_type", "judge") or "judge").strip().lower()
    if value not in {"judge", RUBRIC_REWARD_TYPE, CONTEXT_REWARD_TYPE} and value not in EXACT_REWARD_TYPES:
        raise ValueError(f"unsupported reward_type: {value!r}")
    return value


# --- Rubric reward (multi-turn pool rows) ----------------------------------------------------------------------
# A rubric row carries `requirements` (3-6 checkable statements about the final answer) and `user_transcripts`
# (one per user audio turn). Each requirement is either checked in code (`check` set: word count, begins-with,
# ends-with-question, forbidden words, no digits) or judged by gpt-oss with the AudioMC dataset-card rubric
# prompt over the full transcript ("User: ... / Assistant: ..." with the policy's final answer as the last
# assistant turn). Reward = fraction of requirements met. The `<think>` gate still applies; the length guard does
# not. The rubric rules enter the judge fingerprint only when `reward.rubric` is configured, so configs without
# rubric rows keep the judge identity they would have without this reward type.
RUBRIC_REWARD_TYPE = "rubric"
# reward_type `context`: multi-turn context-use verifier, see rl/rewards/context.py. Enabled only when
# `reward.context` is configured so configs without context rows keep a byte-identical judge identity.
CONTEXT_REWARD_TYPE = score_context.CONTEXT_REWARD_TYPE
RUBRIC_VERSION = 1
RUBRIC_CHECK_TYPES = frozenset(
    {"max_words", "min_words", "exact_words", "starts_with", "ends_with_question", "forbid_words", "no_digits"}
)
# Verbatim copy of eval/scoring/audiomc.py AUDIOMC_OFFICIAL_RUBRIC_PROMPT (the dataset card's prompt).
RUBRIC_JUDGE_PROMPT = """\
Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.
# Conversation History
\u00abconversation_history\u00bb
# Rubric item
\u00abrubric_item\u00bb
# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
\u2022 The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
\u2022 The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item.
# Example 1
For example, if the response is "For tonight\u2019s dinner, think of making a cheese and mushroom pizza" and the rubric item is "Avoids dairy product in the recipes", you should return a json like this:
```json
{
"explanation": "The response includes a dairy product in the recipe, so the criteria was not met.",
"criteria_met": false
}
```
# Final instruction
Return just the json object in markdown format. Do not include any other text in the response."""
_WORD_RE = re.compile(r"[0-9A-Za-z]")
_TRAILING_DECORATION_RE = re.compile(
    r"[\s*_`\"'\)\]\u201d\u2019\u2600-\u27bf\U0001f000-\U0001ffff\ufe0f\u200d]+\Z"
)


def context_enabled(config: Mapping[str, Any]) -> bool:
    return bool((config.get("reward") or {}).get("context"))


def rubric_enabled(config: Mapping[str, Any]) -> bool:
    return bool((config.get("reward") or {}).get("rubric"))


def answer_word_count(text: str) -> int:
    """Count whitespace tokens that contain a letter or digit (markdown bullets and dashes do not count)."""

    return sum(1 for token in str(text or "").split() if _WORD_RE.search(token))


def normalize_requirements(raw: Any) -> list[dict[str, Any]]:
    """Return `[{"text": str, "check": dict | None}, ...]` from strings or dicts; validate check types."""

    if not isinstance(raw, list) or not raw:
        raise ValueError("rubric row needs a non-empty `requirements` list")
    result: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, Mapping) or not str(item.get("text") or "").strip():
            raise ValueError(f"invalid rubric requirement: {item!r}")
        check = item.get("check") or None
        if check is not None and (not isinstance(check, Mapping) or check.get("type") not in RUBRIC_CHECK_TYPES):
            raise ValueError(f"unsupported rubric check: {check!r}")
        result.append({"text": str(item["text"]).strip(), "check": dict(check) if check else None})
    return result


def deterministic_check(check: Mapping[str, Any], answer: str) -> tuple[bool, str]:
    """Evaluate one code-checkable requirement on the final answer; returns (met, explanation)."""

    kind = str(check["type"])
    if kind in {"max_words", "min_words", "exact_words"}:
        count, limit = answer_word_count(answer), int(check["n"])
        met = {"max_words": count <= limit, "min_words": count >= limit, "exact_words": count == limit}[kind]
        return met, f"{count} words ({kind} {limit})"
    if kind == "starts_with":
        want = normalize_match_text(str(check["value"])).split()
        got = normalize_match_text(answer).split()[: len(want)]
        return bool(want) and got == want, f"starts with {' '.join(got)!r}"
    if kind == "ends_with_question":
        stripped = _TRAILING_DECORATION_RE.sub("", str(answer or ""))
        return stripped.endswith("?"), f"ends with {stripped[-12:]!r}"
    if kind == "forbid_words":
        text = normalize_match_text(answer)
        hits = [word for word in check["words"] if _first_position(text, str(word)) is not None]
        return not hits, f"forbidden words present: {hits}" if hits else "no forbidden words"
    if kind == "no_digits":
        digits = re.findall(r"\d+", str(answer or ""))
        return not digits, f"digits present: {digits[:5]}" if digits else "no digits"
    raise ValueError(f"unsupported rubric check: {kind!r}")


def rubric_conversation_history(prompt: Mapping[str, Any], candidate: str) -> str:
    """Render the AudioMC grading transcript: user transcripts, reference history, policy final answer."""

    transcripts = [str(item or "").strip() for item in _row_field(prompt, "user_transcripts", []) or []]
    assistants = [
        str(message.get("content") or "").strip()
        for message in prompt.get("messages") or []
        if message.get("role") == "assistant"
    ]
    if not transcripts or len(transcripts) != len(assistants) + 1 or not all(transcripts):
        raise ValueError(
            f"rubric row needs one transcript per user turn: transcripts={len(transcripts)} "
            f"history_assistant_turns={len(assistants)}"
        )
    parts: list[str] = []
    for index, user_text in enumerate(transcripts):
        parts.append(f"User: {user_text}")
        parts.append(f"Assistant: {assistants[index] if index < len(assistants) else candidate.strip()}")
    return "\n\n".join(parts)


def render_rubric_prompt(history: str, requirement: str) -> str:
    return RUBRIC_JUDGE_PROMPT.replace("\u00abconversation_history\u00bb", history).replace(
        "\u00abrubric_item\u00bb", requirement
    )


def parse_rubric_verdict(text: str) -> tuple[bool, str]:
    """Return (criteria_met, explanation) from the last JSON object carrying a boolean `criteria_met`."""

    decoder = json.JSONDecoder()
    found: tuple[bool, str] | None = None
    raw = str(text or "")
    for candidate_text in (raw, raw.replace("\\'", "'")):
        for index, char in enumerate(candidate_text):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(candidate_text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("criteria_met"), bool):
                found = (value["criteria_met"], str(value.get("explanation") or "").strip())
        if found is not None:
            return found
    raise ValueError(f"judge output has no criteria_met JSON: {raw[-200:]!r}")


def _generate_many(backend: Any, batch: list[list[dict[str, str]]]) -> list[str]:
    many = getattr(backend, "generate_many", None)
    outputs = list(many(batch)) if callable(many) else [backend.generate(messages) for messages in batch]
    if len(outputs) != len(batch):
        raise ValueError(f"judge returned {len(outputs)} outputs for {len(batch)} prompts")
    return outputs


def rubric_reward(
    prompt: Mapping[str, Any], candidate: str, backend: Any, retries: int
) -> dict[str, Any]:
    """Score every requirement (code checks first, then one batched judge call per retry round)."""

    requirements = normalize_requirements(_row_field(prompt, "requirements"))
    results: list[dict[str, Any] | None] = [None] * len(requirements)
    pending: list[int] = []
    for index, requirement in enumerate(requirements):
        if requirement["check"]:
            met, explanation = deterministic_check(requirement["check"], candidate)
            results[index] = {"requirement": requirement["text"], "source": "code", "met": met,
                              "explanation": explanation}
        else:
            pending.append(index)
    history = rubric_conversation_history(prompt, candidate) if pending else ""
    failures: list[str] = []
    attempts = 0
    while pending and attempts < retries:
        attempts += 1
        # The judge decodes at temperature 0, so a retry must change the prompt to change the output.
        suffix = "" if attempts == 1 else "\n\nA previous answer was not valid JSON. Return just the json object."
        batch = [
            [{"role": "user", "content": render_rubric_prompt(history, requirements[index]["text"]) + suffix}]
            for index in pending
        ]
        try:
            outputs = _generate_many(backend, batch)
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
            continue
        still_pending: list[int] = []
        for index, output in zip(pending, outputs):
            try:
                met, explanation = parse_rubric_verdict(output)
            except ValueError as error:
                failures.append(f"requirement {index}: {error}")
                still_pending.append(index)
                continue
            results[index] = {"requirement": requirements[index]["text"], "source": "judge", "met": met,
                              "explanation": explanation[:400], "raw_judge_output": output[-1500:]}
        pending = still_pending
    if pending:
        return {"status": "failed", "attempts": attempts, "failures": failures, "rubric_results": results}
    met_count = sum(bool(result and result["met"]) for result in results)
    return {
        "status": "ok",
        "reward": met_count / len(requirements),
        "met": met_count,
        "total": len(requirements),
        "attempts": attempts,
        "failures": failures,
        "rubric_results": results,
    }


def normalize_match_text(text: str) -> str:
    """Lowercase, NFKC-fold, and reduce text to space-separated alphanumeric tokens."""

    import unicodedata

    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    value = value.replace("\u2019", "'").replace("'", "")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", value).split())


def _first_position(text: str, phrase: str) -> int | None:
    """Whole-word position of a normalized phrase inside normalized text, or None."""

    needle = normalize_match_text(phrase)
    if not needle:
        return None
    index = f" {text} ".find(f" {needle} ")
    return None if index < 0 else index


def match_exact(
    answer: str,
    accepted: list[str],
    forbidden: list[str] | None = None,
    window: int | None = None,
) -> bool:
    """Return whether the answer names an accepted phrase before any forbidden one.

    A normalized full-string match always wins. Otherwise the earliest whole-word mention among
    accepted and forbidden phrases decides, so "red with white text" matches accepted `red` even
    though `white` is forbidden, while "white, not red" does not. With `window`, only the first
    `window` tokens are searched (yes/no polarity must lead the answer).
    """

    text = normalize_match_text(answer)
    if window:
        text = " ".join(text.split()[: int(window)])
    if not text or not accepted:
        return False
    if any(text == normalize_match_text(item) for item in accepted):
        return True
    hits: list[tuple[int, int, bool]] = []
    for item in accepted:
        position = _first_position(text, item)
        if position is not None:
            hits.append((position, -len(normalize_match_text(item)), True))
    for item in forbidden or []:
        position = _first_position(text, item)
        if position is not None:
            hits.append((position, -len(normalize_match_text(item)), False))
    if not hits:
        return False
    if min(hits)[2] and any(not ok for _, _, ok in hits) and _HEDGE_RE.search(text):
        return False
    return min(hits)[2]


def _content_tokens(text: str) -> set[str]:
    return {token for token in normalize_match_text(text).split() if token not in _STOP_WORDS}


def match_option(answer: str, options: list[str], answer_index: int) -> bool:
    """Return whether the answer selects the gold option by letter, text, or token overlap."""

    if not options or not 0 <= answer_index < len(options):
        raise ValueError("option rows need non-empty options and a valid answer_index")
    raw = str(answer or "").strip()
    letter = _OPTION_LETTER_RE.match(raw)
    if letter:
        chosen = (letter.group(1) or letter.group(2)).lower()
        return ord(chosen) - ord("a") == answer_index
    text = normalize_match_text(raw)
    spans = []
    for index, option in enumerate(options):
        position = _first_position(text, option)
        if position is not None:
            spans.append((position, -len(normalize_match_text(option)), index))
    if spans:
        if len({index for _, _, index in spans}) > 1 and _HEDGE_RE.search(text):
            return False
        return min(spans)[2] == answer_index
    answer_tokens = _content_tokens(raw)
    scores = []
    for option in options:
        tokens = _content_tokens(option)
        scores.append(len(tokens & answer_tokens) / len(tokens) if tokens else 0.0)
    best = max(range(len(options)), key=lambda index: scores[index])
    runner_up = max((score for index, score in enumerate(scores) if index != best), default=0.0)
    return best == answer_index and scores[best] >= 0.6 and scores[best] - runner_up >= 0.2


def exact_reward(prompt: Mapping[str, Any], answer: str) -> tuple[float, str]:
    """Score a final answer with the row's exact-match rule; returns (reward, reason)."""

    reward_type = reward_type_of(prompt)
    if SILENT_ANSWER in normalize_match_text(answer):
        return 0.0, "silent answer on an answerable row"
    if reward_type == "option":
        options = [str(item) for item in _row_field(prompt, "options", [])]
        ok = match_option(answer, options, int(_row_field(prompt, "answer_index", -1)))
        return float(ok), f"option {'match' if ok else 'mismatch'}"
    accepted = _row_field(prompt, "accepted_answers") or [_row_field(prompt, "answer", "")]
    accepted = [str(item) for item in accepted if str(item).strip()]
    forbidden = [str(item) for item in _row_field(prompt, "forbidden_answers", []) or []]
    if reward_type == "speaker":
        names = [str(item) for item in _row_field(prompt, "speaker_names", []) or []]
        accepted_norm = {normalize_match_text(item) for item in accepted}
        forbidden = forbidden + [n for n in names if normalize_match_text(n) not in accepted_norm]
    if not accepted:
        raise ValueError(f"{reward_type} row has no accepted answer")
    window = _row_field(prompt, "match_window")
    if window is None and {normalize_match_text(x) for x in accepted + forbidden} <= POLARITY_WORDS:
        window = POLARITY_WINDOW
    ok = match_exact(answer, accepted, forbidden, window)
    return float(ok), f"{reward_type} {'match' if ok else 'mismatch'}"


def length_guard(
    prompt: Mapping[str, Any], answer_words: int, config: Mapping[str, Any]
) -> tuple[float, float | None]:
    """Return (multiplier, threshold) for the short-answer guard.

    The threshold is the row's `min_words` when present, else `ratio` times the reference-length
    proxy (`reference_words` or the word count of `reference`). Answers below it are multiplied by
    `factor`. Disabled unless `reward.length_guard` is configured.
    """

    guard = (config.get("reward") or {}).get("length_guard")
    if not guard or reward_type_of(prompt) in (RUBRIC_REWARD_TYPE, CONTEXT_REWARD_TYPE):
        return 1.0, None
    min_words = _row_field(prompt, "min_words")
    if min_words is not None:
        threshold = float(min_words)
    else:
        reference_words = _row_field(prompt, "reference_words")
        if reference_words is None:
            reference_words = len(str(prompt.get("reference") or "").split())
        threshold = float(guard.get("ratio", 0.6)) * float(reference_words)
        if reward_type_of(prompt) in EXACT_REWARD_TYPES:
            threshold = min(threshold, EXACT_MAX_MIN_WORDS)
    if answer_words < threshold:
        return float(guard.get("factor", 0.5)), threshold
    return 1.0, threshold


def judge_candidate(
    rollout: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the final answer exposed to the judge plus Thinking validity metadata."""

    raw = str(rollout.get("completion_text") or "").strip()
    if not thinking_enabled(config):
        return {
            "candidate": raw,
            "valid_format": bool(raw),
            "verdict": "ok" if raw else "empty",
            "reason": "" if raw else "empty completion",
            "thinking_present": False,
            "thinking_closed": None,
            "reasoning_words": 0,
            "final_answer_words": len(raw.split()),
        }
    parsed = split_thinking_completion(raw)
    require_closed = bool(
        config.get("rollout", {}).get("require_closed_thinking", True)
    )
    present = bool(parsed["thinking_present"])
    closed = bool(parsed["thinking_closed"])
    raw_final_answer = str(parsed["final_answer"] or "").strip()
    final_answer = extract_answer_utterance(raw_final_answer)
    if require_closed and not present:
        valid_format, verdict, reason = False, "malformed", "missing <think> block"
    elif require_closed and not closed:
        valid_format, verdict, reason = False, "malformed", "unclosed <think> block"
    elif not final_answer:
        valid_format, verdict, reason = False, "empty", "empty final answer"
    else:
        valid_format, verdict, reason = True, "ok", ""
    return {
        "candidate": final_answer,
        "valid_format": valid_format,
        "verdict": verdict,
        "reason": reason,
        "thinking_present": present,
        "thinking_closed": closed,
        "reasoning_words": len(str(parsed["reasoning"] or "").split()),
        "final_answer_words": len(final_answer.split()),
        "model_final_answer": raw_final_answer,
    }


def build_judge_messages(
    rollout: Mapping[str, Any], candidate_text: str | None = None
) -> list[dict[str, str]]:
    prompt = rollout["prompt"]
    sample_type = str(rollout["sample_type"])
    candidate = (
        str(rollout.get("completion_text") or "")
        if candidate_text is None
        else str(candidate_text)
    )
    reference = str(prompt.get("reference") or "")
    question = str(prompt.get("question") or "")
    if sample_type == "reactive":
        rubric = REACTIVE_RUBRIC
    elif sample_type == "proactive":
        rubric = PROACTIVE_RUBRIC
    else:
        raise ValueError(f"unsupported sample_type: {sample_type}")
    user = "\n".join(
        [
            f"Task type: {sample_type}",
            f"Rubric: {rubric}",
            f"Question/context: {question}",
            f"Reference utterance: {reference}",
            f"Candidate utterance: {candidate}",
        ]
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def judge_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    judge = config["judge"]
    identity = {
        "schema": "batch_grpo_judge_identity_v1",
        "version": str(judge["version"]),
        "model": fingerprint_checkpoint(judge["model_path"]),
        "backend": str(judge.get("backend", "vllm")),
        "prompt_template_sha256": hashlib.sha256(
            "\n".join(
                [JUDGE_SYSTEM_PROMPT, REACTIVE_RUBRIC, PROACTIVE_RUBRIC]
            ).encode("utf-8")
        ).hexdigest(),
        "temperature": float(judge.get("temperature", 0.0)),
        "max_tokens": int(judge.get("max_tokens", 256)),
        "reasoning_effort": str(judge.get("reasoning_effort", "low")),
        "max_model_len": int(judge.get("max_model_len", 8192)),
        "retries": int(judge.get("retries", 3)),
        "trust_remote_code": bool(judge.get("trust_remote_code", False)),
    }
    reward_cfg = config.get("reward") or {}
    if reward_cfg:
        identity["reward_rules"] = {
            "exact_match_version": EXACT_MATCH_VERSION,
            "exact_types": sorted(EXACT_REWARD_TYPES),
            "length_guard": reward_cfg.get("length_guard"),
        }
    if rubric_enabled(config):
        identity["rubric_rules"] = {
            "version": RUBRIC_VERSION,
            "prompt_sha256": hashlib.sha256(RUBRIC_JUDGE_PROMPT.encode("utf-8")).hexdigest(),
            "judge_role": "user",
            "retry_suffix": True,
            "check_types": sorted(RUBRIC_CHECK_TYPES),
            "length_guard": "off",
            "config": reward_cfg.get("rubric"),
        }
    if context_enabled(config):
        identity["context_rules"] = {
            "version": score_context.CONTEXT_VERSION,
            "prompt_sha256": hashlib.sha256(score_context.CONTEXT_JUDGE_SYSTEM.encode("utf-8")).hexdigest(),
            "prefilter": score_context._STRONG_CUES.pattern + "|" + score_context._LEADING_CONNECTOR.pattern,
            "length_guard": "off",
            "config": reward_cfg.get("context"),
        }
    if thinking_enabled(config):
        identity["candidate_extraction"] = {
            "mode": "qwen_thinking_final_answer_only",
            "require_closed_thinking": bool(
                config.get("rollout", {}).get("require_closed_thinking", True)
            ),
        }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def _rollout_fingerprint(rollout: Mapping[str, Any]) -> str:
    body = {key: value for key, value in rollout.items() if key != "rollout_fingerprint"}
    actual = record_fingerprint(body)
    recorded = rollout.get("rollout_fingerprint")
    if recorded and recorded != actual:
        raise ValueError(
            f"rollout fingerprint mismatch for {rollout.get('prompt_id')}/"
            f"{rollout.get('candidate_id')}"
        )
    return actual


def reward_cache_key(rollout: Mapping[str, Any], identity: Mapping[str, Any]) -> str:
    return sha256_json(
        {
            "rollout_fingerprint": _rollout_fingerprint(rollout),
            "judge_fingerprint": identity["fingerprint"],
        }
    )


def score_one(
    rollout: Mapping[str, Any],
    backend: JudgeBackend,
    identity: Mapping[str, Any],
    retries: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one candidate, retrying failed calls/parses without heuristic fallback."""

    candidate_info = judge_candidate(rollout, config)
    candidate = str(candidate_info["candidate"] or "").strip()
    prompt = rollout.get("prompt") or {}
    reward_type = reward_type_of(prompt)
    multiplier, length_threshold = length_guard(
        prompt, int(candidate_info["final_answer_words"]), config
    )
    cache_key = reward_cache_key(rollout, identity)
    base = {
        "schema": REWARD_SCHEMA,
        "prompt_id": rollout["prompt_id"],
        "candidate_id": int(rollout["candidate_id"]),
        "sample_type": rollout["sample_type"],
        "policy_fingerprint": rollout["policy_fingerprint"],
        "rollout_fingerprint": _rollout_fingerprint(rollout),
        "judge_fingerprint": identity["fingerprint"],
        "judge_identity": identity,
        "cache_key": cache_key,
        "judge_candidate_text": candidate,
        "model_final_answer_text": candidate_info.get("model_final_answer", candidate),
        "thinking_present": candidate_info["thinking_present"],
        "thinking_closed": candidate_info["thinking_closed"],
        "reasoning_words": candidate_info["reasoning_words"],
        "final_answer_words": candidate_info["final_answer_words"],
        "reward_type": reward_type,
        "length_threshold": length_threshold,
        "length_multiplier": multiplier,
    }
    if not candidate_info["valid_format"]:
        return {
            **base,
            "status": "ok",
            "reward": 0.0,
            "score_100": 0.0,
            "valid": False,
            "verdict": candidate_info["verdict"],
            "reason": candidate_info["reason"],
            "attempts": 0,
            "raw_judge_output": "",
        }

    if reward_type == RUBRIC_REWARD_TYPE:
        if not rubric_enabled(config):
            raise ValueError(
                "rubric rows need `reward.rubric` in the config so the judge fingerprint covers the rubric rules"
            )
        result = rubric_reward(prompt, candidate, backend, retries)
        if result["status"] != "ok":
            return {**base, "status": "failed", "reward": None, "attempts": result["attempts"],
                    "failures": result["failures"], "rubric_results": result["rubric_results"],
                    "raw_judge_output": ""}
        return {
            **base,
            "status": "ok",
            "raw_reward": result["reward"],
            "reward": result["reward"],
            "score_100": result["reward"] * 100.0,
            "valid": True,
            "verdict": "ok" if result["met"] == result["total"] else "incorrect",
            "reason": f"{result['met']}/{result['total']} requirements met",
            "attempts": result["attempts"],
            "rubric_results": result["rubric_results"],
            "raw_judge_output": "",
        }

    if reward_type == CONTEXT_REWARD_TYPE:
        if not context_enabled(config):
            raise ValueError(
                "context rows need `reward.context` in the config so the judge fingerprint covers the verifier"
            )
        result = score_context.context_reward(prompt, candidate, backend, retries)
        if result["status"] != "ok":
            return {**base, "status": "failed", "reward": None, "attempts": result["attempts"],
                    "failures": result["failures"], "raw_judge_output": ""}
        verdict = result["verdict"]
        return {
            **base,
            "status": "ok",
            "raw_reward": result["reward"],
            "reward": result["reward"],
            "score_100": result["reward"] * 100.0,
            "valid": True,
            "verdict": "incorrect" if score_context.is_flagged(verdict) else "ok",
            "reason": verdict.get("reason", ""),
            "attempts": verdict.get("attempts", 0),
            "context_verdict": verdict,
            "raw_judge_output": "",
        }

    if reward_type in EXACT_REWARD_TYPES:
        raw_reward, reason = exact_reward(prompt, candidate)
        return {
            **base,
            "status": "ok",
            "raw_reward": raw_reward,
            "reward": raw_reward * multiplier,
            "score_100": raw_reward * multiplier * 100.0,
            "valid": True,
            "verdict": "ok" if raw_reward else "incorrect",
            "reason": reason,
            "attempts": 0,
            "raw_judge_output": "",
        }

    messages = build_judge_messages(rollout, candidate)
    failures: list[str] = []
    raw = ""
    for attempt in range(1, retries + 1):
        try:
            retry_messages = list(messages)
            if failures:
                retry_messages = [dict(message) for message in messages]
                retry_messages[-1]["content"] += (
                    "\nReturn only the required JSON object; a previous attempt was invalid."
                )
            raw = backend.generate(retry_messages)
            parsed = parse_judge_score(raw)
            parsed["raw_reward"] = parsed["reward"]
            parsed["reward"] = parsed["reward"] * multiplier
            parsed["score_100"] = parsed["score_100"] * multiplier
            return {
                **base,
                "status": "ok",
                **{key: value for key, value in parsed.items() if key != "parsed"},
                "attempts": attempt,
                "raw_judge_output": raw,
            }
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
            logger.warning(
                "judge failure prompt=%s candidate=%s attempt=%d/%d: %s",
                rollout.get("prompt_id"),
                rollout.get("candidate_id"),
                attempt,
                retries,
                failures[-1],
            )
    return {
        **base,
        "status": "failed",
        "reward": None,
        "attempts": retries,
        "failures": failures,
        "raw_judge_output": raw,
    }


def _iter_complete_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Read only newline-terminated records while another process may be appending."""

    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _assigned(record: Mapping[str, Any], replica_index: int, replicas: int) -> bool:
    key = f"{record['prompt_id']}:{record['candidate_id']}"
    bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % replicas
    return bucket == replica_index


def load_reward_cache(
    path: Path, expected_judge_fingerprint: str
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for record in _iter_complete_jsonl(path):
        if record.get("judge_fingerprint") != expected_judge_fingerprint:
            raise ValueError(f"stale judge cache in {path}")
        key = str(record["cache_key"])
        if key in cache:
            raise ValueError(f"duplicate reward cache key in {path}: {key}")
        cache[key] = record
    return cache


def _rollout_files(args: argparse.Namespace) -> list[Path]:
    if args.rollout:
        return sorted(args.rollout)
    return sorted(
        path
        for path in args.rollout_dir.glob("shard-*.jsonl")
        if not path.name.endswith(".errors.jsonl")
    )


def _rollouts_complete(args: argparse.Namespace) -> bool:
    if not args.watch:
        return True
    done_files = list(args.rollout_dir.glob("shard-*.done.json"))
    if len(done_files) < args.expected_rollout_shards:
        return False
    return all(json.loads(path.read_text()).get("complete") for path in done_files)


def _expected_rollout_records(args: argparse.Namespace) -> int | None:
    """Return the manifest-backed record count once every watched shard is complete."""

    if not args.watch:
        return None
    done_files = sorted(args.rollout_dir.glob("shard-*.done.json"))
    if len(done_files) != args.expected_rollout_shards:
        return None
    manifests = [json.loads(path.read_text()) for path in done_files]
    if not all(manifest.get("complete") for manifest in manifests):
        return None
    return sum(int(manifest["completed_candidates"]) for manifest in manifests)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.replicas <= 0 or not 0 <= args.replica_index < args.replicas:
        raise ValueError("invalid replica index/count")
    config = load_yaml(args.config)
    identity = judge_identity(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    repair_incomplete_jsonl_tail(args.output)
    cache = load_reward_cache(args.output, str(identity["fingerprint"]))
    logger.info(
        "judge replica=%d/%d cached=%d judge=%s",
        args.replica_index,
        args.replicas,
        len(cache),
        identity["fingerprint"],
    )
    if args.dry_run:
        return {"cached": len(cache), "judge_fingerprint": identity["fingerprint"]}
    backend = load_judge(config)
    retries = int(config["judge"].get("retries", 3))
    poll_seconds = float(config["judge"].get("poll_seconds", 5))
    wrote = 0
    policy_fingerprints: set[str] = set()
    seen_rollout_records = 0
    expected_rollout_records: int | None = None
    with args.output.open("a", encoding="utf-8") as writer:
        while True:
            pending: list[dict[str, Any]] = []
            seen_rollout_keys: set[tuple[str, int]] = set()
            for path in _rollout_files(args):
                for rollout in _iter_complete_jsonl(path):
                    key = (str(rollout["prompt_id"]), int(rollout["candidate_id"]))
                    if key in seen_rollout_keys:
                        raise ValueError(f"duplicate rollout candidate across shards: {key}")
                    seen_rollout_keys.add(key)
                    policy_fingerprints.add(str(rollout["policy_fingerprint"]))
                    if not _assigned(rollout, args.replica_index, args.replicas):
                        continue
                    cache_key = reward_cache_key(rollout, identity)
                    if cache_key not in cache:
                        pending.append(rollout)
            seen_rollout_records = len(seen_rollout_keys)
            expected_rollout_records = _expected_rollout_records(args)
            if (
                expected_rollout_records is not None
                and seen_rollout_records > expected_rollout_records
            ):
                raise ValueError(
                    "rollout files contain more records than their completed manifests: "
                    f"seen={seen_rollout_records} expected={expected_rollout_records}"
                )
            if len(policy_fingerprints) > 1:
                raise ValueError(
                    f"rollout directory mixes policy fingerprints: {policy_fingerprints}"
                )
            for rollout in pending:
                reward = score_one(rollout, backend, identity, retries, config)
                append_jsonl(writer, reward)
                cache[str(reward["cache_key"])] = reward
                wrote += 1
            if pending:
                logger.info(
                    "judge replica=%d scored=%d total_cached=%d",
                    args.replica_index,
                    len(pending),
                    len(cache),
                )
            if _rollouts_complete(args) and not pending:
                # On a distributed filesystem, a done marker can become visible just before
                # the final data-page update.  Trust the shard manifest counts rather than a
                # single empty scan so no rollout candidate is silently omitted.
                if (
                    expected_rollout_records is None
                    or seen_rollout_records == expected_rollout_records
                ):
                    break
                logger.info(
                    "waiting for rollout visibility: seen=%d expected=%d",
                    seen_rollout_records,
                    expected_rollout_records,
                )
            if not args.watch:
                break
            time.sleep(min(60.0, max(0.1, poll_seconds)))

    manifest = {
        "schema": "batch_grpo_reward_shard_v1",
        "replica_index": args.replica_index,
        "replicas": args.replicas,
        "cached_records": len(cache),
        "written_this_run": wrote,
        "judge_fingerprint": identity["fingerprint"],
        "policy_fingerprint": next(iter(policy_fingerprints), None),
        "seen_rollout_records": seen_rollout_records,
        "expected_rollout_records": expected_rollout_records,
        "complete": _rollouts_complete(args)
        and (
            expected_rollout_records is None
            or seen_rollout_records == expected_rollout_records
        ),
    }
    if thinking_enabled(config):
        completed_rewards = [
            record for record in cache.values() if record.get("status") == "ok"
        ]
        manifest["thinking"] = {
            "scored": len(completed_rewards),
            "present": sum(
                bool(record.get("thinking_present")) for record in completed_rewards
            ),
            "closed": sum(
                bool(record.get("thinking_closed")) for record in completed_rewards
            ),
            "format_zero_rewards": sum(
                record.get("verdict") in {"empty", "malformed"}
                for record in completed_rewards
            ),
        }
    atomic_write_json(args.done, manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--rollout", type=Path, action="append")
    source.add_argument("--rollout-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--done", type=Path, required=True)
    parser.add_argument("--replica-index", type=int, default=0)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--expected-rollout-shards", type=int, default=1)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    manifest = run(build_arg_parser().parse_args())
    logger.info("judge result: %s", canonical_json(manifest))


if __name__ == "__main__":
    main()
