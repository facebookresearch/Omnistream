#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score AudioMC predictions with the rubric grader: the dataset card's per-rubric prompt."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import dataclasses
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

from eval.benchmarks.common import iter_jsonl, STREAM_SCHEMA

AUDIOMC_DATASET_CARD_URL = "https://huggingface.co/datasets/ScaleAI/audiomc"
AUDIOMC_OFFICIAL_JUDGE_MODEL = "openai/o4-mini"
AUDIOMC_SCORER_SCHEMA = "audiomc_rubric_score_v1"

# This is the dataset card's system prompt verbatim. Unicode escapes keep the source file ASCII.
AUDIOMC_OFFICIAL_RUBRIC_PROMPT = """\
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

AUDIOMC_PROMPT_SHA256 = hashlib.sha256(
    AUDIOMC_OFFICIAL_RUBRIC_PROMPT.encode("utf-8")
).hexdigest()

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RubricVerdict:
    """Represent one parsed AudioMC rubric judgment."""

    criteria_met: bool
    explanation: str
    raw_response: str


class RubricJudge(Protocol):
    """Describe the judge interface used by the cached scorer."""

    model: str
    base_url: str

    def score(self, prompt: str) -> RubricVerdict:
        """Return one parsed rubric verdict for `prompt`."""


class OpenAICompatibleRubricJudge:
    """Call a chat-completions endpoint with the official AudioMC system prompt."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout_s: float = 180.0,
        max_output_tokens: int = 4096,
        max_tokens_field: str = "max_completion_tokens",
        temperature: float | None = None,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        retries: int = 2,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if retries < 0:
            raise ValueError("retries must be non-negative")
        if max_tokens_field not in {"max_completion_tokens", "max_tokens", "none"}:
            raise ValueError(f"unsupported max_tokens_field {max_tokens_field!r}")
        if temperature is not None and not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if reasoning_effort not in {None, "low", "medium", "high"}:
            raise ValueError("reasoning_effort must be low, medium, high, or unset")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens
        self.max_tokens_field = max_tokens_field
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.retries = retries

    @property
    def endpoint_url(self) -> str:
        """Return the configured chat-completions URL."""
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _request(self, prompt: str, reasoning_effort: str | None = None) -> str:
        """Submit one OpenAI-compatible chat-completions request."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": prompt}],
        }
        if self.max_tokens_field != "none":
            payload[self.max_tokens_field] = self.max_output_tokens
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if reasoning_effort or self.reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort or self.reasoning_effort
        request = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"judge returned HTTP {error.code}: {body[:500]}"
            ) from error
        parsed = json.loads(body)
        try:
            message = parsed["choices"][0]["message"]
            content = message.get("content") or message.get("reasoning_content")
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(
                f"judge response has no message content: {body[:500]}"
            ) from error
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                str(item.get("text") or "")
                for item in content
                if isinstance(item, dict)
            ]
            if any(text_parts):
                return "".join(text_parts)
        raise ValueError(f"unsupported judge message content: {content!r}")

    def score(self, prompt: str) -> RubricVerdict:
        """Return one parsed verdict, retrying transient or malformed responses."""
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                raw_response = self._request(prompt)
                return parse_rubric_verdict(raw_response)
            except Exception as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 8))
        # gpt-oss at effort=high can loop in reasoning until the context fills (finish=length, empty
        # content), identically at temperature 0. One medium-effort attempt rescues those rubrics only;
        # the verdict is tagged so the fallback stays visible in judge_b_per_rubric.jsonl.
        if self.reasoning_effort == "high" and "unsupported judge message content" in str(last_error):
            try:
                verdict = parse_rubric_verdict(self._request(prompt, reasoning_effort="medium"))
                return dataclasses.replace(
                    verdict, explanation=f"[effort=medium fallback] {verdict.explanation}"
                )
            except Exception as error:
                last_error = error
        raise RuntimeError(
            f"judge failed after {self.retries + 1} attempts: {last_error}"
        ) from last_error


@dataclass(frozen=True)
class _RubricRequest:
    cache_key: str
    conversation_id: str
    axis: str
    generated_model: str
    rubric_index: int
    rubric: str
    conversation_history: str
    prompt: str
    prompt_sha256: str


def parse_rubric_verdict(text: str) -> RubricVerdict:
    """Parse the JSON object requested by the official rubric prompt."""
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            stripped = stripped[first_newline + 1 :]
        if stripped.rstrip().endswith("```"):
            stripped = stripped.rstrip()[:-3].rstrip()
    start = stripped.find("{")
    if start < 0:
        raise ValueError(f"judge response contains no JSON object: {text[:200]!r}")
    try:
        value, _ = json.JSONDecoder().raw_decode(stripped[start:])
    except json.JSONDecodeError as error:
        # Some otherwise-valid model outputs escape apostrophes as `\'`. JSON never
        # assigns meaning to that escape, so removing only this backslash is unambiguous.
        repaired = stripped[start:].replace("\\'", "'")
        try:
            value, _ = json.JSONDecoder().raw_decode(repaired)
        except json.JSONDecodeError:
            raise ValueError(
                f"judge response is not valid JSON: {text[:200]!r}"
            ) from error
    if not isinstance(value, dict):
        raise ValueError("judge response must be a JSON object")
    criteria_met = value.get("criteria_met")
    explanation = value.get("explanation")
    if not isinstance(criteria_met, bool):
        raise ValueError("judge response criteria_met must be a boolean")
    if not isinstance(explanation, str):
        raise ValueError("judge response explanation must be a string")
    return RubricVerdict(criteria_met, explanation, text)


def build_grading_conversation_history(prediction: dict[str, Any]) -> str:
    """Build AudioMC grading history exactly as specified on the dataset card."""
    conversation_id = str(prediction.get("conversation_id") or "<unknown>")
    user_turns = prediction.get("user_transcripts")
    assistant_turns = prediction.get("gold_assistant_transcripts")
    answers = prediction.get("answers")
    if not isinstance(user_turns, list) or not user_turns:
        raise ValueError(f"{conversation_id} has no user_transcripts")
    if not isinstance(assistant_turns, list):
        raise ValueError(f"{conversation_id} has no gold_assistant_transcripts")
    if not isinstance(answers, list) or len(answers) != 1:
        raise ValueError(f"{conversation_id} must contain exactly one final answer")

    history_parts: list[str] = []
    last_turn = len(user_turns) - 1
    for turn_index, user_value in enumerate(user_turns):
        user_text = str(user_value or "").strip()
        if not user_text:
            raise ValueError(f"{conversation_id} user turn {turn_index + 1} is empty")
        history_parts.append(f"User: {user_text}")
        if turn_index < last_turn:
            if turn_index >= len(assistant_turns):
                raise ValueError(
                    f"{conversation_id} assistant turn {turn_index + 1} is missing"
                )
            assistant_text = str(assistant_turns[turn_index] or "").strip()
            if assistant_text:
                history_parts.append(f"Assistant: {assistant_text}")
        else:
            history_parts.append(f"Assistant: {str(answers[0] or '').strip()}")
    return "\n\n".join(history_parts)


def render_official_rubric_prompt(conversation_history: str, rubric: str) -> str:
    """Insert one conversation and rubric into the official dataset-card prompt."""
    return AUDIOMC_OFFICIAL_RUBRIC_PROMPT.replace(
        "\u00abconversation_history\u00bb", conversation_history
    ).replace("\u00abrubric_item\u00bb", rubric)


def _sha256(value: str) -> str:
    """Return a hexadecimal SHA-256 digest for `value`."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _cache_key(
    conversation_id: str,
    rubric_index: int,
    prompt_sha256: str,
    judge: RubricJudge,
) -> str:
    """Return the serving-replica-independent key for one judge request."""
    return _canonical_cache_key(
        conversation_id,
        rubric_index,
        prompt_sha256,
        judge.model,
        _judge_sampling(judge),
    )


def _canonical_cache_key(
    conversation_id: str,
    rubric_index: int,
    prompt_sha256: str,
    judge_model: str,
    judge_sampling: dict[str, Any],
) -> str:
    """Hash only request properties that can affect the judge response."""
    identity = {
        "schema": AUDIOMC_SCORER_SCHEMA,
        "template_sha256": AUDIOMC_PROMPT_SHA256,
        "conversation_id": conversation_id,
        "rubric_index": rubric_index,
        "prompt_sha256": prompt_sha256,
        "judge_model": judge_model,
        "judge_sampling": judge_sampling,
    }
    return _sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")))


def _judge_sampling(judge: RubricJudge) -> dict[str, Any]:
    """Return response-affecting judge parameters for cache and result provenance."""
    return {
        "temperature": getattr(judge, "temperature", None),
        "top_p": getattr(judge, "top_p", None),
        "max_output_tokens": getattr(judge, "max_output_tokens", None),
        "max_tokens_field": getattr(judge, "max_tokens_field", None),
        "reasoning_effort": getattr(judge, "reasoning_effort", None),
    }


def _build_requests(
    predictions: Iterable[dict[str, Any]],
    judge: RubricJudge,
) -> list[_RubricRequest]:
    """Validate prediction rows and expand them into per-rubric requests."""
    requests: list[_RubricRequest] = []
    seen_conversations: set[str] = set()
    for row_index, prediction in enumerate(predictions):
        if prediction.get("schema") != STREAM_SCHEMA:
            raise ValueError(f"row {row_index} does not use {STREAM_SCHEMA}")
        if prediction.get("benchmark") != "audiomc":
            raise ValueError(f"row {row_index} is not an AudioMC prediction")
        conversation_id = str(prediction.get("conversation_id") or "").strip()
        if not conversation_id:
            raise ValueError(f"row {row_index} has no conversation_id")
        if conversation_id in seen_conversations:
            raise ValueError(f"duplicate AudioMC conversation_id {conversation_id}")
        seen_conversations.add(conversation_id)
        rubrics = prediction.get("rubrics")
        if not isinstance(rubrics, list) or not rubrics:
            raise ValueError(f"{conversation_id} has no rubrics")
        if not all(isinstance(rubric, str) and rubric.strip() for rubric in rubrics):
            raise ValueError(f"{conversation_id} has an invalid rubric")

        conversation_history = build_grading_conversation_history(prediction)
        axis = str(prediction.get("axis") or prediction.get("task") or "unknown")
        generated_model = str(prediction.get("model") or "unknown")
        for rubric_index, rubric_value in enumerate(rubrics):
            rubric = rubric_value.strip()
            prompt = render_official_rubric_prompt(conversation_history, rubric)
            prompt_sha256 = _sha256(prompt)
            requests.append(
                _RubricRequest(
                    cache_key=_cache_key(
                        conversation_id, rubric_index, prompt_sha256, judge
                    ),
                    conversation_id=conversation_id,
                    axis=axis,
                    generated_model=generated_model,
                    rubric_index=rubric_index,
                    rubric=rubric,
                    conversation_history=conversation_history,
                    prompt=prompt,
                    prompt_sha256=prompt_sha256,
                )
            )
    if not requests:
        raise ValueError("prediction file contains no AudioMC rubrics")
    return requests


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Load cache rows; rows written under an endpoint-specific key are also indexed by the canonical key."""
    if not path.exists():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(iter_jsonl(path), start=1):
        cache_key = str(row.get("cache_key") or "")
        if not cache_key:
            raise ValueError(f"{path}:{line_number} has no cache_key")
        latest[cache_key] = row
        sampling = row.get("judge_sampling")
        if not isinstance(sampling, dict):
            continue
        canonical_key = _canonical_cache_key(
            str(row.get("conversation_id") or ""),
            int(row.get("rubric_index", -1)),
            str(row.get("prompt_sha256") or ""),
            str(row.get("judge_model") or ""),
            sampling,
        )
        existing = latest.get(canonical_key)
        if (
            existing is None
            or existing.get("status") != "ok"
            or row.get("status") == "ok"
        ):
            latest[canonical_key] = row
    return latest


def _judge_request(judge: RubricJudge, request: _RubricRequest) -> dict[str, Any]:
    """Judge one request and return a cache row for success or failure."""
    common = {
        "schema": AUDIOMC_SCORER_SCHEMA,
        "cache_key": request.cache_key,
        "conversation_id": request.conversation_id,
        "axis": request.axis,
        "generated_model": request.generated_model,
        "rubric_index": request.rubric_index,
        "rubric": request.rubric,
        "conversation_history": request.conversation_history,
        "prompt_sha256": request.prompt_sha256,
        "prompt_template_sha256": AUDIOMC_PROMPT_SHA256,
        "judge_model": judge.model,
        "judge_base_url": judge.base_url,
        "judge_sampling": _judge_sampling(judge),
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        verdict = judge.score(request.prompt)
    except Exception as error:
        return {
            **common,
            "status": "error",
            "criteria_met": None,
            "explanation": "",
            "raw_response": "",
            "error": f"{type(error).__name__}: {error}",
        }
    return {
        **common,
        "status": "ok",
        "criteria_met": verdict.criteria_met,
        "explanation": verdict.explanation,
        "raw_response": verdict.raw_response,
        "error": "",
    }


def _rubric_metrics(
    requests: list[_RubricRequest],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate explicit pass and coverage metrics for a request subset."""
    judged = [
        results[request.cache_key]
        for request in requests
        if results.get(request.cache_key, {}).get("status") == "ok"
    ]
    passed = sum(result.get("criteria_met") is True for result in judged)
    expected = len(requests)
    conversations = {request.conversation_id for request in requests}
    judged_per_conversation: Counter[str] = Counter()
    expected_per_conversation: Counter[str] = Counter()
    for request in requests:
        expected_per_conversation[request.conversation_id] += 1
        if results.get(request.cache_key, {}).get("status") == "ok":
            judged_per_conversation[request.conversation_id] += 1
    fully_judged = sum(
        judged_per_conversation[key] == expected_per_conversation[key]
        for key in conversations
    )
    return {
        "expected_rubrics": expected,
        "judged_rubrics": len(judged),
        "passed_rubrics": passed,
        "judge_coverage": len(judged) / expected if expected else 0.0,
        "rubric_pass_rate_among_judged": passed / len(judged) if judged else None,
        "observed_pass_fraction_of_expected": passed / expected if expected else 0.0,
        "expected_conversations": len(conversations),
        "fully_judged_conversations": fully_judged,
        "conversation_judge_coverage": (
            fully_judged / len(conversations) if conversations else 0.0
        ),
    }


def _aggregate(
    requests: list[_RubricRequest],
    results: dict[str, dict[str, Any]],
    judge: RubricJudge,
) -> dict[str, Any]:
    """Build the AudioMC summary without inventing APR or ARS aliases."""
    by_axis: dict[str, list[_RubricRequest]] = defaultdict(list)
    for request in requests:
        by_axis[request.axis].append(request)
    overall = _rubric_metrics(requests, results)
    failed_keys = [
        request.cache_key
        for request in requests
        if results.get(request.cache_key, {}).get("status") != "ok"
    ]
    return {
        "schema": AUDIOMC_SCORER_SCHEMA,
        "benchmark": "audiomc",
        "metric_namespace": "audiomc_rubric_pass",
        "status": "complete" if not failed_keys else "incomplete",
        "dataset_card": AUDIOMC_DATASET_CARD_URL,
        "judge": {
            "model": judge.model,
            "base_url": judge.base_url,
            "sampling": _judge_sampling(judge),
            "matches_dataset_card_model": judge.model
            in {AUDIOMC_OFFICIAL_JUDGE_MODEL, "o4-mini"},
        },
        "prompt": {
            "source": "AudioMC dataset card system prompt",
            "template_sha256": AUDIOMC_PROMPT_SHA256,
            "verbatim": True,
        },
        "evaluated_models": sorted({request.generated_model for request in requests}),
        "overall": overall,
        "by_axis": {
            axis: _rubric_metrics(axis_requests, results)
            for axis, axis_requests in sorted(by_axis.items())
        },
        "failed_judgments": len(failed_keys),
        "failed_cache_keys": failed_keys,
        "metric_note": (
            "The dataset card defines per-rubric criteria_met judgments but does not "
            "define APR or ARS aggregation names. This scorer therefore reports "
            "explicit rubric pass and judge coverage metrics only."
        ),
    }


def score_audiomc_predictions(
    predictions_path: Path,
    cache_path: Path,
    judge: RubricJudge,
    workers: int = 8,
) -> dict[str, Any]:
    """Score AudioMC predictions, resuming successful per-rubric cache entries."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    requests = _build_requests(iter_jsonl(predictions_path), judge)
    results = _load_cache(cache_path)
    pending = [
        request
        for request in requests
        if results.get(request.cache_key, {}).get("status") != "ok"
    ]
    logger.info(
        "AudioMC rubrics total=%d cached=%d pending=%d",
        len(requests),
        len(requests) - len(pending),
        len(pending),
    )

    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as cache_file:
            if workers == 1:
                completed_rows = (_judge_request(judge, request) for request in pending)
                for completed, row in enumerate(completed_rows, start=1):
                    cache_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    cache_file.flush()
                    results[str(row["cache_key"])] = row
                    logger.info("scored %d/%d pending rubrics", completed, len(pending))
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers
                ) as executor:
                    futures = {
                        executor.submit(_judge_request, judge, request): request
                        for request in pending
                    }
                    for completed, future in enumerate(
                        concurrent.futures.as_completed(futures), start=1
                    ):
                        row = future.result()
                        cache_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        cache_file.flush()
                        results[str(row["cache_key"])] = row
                        logger.info(
                            "scored %d/%d pending rubrics", completed, len(pending)
                        )
    return _aggregate(requests, results, judge)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the AudioMC rubric scorer command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache_jsonl", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", default=AUDIOMC_OFFICIAL_JUDGE_MODEL)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout_s", type=float, default=180.0)
    parser.add_argument("--max_output_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top_p", type=float)
    parser.add_argument(
        "--reasoning_effort",
        choices=("low", "medium", "high"),
        help="Optional reasoning effort (the evaluation uses high).",
    )
    parser.add_argument(
        "--max_tokens_field",
        choices=("max_completion_tokens", "max_tokens", "none"),
        default="max_completion_tokens",
    )
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="Write partial metrics and exit successfully when grader calls fail.",
    )
    return parser


def main() -> None:
    """Run cached AudioMC rubric scoring."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    api_key = os.environ.get(args.api_key_env, "EMPTY")
    judge = OpenAICompatibleRubricJudge(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        timeout_s=args.timeout_s,
        max_output_tokens=args.max_output_tokens,
        max_tokens_field=args.max_tokens_field,
        temperature=args.temperature,
        top_p=args.top_p,
        reasoning_effort=args.reasoning_effort,
        retries=args.retries,
    )
    summary = score_audiomc_predictions(
        args.predictions, args.cache_jsonl, judge, workers=args.workers
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", args.out_json)
    if summary["status"] != "complete" and not args.allow_incomplete:
        raise RuntimeError(
            f"AudioMC grader coverage is incomplete; inspect {args.cache_jsonl}"
        )


if __name__ == "__main__":
    main()
