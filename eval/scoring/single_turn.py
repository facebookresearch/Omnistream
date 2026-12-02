#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score QIVD / OmniStream-Bench single-turn campaign predictions with Grader A.

Grader A (`eval.grader.grade_answer`, imported by the harness) is pointed at the scoring job's gpt-oss-20b
server: a declining prediction is correct only when the reference also declines, a yes/no answer with the
reference's polarity is correct unless the grader finds a contradiction, and everything else gets an LLM
correctness verdict. Verdicts that come back as `judge-error` / `polarity-match` (grader unavailable or
truncated) are repaired with a verdict-only request. Every verdict is cached per row; the score is the
accuracy over all rows and is reported only at full coverage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import logging
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval import harness as audioq


SCHEMA = "audioq_judge_a_score/v1"
logger = logging.getLogger(__name__)
TRANSIENT_ANSWER_RULES = {"judge-error", "polarity-match"}


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _judge_identity(judge: audioq.Judge) -> dict[str, Any]:
    implementation = getattr(audioq, "_answer_grade_one", None)
    path_value = inspect.getsourcefile(implementation) if implementation is not None else ""
    path = Path(path_value) if path_value else None
    return {
        "grader": judge.grader,
        "implementation": str(path) if path else "",
        "implementation_sha256": (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if path is not None and path.is_file()
            else None
        ),
        "model": os.environ.get("GPTOSS_MODEL"),
        "max_tokens": os.environ.get("GPTOSS_MAX_TOKENS"),
    }


def _request_key(row: dict[str, Any], judge_identity: dict[str, Any]) -> str:
    identity = {
        "schema": SCHEMA,
        "campaign_index": row.get("campaign_index"),
        "question": row.get("question"),
        "reference": row.get("ref"),
        "answer": row.get("answer"),
        "judge": judge_identity,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _configure_answer_grader(endpoint: dict[str, Any] | None) -> None:
    """Point the imported canonical grader at this scoring job's server."""
    grade_one = getattr(audioq, "_answer_grade_one", None)
    if not callable(grade_one) or not endpoint:
        return
    globals_dict = getattr(grade_one, "__globals__", {})
    globals_dict["JUDGE_URL"] = (
        f"{str(endpoint['base_url']).rstrip('/')}/chat/completions"
    )
    globals_dict["JUDGE_MODEL"] = str(endpoint["model"])


def _parse_judge_json(text: str, field: str) -> bool:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text or ""):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get(field), bool):
            return bool(value[field])
    raise ValueError(f"grader repair response has no boolean {field!r}: {text[:200]!r}")


def _repair_answer_verdict(
    judge: Any,
    question: str,
    reference: str,
    prediction: str,
    failed_rule: str,
) -> tuple[bool, str]:
    """Retry a truncated Grader A response with a verdict-only prompt."""
    if judge.client is None:
        raise RuntimeError("Grader A repair has no live endpoint client")
    grade_one = getattr(audioq, "_answer_grade_one", None)
    globals_dict = getattr(grade_one, "__globals__", {})
    answer_of = globals_dict.get("answer_of")
    answer = answer_of(prediction) if callable(answer_of) else prediction.strip()
    if failed_rule == "polarity-match":
        system = str(globals_dict.get("CONTRADICT_SYSTEM") or "")
        field = "contradicts"
    else:
        system = str(globals_dict.get("JUDGE_SYSTEM") or "")
        field = "correct"
    if not system:
        raise RuntimeError("the Grader A prompt is unavailable")
    user = (
        f'QUESTION: "{question}"\n'
        f'REFERENCE: "{reference}"\n'
        f'PREDICTION: "{answer}"\n\n'
        f'Return ONLY JSON with a boolean "{field}" field.'
    )
    response = judge.client.chat.completions.create(
        model=judge.endpoint["model"],
        temperature=0.0,
        max_tokens=2048,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        extra_body={"reasoning_effort": "low"},
    )
    message = response.choices[0].message
    text = str(
        getattr(message, "content", None)
        or getattr(message, "reasoning_content", None)
        or ""
    )
    verdict = _parse_judge_json(text, field)
    if field == "contradicts":
        return not verdict, "polarity+contradiction-repair"
    return verdict, "llm-verdict-repair"


def score_audioq_predictions(
    predictions_path: Path,
    cache_path: Path,
    endpoint: dict[str, Any] | None,
    *,
    expected_rows: int,
    allow_fallback: bool = False,
    workers: int = 8,
    retries: int = 2,
) -> dict[str, Any]:
    """Score a complete campaign prediction file with Grader A."""

    if workers <= 0:
        raise ValueError("workers must be positive")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    rows = list(_iter_jsonl(predictions_path))
    if len(rows) != expected_rows:
        raise ValueError(
            f"prediction coverage mismatch: {len(rows)} != {expected_rows}"
        )
    failures = [row.get("campaign_index") for row in rows if row.get("gen_error")]
    if failures:
        raise ValueError(f"generation failures remain: {failures[:5]}")
    indices = [int(row.get("campaign_index", -1)) for row in rows]
    if len(set(indices)) != expected_rows or set(indices) != set(range(expected_rows)):
        raise ValueError("prediction campaign_index coverage is invalid")
    _configure_answer_grader(endpoint)
    judge = audioq.Judge(endpoint)
    if judge.grader == "token-F1 fallback" and not allow_fallback:
        raise RuntimeError(
            "Grader A (eval.grader.grade_answer) is unavailable"
        )
    judge_identity = _judge_identity(judge)

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in _iter_jsonl(cache_path):
            cached[str(row.get("cache_key") or "")] = row
    pending: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        key = _request_key(row, judge_identity)
        if cached.get(key, {}).get("status") != "ok":
            pending.append((row, key))

    def score_one(item: tuple[dict[str, Any], str]) -> dict[str, Any]:
        row, key = item
        last_error = "unknown grader failure"
        for attempt in range(retries + 1):
            try:
                grade_one = getattr(audioq, "_answer_grade_one", None)
                if callable(grade_one):
                    correct, rule = grade_one(
                        {
                            "question": str(row.get("question") or ""),
                            "ref": str(row.get("ref") or ""),
                            "pred": str(row.get("answer") or ""),
                        }
                    )
                    if str(rule) in TRANSIENT_ANSWER_RULES:
                        correct, rule = _repair_answer_verdict(
                            judge,
                            str(row.get("question") or ""),
                            str(row.get("ref") or ""),
                            str(row.get("answer") or ""),
                            str(rule),
                        )
                else:
                    correct = judge.score(
                        str(row.get("answer") or ""),
                        str(row.get("ref") or ""),
                        str(row.get("question") or ""),
                    )
                    rule = "token-f1-fallback"
                return {
                    "schema": SCHEMA,
                    "cache_key": key,
                    "campaign_index": row.get("campaign_index"),
                    "family": row.get("family"),
                    "status": "ok",
                    "correct": bool(correct),
                    "rule": str(rule),
                    "attempts": attempt + 1,
                }
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
        return {
            "schema": SCHEMA,
            "cache_key": key,
            "campaign_index": row.get("campaign_index"),
            "family": row.get("family"),
            "status": "error",
            "correct": None,
            "attempts": retries + 1,
            "error": last_error,
        }

    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as writer:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                completed = concurrent.futures.as_completed(
                    executor.submit(score_one, item) for item in pending
                )
                for completed_count, future in enumerate(completed, start=1):
                    result = future.result()
                    writer.write(json.dumps(result, ensure_ascii=False) + "\n")
                    writer.flush()
                    cached[str(result["cache_key"])] = result
                    if completed_count == 1 or completed_count % 100 == 0:
                        logger.info(
                            "Grader A scored %d/%d pending rows",
                            completed_count,
                            len(pending),
                        )

    by_family: dict[str, list[bool]] = defaultdict(list)
    failed_judgments = 0
    for row in rows:
        result = cached.get(_request_key(row, judge_identity), {})
        if result.get("status") != "ok":
            failed_judgments += 1
            continue
        by_family[str(row.get("family") or "?")].append(bool(result["correct"]))
    all_scores = [score for scores in by_family.values() for score in scores]
    summary = {
        "schema": SCHEMA,
        "status": "complete" if not failed_judgments else "incomplete",
        "predictions": str(predictions_path),
        "metric_namespace": "judge_a_accuracy",
        "judge": {
            "grader": judge.grader,
            "mode": judge.mode,
            "endpoint": endpoint,
            **judge_identity,
        },
        "expected": expected_rows,
        "scored": len(all_scores),
        "judge_coverage": len(all_scores) / expected_rows,
        "accuracy": sum(all_scores) / len(all_scores) if all_scores else None,
        "per_family_accuracy": {
            family: sum(scores) / len(scores)
            for family, scores in sorted(by_family.items())
        },
        "per_family_n": {
            family: len(scores) for family, scores in sorted(by_family.items())
        },
        "failed_judgments": failed_judgments,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache_jsonl", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--expected_rows", type=int, required=True)
    parser.add_argument("--judge_endpoint", default="")
    parser.add_argument("--allow_fallback", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    endpoint = json.loads(args.judge_endpoint) if args.judge_endpoint else None
    summary = score_audioq_predictions(
        args.predictions,
        args.cache_jsonl,
        endpoint,
        expected_rows=args.expected_rows,
        allow_fallback=args.allow_fallback,
        workers=args.workers,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if summary["status"] != "complete":
        raise RuntimeError(f"Grader A coverage is incomplete: {args.cache_jsonl}")


if __name__ == "__main__":
    main()
