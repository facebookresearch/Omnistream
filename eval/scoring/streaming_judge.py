#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score EgoConv (Wearable-AI) and OmniMMI predictions with Grader B (gpt-oss-20b).

Grader B is `eval.grader.grade_one`: the QIVD grader's factual-consistency prompt adapted to
streaming (`_INDOMAIN_PROMPT`: question, reference and predicted answer; silence is graded symmetrically
against the reference), at reasoning effort high, temperature 0, top_p 1. Every EgoConv turn and every
OmniMMI SG / MD / SI turn gets one cached verdict; OmniMMI AP / PA / PT keep their native metrics
(`eval.scoring.streaming_metrics`, embedded as `native_metrics`). `--repair_cached_errors` re-asks verdicts that
are cached as errors (truncated reasoning) with a verdict-only, low-reasoning prompt and records the repair.

Writes `judge_b_summary.json` with `judge_b.turn_accuracy` (pooled over all graded turns: the EgoConv score,
and for OmniMMI the score pooled over SG + MD + SI) and per-group accuracies.
Run as `python -m eval.scoring.streaming_judge --predictions ... --cache_jsonl ... --out_json ...`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

from eval.benchmarks.common import iter_jsonl, STREAM_SCHEMA
from eval import grader as graders
from eval.scoring.streaming_metrics import score_streaming_predictions

SCHEMA = "external_judge_b_score_v1"
PROMPT_VARIANT = "grader._INDOMAIN_PROMPT"
REPAIR_PROMPT_VARIANT = "grader._INDOMAIN_PROMPT.verdict_only_retry"
REPAIR_MAX_TOKENS = 4096
REPAIR_ATTEMPTS = 3

logger: logging.Logger = logging.getLogger(__name__)


def _sha256(value: str) -> str:
    """Return a hexadecimal SHA-256 digest."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _turns(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return detailed turns from one normalized prediction row."""
    turns = row.get("turn_predictions")
    if not isinstance(turns, list):
        raise ValueError(f"{row.get('conversation_id')} has no turn_predictions")
    return [turn for turn in turns if isinstance(turn, dict)]


def _judge_group(row: dict[str, Any]) -> str | None:
    """Return a Grader B group, excluding OmniMMI's deterministic tasks."""
    benchmark = row.get("benchmark")
    if benchmark == "wearable_ai_convqa":
        return "wearable_ai_convqa"
    if benchmark != "omnimmi":
        raise ValueError(f"Grader B does not support benchmark {benchmark!r}")
    task = str(row.get("task") or "")
    if task in {"SG", "MD", "SI"}:
        return f"omnimmi:{task}"
    if task in {"AP", "PA", "PT"}:
        return None
    raise ValueError(f"unsupported OmniMMI task {task!r}")


def _load_grader(
    base_url: str,
    model: str,
    max_output_tokens: int,
) -> ModuleType:
    """Point Grader B (`eval.grader`) at one OpenAI-compatible replica."""
    grader = graders
    required = ("grade_one", "_INDOMAIN_PROMPT", "_DEFAULT_GRADER_ARGS")
    missing = [name for name in required if not hasattr(grader, name)]
    if missing:
        raise AttributeError(f"eval.grader lacks {missing}")
    grader.URL = f"{base_url.rstrip('/')}/chat/completions"
    grader.MODEL = model
    grader.MAX_TOKENS = max_output_tokens
    return grader


def _max_tokens(grader: Any) -> int:
    """Return the configured Grader B reasoning-plus-verdict token budget."""
    return int(getattr(grader, "MAX_TOKENS", 4096))


def _prompt_sha256(grader: Any) -> str:
    """Return the exact adapted Grader B prompt hash."""
    return _sha256(str(grader._INDOMAIN_PROMPT))


def _request_key(
    metadata: dict[str, Any],
    record: dict[str, str],
    grader: Any,
    model: str,
) -> str:
    """Build a stable cache key independent of the serving replica port."""
    identity = {
        "schema": SCHEMA,
        "prompt_sha256": _prompt_sha256(grader),
        "model": model,
        "reasoning_effort": "high",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": _max_tokens(grader),
        "metadata": metadata,
        "record": record,
    }
    return _sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")))


def _build_requests(
    rows: Iterable[dict[str, Any]],
    grader: Any,
    model: str,
) -> list[dict[str, Any]]:
    """Expand normalized predictions into semantic Grader B requests."""
    requests: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for row_index, row in enumerate(rows):
        if row.get("schema") != STREAM_SCHEMA:
            raise ValueError(f"row {row_index} does not use {STREAM_SCHEMA}")
        group = _judge_group(row)
        if group is None:
            continue
        conversation_id = str(row.get("conversation_id") or "").strip()
        if not conversation_id:
            raise ValueError(f"row {row_index} has no conversation_id")
        for turn_index, turn in enumerate(_turns(row)):
            identity = (conversation_id, turn_index)
            if identity in seen:
                raise ValueError(f"duplicate turn {conversation_id}/{turn_index}")
            seen.add(identity)
            metadata = {
                "benchmark": row.get("benchmark"),
                "task": row.get("task"),
                "group": group,
                "conversation_id": conversation_id,
                "turn_index": turn_index,
                "turn_id": turn.get("turn_id"),
            }
            record = {
                "bench": "indomain",
                "question": str(turn.get("question") or ""),
                "ground_truth": str(turn.get("reference") or ""),
                "final_response": str(turn.get("answer") or "").strip(),
            }
            requests.append(
                {
                    "cache_key": _request_key(metadata, record, grader, model),
                    "metadata": metadata,
                    "record": record,
                }
            )
    if not requests:
        raise ValueError("prediction file contains no Grader B semantic turns")
    return requests


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    """Load the latest cache row for each request."""
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(iter_jsonl(path), start=1):
        key = str(row.get("cache_key") or "")
        if not key:
            raise ValueError(f"{path}:{line_number} has no cache_key")
        rows[key] = row
    return rows


def _grade_request(
    grader: Any,
    request: dict[str, Any],
    base_url: str,
    model: str,
    retries: int,
) -> dict[str, Any]:
    """Grade one request and return a resumable cache row."""
    score = -1
    judge_output = ""
    attempts = 0
    for attempt in range(retries + 1):
        attempts = attempt + 1
        try:
            score, judge_output = grader.grade_one(request["record"])
        except Exception as error:
            score = -1
            judge_output = f"{type(error).__name__}: {error}"
        if score in {0, 1}:
            break
        if attempt < retries:
            time.sleep(min(2**attempt, 8))
    return _result_row(
        grader,
        request,
        base_url,
        model,
        score,
        judge_output,
        attempts,
    )


def _result_row(
    grader: Any,
    request: dict[str, Any],
    base_url: str,
    model: str,
    score: Any,
    judge_output: str,
    attempts: int,
    repair: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one primary or repaired Grader B cache row."""
    valid = score in {0, 1}
    return {
        "schema": SCHEMA,
        "cache_key": request["cache_key"],
        **request["metadata"],
        **request["record"],
        "status": "ok" if valid else "error",
        "score": int(score) if valid else None,
        "judge_output": str(judge_output or ""),
        "attempts": attempts,
        "repair": repair or {"used": False},
        "grader": {
            "model": model,
            "base_url": base_url.rstrip("/"),
            "prompt_variant": PROMPT_VARIANT,
            "prompt_sha256": _prompt_sha256(grader),
            "reasoning_effort": "high",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": _max_tokens(grader),
        },
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }


def _repair_prompt(grader: Any, record: dict[str, str]) -> str:
    """Render the original criteria with a verdict-only retry instruction."""
    original = str(grader._INDOMAIN_PROMPT).format(
        question=record["question"],
        ground_truth=record["ground_truth"],
        final_response=record["final_response"],
    )
    return (
        f"{original}\n\n"
        "VERDICT-ONLY RETRY: The previous reasoning-high response was truncated before "
        "its verdict. Apply exactly the same correctness criteria above, but output only "
        "one Python dictionary literal: {'score': 0} or {'score': 1}. Do not include "
        "reasoning or any other text."
    )


def _repair_grade_one(
    grader: Any,
    record: dict[str, str],
) -> tuple[Any, str, str, int]:
    """Request a verdict-only retry from the same Grader B model."""
    prompt = _repair_prompt(grader, record)
    custom_repair = getattr(grader, "repair_one", None)
    if callable(custom_repair):
        score, output = custom_repair(record)
        return score, str(output or ""), prompt, 1

    body = {
        "model": grader.MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "max_tokens": REPAIR_MAX_TOKENS,
        "reasoning_effort": "low",
    }
    output = ""
    for attempt in range(REPAIR_ATTEMPTS):
        try:
            response = grader.requests.post(
                grader.URL,
                json=body,
                timeout=600,
            )
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            output = str(
                message.get("content") or message.get("reasoning_content") or ""
            ).strip()
            score = grader.parse_score(output)
            if score in {0, 1}:
                return score, output, prompt, attempt + 1
        except Exception as error:
            output = f"{type(error).__name__}: {error}"
    return -1, output or "ERROR: unparseable repair", prompt, REPAIR_ATTEMPTS


def _repair_request(
    grader: Any,
    request: dict[str, Any],
    primary_result: dict[str, Any],
    base_url: str,
    model: str,
) -> dict[str, Any]:
    """Repair one cached truncation while retaining explicit fallback provenance."""
    score, output, prompt, attempts = _repair_grade_one(grader, request["record"])
    repair = {
        "used": True,
        "prompt_variant": REPAIR_PROMPT_VARIANT,
        "prompt_sha256": _sha256(prompt),
        "reasoning_effort": "low",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": REPAIR_MAX_TOKENS,
        "attempts": attempts,
        "primary_status": str(primary_result.get("status") or "error"),
        "primary_output_prefix": str(primary_result.get("judge_output") or "")[:200],
    }
    return _result_row(
        grader,
        request,
        base_url,
        model,
        score,
        output,
        attempts,
        repair,
    )


def _metrics(
    requests: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate turn and all-turn conversation Grader B accuracy."""
    expected_by_group: Counter[str] = Counter()
    expected_by_conversation: Counter[tuple[str, str]] = Counter()
    judged_by_group: dict[str, list[int]] = defaultdict(list)
    judged_by_conversation: dict[tuple[str, str], list[int]] = defaultdict(list)
    for request in requests:
        metadata = request["metadata"]
        group = str(metadata["group"])
        conversation_id = str(metadata["conversation_id"])
        conversation_key = (group, conversation_id)
        expected_by_group[group] += 1
        expected_by_conversation[conversation_key] += 1
        result = results.get(request["cache_key"], {})
        if result.get("status") != "ok":
            continue
        score = int(result["score"])
        judged_by_group[group].append(score)
        judged_by_conversation[conversation_key].append(score)

    groups: dict[str, dict[str, Any]] = {}
    for group, expected in sorted(expected_by_group.items()):
        scores = judged_by_group[group]
        conversation_keys = [key for key in expected_by_conversation if key[0] == group]
        complete = [
            judged_by_conversation[key]
            for key in conversation_keys
            if len(judged_by_conversation[key]) == expected_by_conversation[key]
        ]
        groups[group] = {
            "expected_turns": expected,
            "judged_turns": len(scores),
            "judge_coverage": len(scores) / expected,
            "turn_accuracy": sum(scores) / len(scores) if scores else None,
            "expected_conversations": len(conversation_keys),
            "fully_judged_conversations": len(complete),
            "all_turn_conversation_accuracy": (
                sum(
                    all(scores_for_conversation) for scores_for_conversation in complete
                )
                / len(complete)
                if complete
                else None
            ),
        }
    all_scores = [score for scores in judged_by_group.values() for score in scores]
    repaired = sum(
        bool((results.get(request["cache_key"], {}).get("repair") or {}).get("used"))
        for request in requests
        if results.get(request["cache_key"], {}).get("status") == "ok"
    )
    expected = len(requests)
    return {
        "expected_turns": expected,
        "judged_turns": len(all_scores),
        "judge_coverage": len(all_scores) / expected,
        "turn_accuracy": sum(all_scores) / len(all_scores) if all_scores else None,
        "repaired_turns": repaired,
        "groups": groups,
    }


def score_judge_b_predictions(
    predictions_path: Path,
    cache_path: Path,
    grader: Any,
    base_url: str,
    model: str,
    workers: int,
    retries: int = 2,
    repair_cached_errors: bool = False,
) -> dict[str, Any]:
    """Score and aggregate one external prediction file with Grader B."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    rows = list(iter_jsonl(predictions_path))
    requests = _build_requests(rows, grader, model)
    results = _load_cache(cache_path)
    pending = [
        request
        for request in requests
        if results.get(request["cache_key"], {}).get("status") != "ok"
    ]
    logger.info(
        "Grader B turns total=%d cached=%d pending=%d",
        len(requests),
        len(requests) - len(pending),
        len(pending),
    )
    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as writer:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _repair_request,
                        grader,
                        request,
                        results[request["cache_key"]],
                        base_url,
                        model,
                    )
                    if repair_cached_errors
                    and results.get(request["cache_key"], {}).get("status") == "error"
                    else executor.submit(
                        _grade_request,
                        grader,
                        request,
                        base_url,
                        model,
                        retries,
                    ): request
                    for request in pending
                }
                for completed, future in enumerate(
                    concurrent.futures.as_completed(futures), start=1
                ):
                    row = future.result()
                    writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    writer.flush()
                    results[str(row["cache_key"])] = row
                    if (
                        completed == 1
                        or completed % 25 == 0
                        or completed == len(pending)
                    ):
                        logger.info(
                            "scored %d/%d pending turns", completed, len(pending)
                        )

    judge_metrics = _metrics(requests, results)
    native_metrics = score_streaming_predictions(predictions_path, None)
    return {
        "schema": SCHEMA,
        "status": "complete"
        if judge_metrics["judge_coverage"] == 1.0
        else "incomplete",
        "predictions": str(predictions_path),
        "judge": {
            "name": "Grader B",
            "implementation": str(
                Path(getattr(grader, "__file__", "grader.py"))
            ),
            "model": model,
            "model_note": getattr(grader, "LOCAL_NOTE", "gpt-oss-20b served locally by vLLM"),
            "prompt_variant": PROMPT_VARIANT,
            "prompt_sha256": _prompt_sha256(grader),
            "reasoning_effort": "high",
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": _max_tokens(grader),
            "repair_policy": (
                {
                    "enabled": True,
                    "cached_errors_only": True,
                    "prompt_variant": REPAIR_PROMPT_VARIANT,
                    "reasoning_effort": "low",
                    "max_tokens": REPAIR_MAX_TOKENS,
                }
                if repair_cached_errors
                else {"enabled": False}
            ),
        },
        "judge_b": judge_metrics,
        "native_metrics": native_metrics,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the Grader B scorer command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache_jsonl", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument("--base_url", default="http://127.0.0.1:8911/v1")
    parser.add_argument("--model", default="gptoss")
    parser.add_argument("--max_output_tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--repair_cached_errors", action="store_true")
    parser.add_argument("--allow_incomplete", action="store_true")
    return parser


def main() -> None:
    """Run cached Grader B scoring."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    os.environ["GPTOSS_URL"] = f"{args.base_url.rstrip('/')}/chat/completions"
    os.environ["GPTOSS_MODEL"] = args.model
    os.environ["GPTOSS_MAX_TOKENS"] = str(args.max_output_tokens)
    grader = _load_grader(
        args.base_url,
        args.model,
        args.max_output_tokens,
    )
    summary = score_judge_b_predictions(
        args.predictions,
        args.cache_jsonl,
        grader,
        args.base_url,
        args.model,
        args.workers,
        args.retries,
        args.repair_cached_errors,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", args.out_json)
    if summary["status"] != "complete" and not args.allow_incomplete:
        raise RuntimeError(
            f"Grader B coverage is incomplete; inspect {args.cache_jsonl}"
        )


if __name__ == "__main__":
    main()
