#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resumable canonical semantic scoring for campaign ConvQA predictions."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.grader import SEMANTIC_SYSTEM
from eval.grader import SemanticJudge as ConvQAJudge
from eval.scoring.multi_turn_metrics import _bucket_key, _mean, _turn_rows, sentence_bleu, token_f1


SCHEMA = "convqa_semantic_judge_score/v1"
logger = logging.getLogger(__name__)


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _request_key(request: dict[str, Any], endpoint: dict[str, Any]) -> str:
    identity = {
        "schema": SCHEMA,
        "judge_system": SEMANTIC_SYSTEM,
        "judge_model": endpoint.get("model"),
        "campaign_index": request["campaign_index"],
        "turn": request["turn"],
        "question": request["question"],
        "reference": request["reference"],
        "prediction": request["prediction"],
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def score_convqa_predictions(
    predictions_path: Path,
    cache_path: Path,
    endpoint: dict[str, Any] | None,
    *,
    expected_conversations: int,
    workers: int = 8,
    retries: int = 2,
) -> dict[str, Any]:
    """Score all ConvQA turns and cache each semantic-judge verdict."""

    if not endpoint:
        raise ValueError("ConvQA canonical scoring requires a grader endpoint")
    if workers <= 0:
        raise ValueError("workers must be positive")
    if retries < 0:
        raise ValueError("retries must be non-negative")
    rows = list(_iter_jsonl(predictions_path))
    if len(rows) != expected_conversations:
        raise ValueError(
            f"ConvQA conversation coverage mismatch: {len(rows)} != {expected_conversations}"
        )
    indices = [int(row.get("campaign_index", -1)) for row in rows]
    if len(set(indices)) != expected_conversations or set(indices) != set(
        range(expected_conversations)
    ):
        raise ValueError("ConvQA campaign_index coverage is invalid")
    failures = [index for index, row in zip(indices, rows) if row.get("gen_error")]
    if failures:
        raise ValueError(f"ConvQA generation failures remain: {failures[:5]}")

    judge = ConvQAJudge(endpoint)
    if not judge.enabled:
        raise RuntimeError("ConvQA semantic grader endpoint is unavailable")

    requests: list[dict[str, Any]] = []
    for campaign_index, row in enumerate(rows):
        for turn in _turn_rows(row, {}):
            request = {**turn, "campaign_index": campaign_index}
            request["cache_key"] = _request_key(request, endpoint)
            requests.append(request)
    if not requests:
        raise ValueError("ConvQA predictions contain no answer turns")

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for row in _iter_jsonl(cache_path):
            cached[str(row.get("cache_key") or "")] = row
    pending = [
        request
        for request in requests
        if cached.get(request["cache_key"], {}).get("status") != "ok"
    ]

    def score_one(request: dict[str, Any]) -> dict[str, Any]:
        verdict = None
        error = ""
        attempts = 0
        for attempt in range(retries + 1):
            attempts = attempt + 1
            try:
                verdict = judge.score(
                    request["question"], request["reference"], request["prediction"]
                )
                if verdict is not None:
                    break
                error = "grader returned no parseable verdict"
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
        result = {
            "schema": SCHEMA,
            "cache_key": request["cache_key"],
            "campaign_index": request["campaign_index"],
            "turn": request["turn"],
            "status": "ok" if verdict is not None else "error",
            "correct": bool(verdict) if verdict is not None else None,
            "attempts": attempts,
        }
        if error:
            result["error"] = error
        return result

    if pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as writer:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(score_one, request) for request in pending]
                for completed_count, future in enumerate(
                    concurrent.futures.as_completed(futures), start=1
                ):
                    result = future.result()
                    writer.write(json.dumps(result, ensure_ascii=False) + "\n")
                    writer.flush()
                    cached[str(result["cache_key"])] = result
                    if completed_count == 1 or completed_count % 100 == 0:
                        logger.info(
                            "ConvQA grader scored %d/%d pending turns",
                            completed_count,
                            len(pending),
                        )

    bleu_values: list[float] = []
    f1_values: list[float] = []
    judge_values: list[float] = []
    by_source: dict[str, list[float]] = defaultdict(list)
    by_modality: dict[str, list[float]] = defaultdict(list)
    by_turn: dict[str, list[float]] = defaultdict(list)
    missing_references = 0
    for request in requests:
        reference = str(request["reference"])
        prediction = str(request["prediction"])
        missing_references += int(not reference)
        bleu_values.append(sentence_bleu(prediction, reference))
        f1 = token_f1(prediction, reference)
        f1_values.append(f1)
        by_source[_bucket_key(request["source"])].append(f1)
        by_modality[_bucket_key(request["required_modality"])].append(f1)
        by_turn[str(request["turn"])].append(f1)
        result = cached.get(request["cache_key"], {})
        if result.get("status") == "ok":
            judge_values.append(float(bool(result["correct"])))

    turn_count = len(requests)
    coverage = len(judge_values) / turn_count
    return {
        "schema": SCHEMA,
        "status": "complete" if coverage == 1.0 else "incomplete",
        "predictions": str(predictions_path),
        "num_conversations": len(rows),
        "num_turns": turn_count,
        "missing_references": missing_references,
        "bleu4": _mean(bleu_values),
        "token_f1": _mean(f1_values),
        "llm_judge_accuracy": _mean(judge_values) if judge_values else None,
        "llm_judge_coverage": coverage,
        "by_source_token_f1": {
            key: _mean(values) for key, values in sorted(by_source.items())
        },
        "by_modality_token_f1": {
            key: _mean(values) for key, values in sorted(by_modality.items())
        },
        "by_turn_token_f1": {
            key: _mean(values) for key, values in sorted(by_turn.items())
        },
        "judge": {
            "model": endpoint.get("model"),
            "system_sha256": hashlib.sha256(SEMANTIC_SYSTEM.encode()).hexdigest(),
        },
    }
