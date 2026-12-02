#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""OmniStream-Bench multi-turn (ConvQA) scoring: the semantic grader score and text metrics.

* `score_convqa_predictions` (called by `eval.scoring.campaign`): resumable canonical scoring of campaign ConvQA
  predictions with the semantic grader (`eval.grader.SemanticJudge`, prompt `SEMANTIC_SYSTEM`); metric
  `convqa_llm_judge_accuracy`, plus BLEU / token-F1 diagnostics.
* `score_predictions`: text metrics (BLEU, token F1, optional semantic grader) of a multi-turn prediction file;
  `python -m eval.scoring.multi_turn --predictions ... --out_json ...` runs it standalone.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval.grader import SEMANTIC_SYSTEM
from eval.grader import SemanticJudge as ConvQAJudge

logger: logging.Logger = logging.getLogger(__name__)


# =========================================================================================================
# Text metrics (BLEU, token F1, optional semantic grader)
# =========================================================================================================



def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield non-empty JSONL rows from `path`."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _tokens(text: str) -> list[str]:
    """Normalize text into lowercase word tokens."""
    return re.findall(r"\w+", (text or "").lower())


def token_f1(prediction: str, reference: str) -> float:
    """Return normalized token F1 between a prediction and reference."""
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    """Return n-gram counts for `tokens`."""
    return Counter(
        tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)
    )


def sentence_bleu(prediction: str, reference: str, max_order: int = 4) -> float:
    """Return sentence BLEU with add-one smoothing."""
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    precisions: list[float] = []
    for order in range(1, max_order + 1):
        pred_ngrams = _ngrams(pred_tokens, order)
        ref_ngrams = _ngrams(ref_tokens, order)
        overlap = sum((pred_ngrams & ref_ngrams).values())
        total = sum(pred_ngrams.values())
        precisions.append((overlap + 1.0) / (total + 1.0))
    geometric_mean = math.exp(sum(math.log(value) for value in precisions) / max_order)
    brevity_penalty = (
        1.0
        if len(pred_tokens) > len(ref_tokens)
        else math.exp(1.0 - len(ref_tokens) / len(pred_tokens))
    )
    return brevity_penalty * geometric_mean


def _load_gold(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load optional gold conversations keyed by conversation id."""
    if path is None:
        return {}
    gold: dict[str, dict[str, Any]] = {}
    for row in _iter_jsonl(path):
        key = str(row.get("conversation_id") or row.get("video_path") or len(gold))
        gold[key] = row
    return gold


def _turn_rows(
    prediction: dict[str, Any],
    gold_by_id: dict[str, dict[str, Any]],
) -> Iterable[dict[str, Any]]:
    """Yield normalized per-turn rows for one conversation prediction."""
    key = str(prediction.get("conversation_id") or prediction.get("video_path") or "")
    gold = gold_by_id.get(key, {})
    questions = prediction.get("questions") or gold.get("questions") or []
    references = (
        prediction.get("references")
        or prediction.get("answers_ref")
        or gold.get("answers")
        or []
    )
    answers = prediction.get("answers") or []
    metadata = prediction.get("turn_metadata") or gold.get("turn_metadata") or []
    for index, predicted in enumerate(answers):
        turn_metadata = (
            metadata[index]
            if index < len(metadata) and isinstance(metadata[index], dict)
            else {}
        )
        yield {
            "turn": index,
            "prediction": str(predicted),
            "reference": str(references[index] if index < len(references) else ""),
            "question": str(questions[index] if index < len(questions) else ""),
            "source": prediction.get("source")
            or gold.get("source")
            or turn_metadata.get("source"),
            "required_modality": (
                turn_metadata.get("required_modality")
                or prediction.get("required_modality")
                or gold.get("required_modality")
            ),
        }


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean, or zero for an empty list."""
    return sum(values) / len(values) if values else 0.0


def _bucket_key(value: Any) -> str:
    """Return a compact string bucket key."""
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value or "unknown")


def score_predictions(
    predictions_path: Path,
    gold_path: Path | None,
    judge_endpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score ConvQA predictions and return aggregate metrics."""
    gold_by_id = _load_gold(gold_path)
    judge = ConvQAJudge(judge_endpoint) if judge_endpoint else None
    bleu_values: list[float] = []
    f1_values: list[float] = []
    judge_values: list[float] = []
    by_source: dict[str, list[float]] = defaultdict(list)
    by_modality: dict[str, list[float]] = defaultdict(list)
    by_turn: dict[str, list[float]] = defaultdict(list)
    missing_references = 0
    for prediction in _iter_jsonl(predictions_path):
        for turn in _turn_rows(prediction, gold_by_id):
            reference = turn["reference"]
            predicted = turn["prediction"]
            missing_references += int(not reference)
            bleu_values.append(sentence_bleu(predicted, reference))
            f1 = token_f1(predicted, reference)
            f1_values.append(f1)
            by_source[_bucket_key(turn["source"])].append(f1)
            by_modality[_bucket_key(turn["required_modality"])].append(f1)
            by_turn[str(turn["turn"])].append(f1)
            if judge is not None:
                verdict = judge.score(turn["question"], reference, predicted)
                if verdict is not None:
                    judge_values.append(float(verdict))
    turn_count = len(f1_values)
    return {
        "num_turns": turn_count,
        "missing_references": missing_references,
        "bleu4": _mean(bleu_values),
        "token_f1": _mean(f1_values),
        "llm_judge_accuracy": _mean(judge_values) if judge_values else None,
        "llm_judge_coverage": len(judge_values) / turn_count if turn_count else 0.0,
        "by_source_token_f1": {
            key: _mean(values) for key, values in sorted(by_source.items())
        },
        "by_modality_token_f1": {
            key: _mean(values) for key, values in sorted(by_modality.items())
        },
        "by_turn_token_f1": {
            key: _mean(values) for key, values in sorted(by_turn.items())
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold_jsonl", type=Path)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument(
        "--judge_endpoint",
        default="",
        help='Optional JSON endpoint, e.g. {"model":"openai/gpt-oss-20b","base_url":"http://host/v1"}',
    )
    return parser


def main() -> None:
    """Run ConvQA scoring."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    endpoint = json.loads(args.judge_endpoint) if args.judge_endpoint else None
    metrics = score_predictions(args.predictions, args.gold_jsonl, endpoint)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logger.info("wrote %s", args.out_json)


# =========================================================================================================
# Canonical semantic grader score of campaign ConvQA predictions
# =========================================================================================================

SCHEMA = "convqa_semantic_judge_score/v1"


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


if __name__ == "__main__":
    main()
