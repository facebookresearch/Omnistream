#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Text metrics (BLEU, token F1, optional semantic grader) for OmniStream-Bench multi-turn predictions."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval.grader import SemanticJudge as ConvQAJudge

logger: logging.Logger = logging.getLogger(__name__)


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


if __name__ == "__main__":
    main()
