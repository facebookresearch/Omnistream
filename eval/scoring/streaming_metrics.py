#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Native metrics for normalized EgoConv (Wearable-AI) and OmniMMI predictions.

Wearable-AI EgoConv: the starter kit's sentence BLEU (plus an optional semantic grader). OmniMMI: AP choice
accuracy, PT silence accuracy, PA first-alert accuracy, and SG/MD/SI exact-match / token-F1 diagnostics (plus
an optional semantic grader). These are diagnostics written to `metrics.json` by the streaming protocol and
embedded as `native_metrics` by `eval.scoring.streaming_judge`; the reported EgoConv and OmniMMI scores are
Grader B (`eval.scoring.streaming_judge`).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from eval.benchmarks.common import STREAM_SCHEMA
from eval.grader import SemanticJudge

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
    return Counter(tuple(tokens[idx : idx + n]) for idx in range(len(tokens) - n + 1))


def sentence_bleu(prediction: str, reference: str, max_order: int = 4) -> float:
    """Return sentence BLEU with add-one smoothing."""
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    precisions: list[float] = []
    for n in range(1, max_order + 1):
        pred_ngrams = _ngrams(pred_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        overlap = sum((pred_ngrams & ref_ngrams).values())
        total = sum(pred_ngrams.values())
        precisions.append((overlap + 1.0) / (total + 1.0))
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_order)
    bp = (
        1.0
        if len(pred_tokens) > len(ref_tokens)
        else math.exp(1.0 - len(ref_tokens) / len(pred_tokens))
    )
    return bp * geo_mean


def wearable_sentence_bleu(
    prediction: str, reference: str, max_order: int = 4
) -> float:
    """Match the Wearable-AI starter kit's sentence BLEU implementation."""
    hypothesis = (prediction or "").lower().split()
    reference_tokens = (reference or "").lower().split()
    if not hypothesis or not reference_tokens:
        return 0.0
    brevity_penalty = (
        math.exp(1 - len(reference_tokens) / len(hypothesis))
        if len(hypothesis) < len(reference_tokens)
        else 1.0
    )
    effective_order = min(max_order, len(hypothesis))
    log_bleu = 0.0
    for order in range(1, effective_order + 1):
        reference_ngrams = _ngrams(reference_tokens, order)
        hypothesis_ngrams = _ngrams(hypothesis, order)
        clipped = sum(
            min(count, reference_ngrams[ngram])
            for ngram, count in hypothesis_ngrams.items()
        )
        total = len(hypothesis) - order + 1
        precision = (clipped + 1) / (total + 1) if total > 0 else 1e-7
        log_bleu += math.log(precision) / effective_order
    return brevity_penalty * math.exp(log_bleu)


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean of `values`, or 0.0 for an empty list."""
    return sum(values) / len(values) if values else 0.0


def _normalized_text(value: Any) -> str:
    """Normalize free-form text for exact and marker comparisons."""
    return " ".join(_tokens(str(value or "")))


def _is_silence(value: Any) -> bool:
    """Return whether a proactive prediction represents no response."""
    text = _normalized_text(value)
    return not text or text in {
        "no response",
        "no_response",
        "no need to respond",
        "no need to response",
        "none",
        "silence",
    }


def _choice_prediction(prediction: str, choices: list[str]) -> str | None:
    """Resolve a generated AP response to exactly one supplied action candidate."""
    normalized_prediction = _normalized_text(prediction)
    exact = [
        choice
        for choice in choices
        if _normalized_text(choice) == normalized_prediction
    ]
    if len(exact) == 1:
        return exact[0]
    contained = [
        choice
        for choice in choices
        if _normalized_text(choice)
        and _normalized_text(choice) in normalized_prediction
    ]
    return contained[0] if len(contained) == 1 else None


def _stream_turns(prediction: dict[str, Any]) -> list[dict[str, Any]]:
    """Return detailed normalized turns, with an array-format fallback."""
    detailed = prediction.get("turn_predictions")
    if isinstance(detailed, list):
        return [turn for turn in detailed if isinstance(turn, dict)]
    questions = prediction.get("questions") or []
    references = prediction.get("references") or []
    answers = prediction.get("answers") or []
    return [
        {
            "turn_id": f"turn_{index:02d}",
            "question": questions[index] if index < len(questions) else "",
            "reference": references[index] if index < len(references) else "",
            "answer": answer,
        }
        for index, answer in enumerate(answers)
    ]


def _temporal_iou(predicted: list[float] | None, reference: list[float]) -> float:
    """Return temporal intersection over union for two intervals."""
    if predicted is None:
        return 0.0
    intersection = max(
        0.0, min(predicted[1], reference[1]) - max(predicted[0], reference[0])
    )
    union = max(predicted[1], reference[1]) - min(predicted[0], reference[0])
    return intersection / union if union > 0 else 0.0


def _score_proactive_alert(prediction: dict[str, Any]) -> dict[str, Any]:
    """Score one discretely polled OmniMMI proactive-alert conversation."""
    reference = [float(value) for value in prediction.get("reference_interval") or []]
    if len(reference) != 2:
        raise ValueError(
            f"PA prediction {prediction.get('conversation_id')} has no reference interval"
        )
    active_times = [
        float(turn["poll_time_s"])
        for turn in _stream_turns(prediction)
        if turn.get("poll_time_s") is not None and not _is_silence(turn.get("answer"))
    ]
    first_alert = min(active_times) if active_times else None
    hit = first_alert is not None and reference[0] <= first_alert <= reference[1]
    in_window = sum(
        reference[0] <= timestamp <= reference[1] for timestamp in active_times
    )
    precision = in_window / len(active_times) if active_times else 0.0
    predicted_interval = (
        [min(active_times), max(active_times)] if active_times else None
    )
    return {
        "hit": float(hit),
        "first_alert_s": first_alert,
        "false_early_alert": float(
            first_alert is not None and first_alert < reference[0]
        ),
        "probe_precision": precision,
        "temporal_iou": _temporal_iou(predicted_interval, reference),
    }


def _score_wearable_rows(
    predictions: list[dict[str, Any]],
    judge: SemanticJudge | None,
) -> dict[str, Any]:
    """Score Wearable-AI rows with starter-kit BLEU and an optional semantic grader."""
    wearable_bleu: list[float] = []
    wearable_judge: list[float] = []
    for prediction in predictions:
        for turn in _stream_turns(prediction):
            answer = str(turn.get("answer") or "")
            reference = str(turn.get("reference") or "")
            wearable_bleu.append(wearable_sentence_bleu(answer, reference))
            if judge is not None:
                verdict = judge.score(
                    str(turn.get("question") or ""), reference, answer
                )
                if verdict is not None:
                    wearable_judge.append(float(verdict))
    return {
        "num_turns": len(wearable_bleu),
        "bleu": _mean(wearable_bleu),
        "binary_llm_judge_accuracy": (
            _mean(wearable_judge) if wearable_judge else None
        ),
        "llm_judge_coverage": (
            len(wearable_judge) / len(wearable_bleu) if wearable_bleu else 0.0
        ),
    }


def _score_pa_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate OmniMMI proactive-alert timing metrics."""
    scores = [_score_proactive_alert(row) for row in rows]
    return {
        "num_conversations": len(rows),
        "first_alert_accuracy": _mean([score["hit"] for score in scores]),
        "false_early_alert_rate": _mean(
            [score["false_early_alert"] for score in scores]
        ),
        "probe_precision": _mean([score["probe_precision"] for score in scores]),
        "temporal_iou": _mean([score["temporal_iou"] for score in scores]),
    }


def _score_pt_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate OmniMMI proactive turn-taking silence accuracy."""
    turns = [turn for row in rows for turn in _stream_turns(row)]
    return {
        "num_conversations": len(rows),
        "num_turns": len(turns),
        "silence_accuracy": _mean(
            [float(_is_silence(turn.get("answer"))) for turn in turns]
        ),
    }


def _score_ap_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate OmniMMI action-prediction choice accuracy."""
    turns = [turn for row in rows for turn in _stream_turns(row)]
    correct: list[float] = []
    unresolved = 0
    for turn in turns:
        choices = [str(choice) for choice in turn.get("choices") or []]
        selected = _choice_prediction(str(turn.get("answer") or ""), choices)
        unresolved += int(selected is None)
        correct.append(
            float(
                selected is not None
                and _normalized_text(selected)
                == _normalized_text(turn.get("reference"))
            )
        )
    return {
        "num_conversations": len(rows),
        "num_turns": len(turns),
        "choice_accuracy": _mean(correct),
        "unresolved_predictions": unresolved,
    }


def _score_semantic_rows(
    rows: list[dict[str, Any]],
    judge: SemanticJudge | None,
) -> dict[str, Any]:
    """Aggregate semantic grader and diagnostic metrics for SG, MD, or SI."""
    turns = [turn for row in rows for turn in _stream_turns(row)]
    exact_values: list[float] = []
    f1_values: list[float] = []
    judge_values: list[float] = []
    conversation_judge_hits: list[float] = []
    for row in rows:
        row_turns = _stream_turns(row)
        row_judge: list[float] = []
        for turn in row_turns:
            answer = str(turn.get("answer") or "")
            reference = str(turn.get("reference") or "")
            exact_values.append(
                float(_normalized_text(answer) == _normalized_text(reference))
            )
            f1_values.append(token_f1(answer, reference))
            if judge is not None:
                verdict = judge.score(
                    str(turn.get("question") or ""), reference, answer
                )
                if verdict is not None:
                    value = float(verdict)
                    judge_values.append(value)
                    row_judge.append(value)
        if len(row_judge) == len(row_turns):
            conversation_judge_hits.append(
                float(all(value == 1.0 for value in row_judge))
            )
    return {
        "num_conversations": len(rows),
        "num_turns": len(turns),
        "official_judge_accuracy": _mean(judge_values) if judge_values else None,
        "official_judge_coverage": len(judge_values) / len(turns) if turns else 0.0,
        "conversation_all_turn_judge_accuracy": (
            _mean(conversation_judge_hits) if conversation_judge_hits else None
        ),
        "diagnostic_exact_match": _mean(exact_values),
        "diagnostic_token_f1": _mean(f1_values),
    }


def _score_omnimmi_task(
    task: str,
    rows: list[dict[str, Any]],
    judge: SemanticJudge | None,
) -> dict[str, Any]:
    """Dispatch one OmniMMI task to its native scorer."""
    if task == "PA":
        return _score_pa_rows(rows)
    if task == "PT":
        return _score_pt_rows(rows)
    if task == "AP":
        return _score_ap_rows(rows)
    return _score_semantic_rows(rows, judge)


def score_streaming_predictions(
    predictions_path: Path,
    judge_endpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score normalized Wearable-AI and OmniMMI prediction rows."""
    predictions = list(_iter_jsonl(predictions_path))
    judge = SemanticJudge(judge_endpoint) if judge_endpoint else None
    wearable_rows: list[dict[str, Any]] = []
    task_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        if prediction.get("schema") != STREAM_SCHEMA:
            raise ValueError(
                "normalized scoring received a non-streaming prediction row"
            )
        benchmark = prediction.get("benchmark")
        if benchmark == "wearable_ai_convqa":
            wearable_rows.append(prediction)
        elif benchmark == "omnimmi":
            task_rows[str(prediction.get("task") or "unknown")].append(prediction)
        elif benchmark == "audiomc":
            raise ValueError(
                "AudioMC requires the dataset-card per-rubric scorer in "
                "eval.scoring.audiomc; this module does not substitute a local metric"
            )
        else:
            raise ValueError(f"unknown benchmark {benchmark!r}")

    output: dict[str, Any] = {
        "schema": STREAM_SCHEMA,
        "num_conversations": len(predictions),
        "num_turns": sum(len(_stream_turns(row)) for row in predictions),
    }
    if wearable_rows:
        output["wearable_ai_convqa"] = _score_wearable_rows(wearable_rows, judge)
    if task_rows:
        output["omnimmi"] = {
            "tasks": {
                task: _score_omnimmi_task(task, rows, judge)
                for task, rows in sorted(task_rows.items())
            },
            "note": "Task metrics are heterogeneous and are intentionally not macro-averaged.",
        }
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out_json", type=Path, required=True)
    parser.add_argument(
        "--judge_endpoint",
        default="",
        help='Optional JSON endpoint, e.g. {"model":"openai/gpt-oss-20b","base_url":"http://127.0.0.1:8001/v1"}',
    )
    return parser


def main() -> None:
    """Run external benchmark scoring."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    endpoint = json.loads(args.judge_endpoint) if args.judge_endpoint else None
    if next(iter(_iter_jsonl(args.predictions)), None) is None:
        raise ValueError(f"prediction file is empty: {args.predictions}")
    metrics = score_streaming_predictions(args.predictions, endpoint)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    logger.info("wrote %s", args.out_json)
    logger.info("%s", json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
