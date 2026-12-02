#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""EgoConv / OmniMMI scoring: native metrics, Grader B and the score files, as subcommands of one module.

    python -m eval.scoring.streaming metrics --predictions P --out_json metrics.json
    python -m eval.scoring.streaming grade --predictions P --cache_jsonl C --out_json judge_b_summary.json \
        --base_url URL --model NAME --repair_cached_errors
    python -m eval.scoring.streaming summary --run_id <run_id> --benchmarks egoconv,omnimmi --judge_b_url URL
    python -m eval.scoring.streaming scores --run_id <run_id> --results ${OMNISTREAM_WORKSPACE}/results/<run_id> \
        --judge_b_url URL --out ${OMNISTREAM_WORKSPACE}/results/<run_id>/scores.json [--dry_run]

1. Native metrics (`score_streaming_predictions`, `metrics`). Wearable-AI EgoConv: the starter kit's sentence BLEU
   (plus an optional semantic grader). OmniMMI: AP choice accuracy, PT silence accuracy, PA first-alert accuracy,
   and SG/MD/SI exact-match / token-F1 diagnostics (plus an optional semantic grader). These are diagnostics
   written to `metrics.json` by the streaming protocol and embedded as `native_metrics` by `grade`.

2. Grader B (`score_judge_b_predictions`, `grade`). Grader B is `eval.grader.grade_one`: the QIVD grader's
   factual-consistency prompt adapted to streaming (`_INDOMAIN_PROMPT`: question, reference and predicted answer;
   silence is graded symmetrically against the reference), at reasoning effort high, temperature 0, top_p 1.
   Every EgoConv turn and every OmniMMI SG / MD / SI turn gets one cached verdict; OmniMMI AP / PA / PT keep their
   native metrics. `--repair_cached_errors` re-asks verdicts that are cached as errors (truncated reasoning) with
   a verdict-only, low-reasoning prompt and records the repair. Writes `judge_b_summary.json` with
   `judge_b.turn_accuracy` (pooled over all graded turns: the EgoConv score, and for OmniMMI the score pooled over
   SG + MD + SI) and per-group accuracies.

4. Score files (`score_one`, `publish`, `summary`; called by `python -m eval.run`). Runs the Grader B invocation
   of `grade` (11,264 output tokens, one cached verdict per turn, plus the verdict-only repair pass) and reads its
   summary back through the strict reader of 3. Before a single turn is sent, `eval.grader._INDOMAIN_PROMPT` is
   hashed and compared with the prompt behind the reported results. Writes
   `results/<run_id>/<benchmark>/score_summary.json` in the `omnistream_bench_score/v1` shape that the campaign
   benchmarks use too. The endpoint comes from `--judge_b_url` or from an endpoint file (`{"endpoint": URL}`,
   written for example by `eval/slurm/resolve_grader.sh`).

3. Run scores (`score_benchmark`, `scores`). Reads `<results>/<benchmark>/predictions.jsonl`, runs the
   benchmark's scorer, re-reads its summary through a strict reader, and writes `{"egoconv": <percent>, ...}`
   (one percentage per benchmark) plus a provenance file with the components and grader settings. A benchmark is
   reported only when its summary is complete, fully covered and graded over the expected denominator:

   | key       | scorer, prompt                              | scalar (x 100)                          | denominator   |
   |-----------|---------------------------------------------|-----------------------------------------|---------------|
   | `egoconv` | `grade`, `_INDOMAIN_PROMPT`                 | `judge_b.turn_accuracy`                 | 4,415 turns   |
   | `omnimmi` | `grade`, `_INDOMAIN_PROMPT`                 | `judge_b.turn_accuracy`, SG + MD + SI   | 1,690 turns   |
   | `audiomc` | `eval.scoring.audiomc`, dataset-card rubric | `overall.rubric_pass_rate_among_judged` | 1,712 rubrics |

   The OmniMMI scalar is the turn-weighted (micro) accuracy pooled over SG + MD + SI only -- not a macro-average
   over the three tasks and not an average over all six; AP / PA / PT keep their native metrics and are reported
   alongside. QIVD and OmniStream-Bench are scored by the campaign scorer (`eval/scoring/campaign.py`), which also
   produces the reported AudioMC number (with the same rubric grader and decoding). `--dry_run` checks the
   endpoint and prediction files and grades nothing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

from eval import grader as graders
from eval.benchmarks.common import STREAM_SCHEMA, iter_jsonl
from eval.grader import SemanticJudge
from omnistream.paths import repo

logger: logging.Logger = logging.getLogger(__name__)


# =========================================================================================================
# 1. Native metrics (subcommand `metrics`)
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


def build_metrics_arg_parser() -> argparse.ArgumentParser:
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


def metrics_main(argv: list[str] | None = None) -> None:
    """Run external benchmark scoring (subcommand `metrics`)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_metrics_arg_parser().parse_args(argv)
    endpoint = json.loads(args.judge_endpoint) if args.judge_endpoint else None
    if next(iter(_iter_jsonl(args.predictions)), None) is None:
        raise ValueError(f"prediction file is empty: {args.predictions}")
    metrics = score_streaming_predictions(args.predictions, endpoint)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    logger.info("wrote %s", args.out_json)
    logger.info("%s", json.dumps(metrics, indent=2, sort_keys=True))


# =========================================================================================================
# 2. Grader B (subcommand `grade`)
# =========================================================================================================

SCHEMA = "external_judge_b_score_v1"
PROMPT_VARIANT = "grader._INDOMAIN_PROMPT"
REPAIR_PROMPT_VARIANT = "grader._INDOMAIN_PROMPT.verdict_only_retry"
REPAIR_MAX_TOKENS = 4096
REPAIR_ATTEMPTS = 3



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


def build_grade_arg_parser() -> argparse.ArgumentParser:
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


def grade_main(argv: list[str] | None = None) -> None:
    """Run cached Grader B scoring (subcommand `grade`)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_grade_arg_parser().parse_args(argv)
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


# =========================================================================================================
# 3. Run scores (subcommand `scores`) and the strict summary readers
# =========================================================================================================

# Grader B decoding. 11,264 output tokens is the budget behind the reported results: gpt-oss
# reasoning-high shares the budget with its final verdict, and smaller budgets silently truncate rare
# long judgments.
JUDGE_B_MAX_OUTPUT_TOKENS = 11_264
JUDGE_B_WORKERS = 32

# Grader B (`eval.grader.grade_one`) already retries three times internally, so the semantic scorer
# adds none. AudioMC rubric calls have no inner retry and use five.
SEMANTIC_RETRIES = 0
AUDIOMC_RETRIES = 5

# Scorer modules, run as `python -m <module>` (Grader B: the `grade` subcommand of this module).
SEMANTIC_SCORER = "eval.scoring.streaming"
AUDIOMC_SCORER = "eval.scoring.audiomc"


@dataclass(frozen=True)
class Benchmark:
    """Describe how one benchmark is scored and what a comparable scalar looks like.

    `expected_rows` and `expected_units` are the benchmark denominators; a run that grades a different
    number of items is not comparable, so the scalar is withheld rather than reported.
    """

    # Benchmark key: the results subdirectory name and the key in the output score map.
    key: str

    # Prediction rows the run must have generated (conversations for the streaming benchmarks).
    expected_rows: int

    # Graded units behind the scalar, and their name: turns for EgoConv / OmniMMI, rubrics for AudioMC.
    expected_units: int
    unit: str

    # How the scalar is derived, in words. Copied into the provenance file verbatim.
    aggregation: str

    # Judge-B semantic groups that must be present and complete. Empty for AudioMC.
    required_groups: frozenset[str] = field(default_factory=frozenset)


BENCHMARKS: dict[str, Benchmark] = {
    "audiomc": Benchmark(
        key="audiomc",
        expected_rows=452,
        expected_units=1712,
        unit="rubrics",
        aggregation=(
            "overall.rubric_pass_rate_among_judged x 100; every rubric graded independently with "
            "the Hugging Face dataset-card prompt; generation failures stay in the denominator and "
            "fail deterministically"
        ),
    ),
    "omnimmi": Benchmark(
        key="omnimmi",
        expected_rows=1400,
        expected_units=1690,
        unit="turns",
        aggregation=(
            "judge_b.turn_accuracy x 100 -- turn-weighted (micro) accuracy pooled over SG + MD + SI "
            "only. NOT a macro-average over the three tasks and NOT an average over all six. "
            "AP / PA / PT keep their native metrics and are excluded from the scalar"
        ),
        required_groups=frozenset({"omnimmi:MD", "omnimmi:SG", "omnimmi:SI"}),
    ),
    "egoconv": Benchmark(
        key="egoconv",
        expected_rows=700,
        expected_units=4415,
        unit="turns",
        aggregation="judge_b.turn_accuracy x 100 -- turn-weighted accuracy over all 4,415 EgoConv turns",
        required_groups=frozenset({"wearable_ai_convqa"}),
    ),
}

# The grader, spelled out for the provenance file.
JUDGE_NOTE = (
    "Grader B: gpt-oss-20b served locally by vLLM, reasoning_effort=high, temperature=0, top_p=1. EgoConv / "
    "OmniMMI turns use eval.grader._INDOMAIN_PROMPT; AudioMC uses the dataset-card rubric prompt."
)


def log(message: str) -> None:
    """Write one progress line to stderr so stdout stays parseable."""
    print(message, file=sys.stderr, flush=True)


class ScoreError(RuntimeError):
    """Raised when a benchmark cannot produce a comparable scalar."""


def endpoint_is_up(base_url: str, timeout_s: float = 10.0) -> bool:
    """Return whether an OpenAI-compatible endpoint answers `GET {base_url}/models`."""
    request = urllib.request.Request(f"{base_url.rstrip('/')}/models")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def module_env() -> dict[str, str]:
    """Environment of the scorer subprocesses: the repository root first on PYTHONPATH."""
    env = dict(os.environ)
    root = str(repo())
    parts = [part for part in env.get("PYTHONPATH", "").split(":") if part]
    if root not in parts:
        env["PYTHONPATH"] = ":".join([root] + parts)
    return env


def count_rows(path: Path) -> int:
    """Return the number of non-empty JSONL rows in `path`."""
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def run_scorer(command: list[str], log_path: Path) -> None:
    """Run one scorer subprocess, tee its output to `log_path`, and raise on a non-zero exit."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as writer:
        writer.write(f"\n$ {' '.join(command)}\n")
        writer.flush()
        completed = subprocess.run(
            command, stdout=writer, stderr=subprocess.STDOUT, check=False, env=module_env()
        )
    if completed.returncode != 0:
        raise ScoreError(f"scorer exited {completed.returncode}; see {log_path}")


def judge_b_semantic_command(
    predictions: Path,
    out_dir: Path,
    base_url: str,
    model: str,
    workers: int,
) -> list[str]:
    """Build the Grader B invocation (subcommand `grade`) behind the reported results."""
    return [
        sys.executable,
        "-m",
        SEMANTIC_SCORER,
        "grade",
        "--predictions",
        str(predictions),
        "--cache_jsonl",
        str(out_dir / "judge_b_per_turn.jsonl"),
        "--out_json",
        str(out_dir / "judge_b_summary.json"),
        "--base_url",
        base_url,
        "--model",
        model,
        "--max_output_tokens",
        str(JUDGE_B_MAX_OUTPUT_TOKENS),
        "--retries",
        str(SEMANTIC_RETRIES),
        "--workers",
        str(workers),
        "--repair_cached_errors",
    ]


def judge_b_audiomc_command(
    predictions: Path,
    out_dir: Path,
    base_url: str,
    model: str,
    workers: int,
) -> list[str]:
    """Build the `eval.scoring.audiomc` invocation with the Grader B decoding."""
    return [
        sys.executable,
        "-m",
        AUDIOMC_SCORER,
        "--predictions",
        str(predictions),
        "--cache_jsonl",
        str(out_dir / "judge_b_per_rubric.jsonl"),
        "--out_json",
        str(out_dir / "judge_b_summary.json"),
        "--base_url",
        base_url,
        "--model",
        model,
        "--workers",
        str(workers),
        "--temperature",
        "0",
        "--top_p",
        "1",
        "--reasoning_effort",
        "high",
        "--retries",
        str(AUDIOMC_RETRIES),
        "--max_output_tokens",
        str(JUDGE_B_MAX_OUTPUT_TOKENS),
        "--max_tokens_field",
        "max_tokens",
    ]


def read_semantic_summary(spec: Benchmark, summary_path: Path) -> dict[str, Any]:
    """Extract the comparable scalar and its components from one `judge_b_summary.json`."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        raise ScoreError(
            f"{summary_path} status={summary.get('status')!r}; partial runs are not comparable"
        )
    metrics = summary.get("judge_b") or {}
    coverage = float(metrics.get("judge_coverage", 0.0))
    if coverage != 1.0:
        raise ScoreError(f"{summary_path} judge coverage is {coverage}, not 1.0")
    groups = metrics.get("groups") or {}
    if set(groups) != set(spec.required_groups):
        raise ScoreError(
            f"{summary_path} groups {sorted(groups)} != {sorted(spec.required_groups)}"
        )
    judged = int(metrics.get("judged_turns") or 0)
    if judged != spec.expected_units:
        raise ScoreError(
            f"{summary_path} judged {judged} turns, the benchmark denominator is {spec.expected_units}"
        )
    accuracy = metrics.get("turn_accuracy")
    if accuracy is None:
        raise ScoreError(f"{summary_path} has no turn_accuracy")

    components = {
        group: {
            "turn_accuracy_percent": 100.0 * float(values["turn_accuracy"]),
            "turns": int(values["expected_turns"]),
        }
        for group, values in sorted(groups.items())
    }
    detail: dict[str, Any] = {
        "components": components,
        "repaired_turns": int(metrics.get("repaired_turns") or 0),
        "judged_units": judged,
    }
    if spec.key == "omnimmi":
        # AP / PA / PT are reported alongside the scalar but are deliberately not folded into it.
        tasks = (
            (summary.get("native_metrics") or {}).get("omnimmi", {}).get("tasks", {})
        )
        detail["native_tasks_not_in_scalar"] = {
            "AP_choice_accuracy_percent": 100.0
            * float(tasks.get("AP", {}).get("choice_accuracy", 0.0)),
            "PA_first_alert_accuracy_percent": 100.0
            * float(tasks.get("PA", {}).get("first_alert_accuracy", 0.0)),
            "PT_silence_accuracy_percent": 100.0
            * float(tasks.get("PT", {}).get("silence_accuracy", 0.0)),
        }
    return {"score_percent": 100.0 * float(accuracy), **detail}


def read_audiomc_summary(spec: Benchmark, summary_path: Path) -> dict[str, Any]:
    """Extract the comparable rubric pass rate and its per-axis components."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        raise ScoreError(
            f"{summary_path} status={summary.get('status')!r}; partial runs are not comparable"
        )
    overall = summary.get("overall") or {}
    coverage = float(overall.get("judge_coverage", 0.0))
    if coverage != 1.0:
        raise ScoreError(f"{summary_path} judge coverage is {coverage}, not 1.0")
    judged = int(overall.get("judged_rubrics") or 0)
    if judged != spec.expected_units:
        raise ScoreError(
            f"{summary_path} judged {judged} rubrics, the benchmark denominator is {spec.expected_units}"
        )
    rate = overall.get("rubric_pass_rate_among_judged")
    if rate is None:
        raise ScoreError(f"{summary_path} has no overall.rubric_pass_rate_among_judged")
    axes = {
        axis: 100.0 * float(values["rubric_pass_rate_among_judged"])
        for axis, values in sorted((summary.get("by_axis") or {}).items())
    }
    return {
        "score_percent": 100.0 * float(rate),
        "components": {"axis_pass_rate_percent": axes},
        "judged_units": judged,
    }


def score_benchmark(spec: Benchmark, args: argparse.Namespace) -> dict[str, Any]:
    """Grade one benchmark for the run and return its scalar plus provenance.

    Raises:
        ScoreError: when the run's outputs are missing, incomplete, or graded against a denominator
            that differs from the benchmark's.
    """
    out_dir = Path(args.results) / spec.key
    if not out_dir.is_dir():
        raise ScoreError(f"no results directory at {out_dir}")

    """
    Step 1: normalized predictions with the benchmark's exact row count.
    """
    predictions = out_dir / "predictions.jsonl"
    if not predictions.is_file():
        raise ScoreError(f"no {predictions}")
    rows = count_rows(predictions)
    if rows != spec.expected_rows:
        raise ScoreError(
            f"{predictions} has {rows} rows, expected {spec.expected_rows}"
        )

    """
    Step 2: run the benchmark's scorer, then re-read its summary through the strict readers above.
    """
    scorer_name = AUDIOMC_SCORER if spec.key == "audiomc" else SEMANTIC_SCORER
    build = (
        judge_b_audiomc_command if spec.key == "audiomc" else judge_b_semantic_command
    )
    command = build(
        predictions, out_dir, args.judge_b_url, args.judge_b_model, args.workers
    )
    if args.dry_run:
        return {"score_percent": None, "dry_run_command": command}
    log(f"[{spec.key}] judging {rows} rows with {scorer_name}")
    run_scorer(command, out_dir / "judge_b_scorer.log")

    summary_path = out_dir / "judge_b_summary.json"
    reader = read_audiomc_summary if spec.key == "audiomc" else read_semantic_summary
    result = reader(spec, summary_path)
    result["summary"] = str(summary_path)
    return result


def preflight(specs: list[Benchmark], args: argparse.Namespace) -> list[str]:
    """Return every reason the requested benchmarks cannot be scored comparably."""
    problems: list[str] = []
    if not specs:
        return problems
    if not args.judge_b_url:
        problems.append(
            "--judge_b_url is required: the scores are gpt-oss-20b Grader B numbers and no other grader is "
            "comparable to them"
        )
    elif not args.skip_endpoint_check and not endpoint_is_up(args.judge_b_url):
        problems.append(
            f"Grader B endpoint {args.judge_b_url} did not answer GET /models. Serve gpt-oss-20b "
            "before scoring (eval/serve_grader.sh stream)"
        )
    return problems


def build_scores_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run_id", required=True, help="run name, recorded in the provenance file")
    parser.add_argument(
        "--results",
        required=True,
        help="per-run results root holding one directory per benchmark",
    )
    parser.add_argument(
        "--out", required=True, help="output path for the flat {benchmark: percent} map"
    )
    parser.add_argument(
        "--out_detail",
        default="",
        help="provenance file with components and grader settings; defaults to <out>.provenance.json",
    )
    parser.add_argument(
        "--benchmarks",
        default="egoconv,omnimmi",
        help="comma-separated subset of " + ",".join(BENCHMARKS),
    )
    parser.add_argument(
        "--judge_b_url",
        default="",
        help="OpenAI-compatible gpt-oss-20b base URL, e.g. .../v1",
    )
    parser.add_argument("--judge_b_model", default="gptoss")
    parser.add_argument("--workers", type=int, default=JUDGE_B_WORKERS)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="preflight and print commands without judging",
    )
    parser.add_argument(
        "--skip_endpoint_check",
        action="store_true",
        help="skip the Grader B /models probe (for hosts where the endpoint is reachable only from a compute node)",
    )
    return parser


def scores_main(argv: list[str] | None = None) -> int:
    """Grade one run and write its comparable per-benchmark scores (subcommand `scores`)."""
    args = build_scores_arg_parser().parse_args(argv)

    unknown = [
        name
        for name in args.benchmarks.split(",")
        if name.strip() and name.strip() not in BENCHMARKS
    ]
    if unknown:
        raise SystemExit(f"unknown benchmark(s): {', '.join(unknown)}")
    specs = [
        BENCHMARKS[name.strip()] for name in args.benchmarks.split(",") if name.strip()
    ]

    problems = preflight(specs, args)
    if problems:
        for problem in problems:
            log(f"PREFLIGHT FAIL {problem}")
        return 2

    scores: dict[str, float] = {}
    detail: dict[str, Any] = {}
    unresolved: dict[str, str] = {}
    for spec in specs:
        try:
            result = score_benchmark(spec, args)
        except (ScoreError, OSError, json.JSONDecodeError) as error:
            unresolved[spec.key] = str(error)
            log(f"[{spec.key}] UNRESOLVED {error}")
            continue
        value = result.get("score_percent")
        if value is not None:
            scores[spec.key] = round(float(value), 2)
        detail[spec.key] = {
            **result,
            "judge_note": JUDGE_NOTE,
            "aggregation": spec.aggregation,
            "expected_units": spec.expected_units,
            "unit": spec.unit,
        }
        if value is not None:
            log(f"[{spec.key}] {value:.2f}%")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    detail_path = (
        Path(args.out_detail)
        if args.out_detail
        else out.with_suffix(out.suffix + ".provenance.json")
    )
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "results": str(args.results),
                "judge_b_url": args.judge_b_url,
                "judge_b_model": args.judge_b_model,
                "judge_b_max_output_tokens": JUDGE_B_MAX_OUTPUT_TOKENS,
                "benchmarks": detail,
                "unresolved": unresolved,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"run={args.run_id} scored={len(scores)} {scores}")
    if unresolved:
        print(f"run={args.run_id} UNRESOLVED: {', '.join(sorted(unresolved))}")
    return 0


# =========================================================================================================
# 4. Score files (subcommand `summary`)
# =========================================================================================================

METRIC_NAMESPACE = "judge_b_gptoss20b_indomain_semantic_accuracy"
STREAM_BENCHMARKS = ("egoconv", "omnimmi")

# sha256 of `eval.grader._INDOMAIN_PROMPT`, the prompt behind the reported EgoConv and OmniMMI
# results. A grader whose prompt hashes to anything else is a different instrument.
PUBLISHED_PROMPT_SHA256 = (
    "27ee5f0749db43c70dbd6fa8aaba5bafa6424b1a7337043489081bef29e313a6"
)


def assert_published_judge() -> str:
    """Return the grader's prompt hash, refusing anything but the published Grader B prompt."""
    digest = hashlib.sha256(str(graders._INDOMAIN_PROMPT).encode("utf-8")).hexdigest()
    if digest != PUBLISHED_PROMPT_SHA256:
        raise SystemExit(
            f"eval.grader._INDOMAIN_PROMPT sha256={digest} != published "
            f"{PUBLISHED_PROMPT_SHA256}; this is not the judge behind the reported results"
        )
    return digest


def score_one(
    spec: Any,
    out_dir: Path,
    judge_url: str,
    judge_model: str,
    workers: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Run the Grader B command over one prediction file and read its summary back strictly."""
    predictions = out_dir / "predictions.jsonl"
    if not predictions.is_file():
        raise ScoreError(f"no {predictions}")
    rows = count_rows(predictions)
    if rows != spec.expected_rows:
        raise ScoreError(
            f"{predictions} has {rows} rows, expected {spec.expected_rows}"
        )
    command = judge_b_semantic_command(
        predictions,
        out_dir,
        judge_url,
        judge_model,
        workers,
    )
    if dry_run:
        return {"score_percent": None, "dry_run_command": command}
    log(f"[{spec.key}] judging {rows} rows against {judge_url}")

    """
    `--repair_cached_errors` only repairs verdicts that are ALREADY cached as errors, so a turn
    whose reasoning-high output truncates on its first attempt cannot be repaired in the same
    pass -- the run ends at coverage < 1 and the scorer exits non-zero. Running the identical
    command again lets the second pass see the cached error and issue the logged verdict-only retry.
    Retry once, then insist on complete coverage.
    """
    log_path = out_dir / "judge_b_publish.log"
    summary_path = out_dir / "judge_b_summary.json"
    for attempt in (1, 2):
        try:
            run_scorer(command, log_path)
            break
        except ScoreError:
            if attempt == 2:
                raise
            log(
                f"[{spec.key}] incomplete coverage; re-running to repair cached errors"
            )

    result = read_semantic_summary(spec, summary_path)
    result["summary"] = str(summary_path)
    return result


def publish(
    run_id: str,
    benchmark: str,
    out_dir: Path,
    result: dict[str, Any],
    spec: Any,
) -> Path:
    """Write one `omnistream_bench_score/v1` file next to the predictions it scores."""
    generation_path = out_dir / "generation_summary.json"
    generation = (
        json.loads(generation_path.read_text(encoding="utf-8"))
        if generation_path.is_file()
        else {}
    )
    percent = float(result["score_percent"])
    # A genuine sub-1% score cannot happen for a working model on these benchmarks -- it means
    # the run is broken, so refuse to write it.
    if percent <= 1.0:
        raise SystemExit(
            f"{run_id}/{benchmark} scored {percent:.4f}% -- implausible, refusing to publish"
        )
    payload = {
        "schema": "omnistream_bench_score/v1",
        "benchmark": benchmark,
        "campaign_dataset": benchmark,
        "score_percent": round(percent, 4),
        "score_fraction": percent / 100.0,
        "metric_namespace": METRIC_NAMESPACE,
        "expected": spec.expected_units,
        "scored": int(result["judged_units"]),
        "model": generation.get("alias", run_id),
        "model_registry_name": generation.get("model_registry_name", ""),
        "adapter": generation.get("adapter", ""),
        "campaign_result_root": str(out_dir),
        "campaign_score_summary": str(result["summary"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    target = out_dir / "score_summary.json"
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def build_summary_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run_id", required=True, help="run name: scores <results_root>/<run_id>/<benchmark>/")
    parser.add_argument("--benchmarks", default=",".join(STREAM_BENCHMARKS))
    parser.add_argument(
        "--results_root",
        default="",
        help="results root (default: ${OMNISTREAM_WORKSPACE}/results)",
    )
    parser.add_argument("--judge_b_url", default="")
    parser.add_argument(
        "--judge_b_endpoint_file",
        default="",
        help='JSON file {"endpoint": URL} used when --judge_b_url is empty',
    )
    parser.add_argument("--judge_b_model", default="gptoss")
    parser.add_argument("--workers", type=int, default=JUDGE_B_WORKERS)
    parser.add_argument("--dry_run", action="store_true")
    return parser


def summary_main(argv: list[str] | None = None) -> int:
    """Grade every requested streaming benchmark for one run and write its score files (subcommand `summary`)."""
    args = build_summary_arg_parser().parse_args(argv)
    benchmarks = [name.strip() for name in args.benchmarks.split(",") if name.strip()]
    unknown = [name for name in benchmarks if name not in STREAM_BENCHMARKS]
    if unknown:
        raise SystemExit(f"unknown streaming benchmark(s): {unknown}")

    if args.judge_b_url:
        judge_url = args.judge_b_url
    elif args.judge_b_endpoint_file:
        judge_url = str(
            json.loads(Path(args.judge_b_endpoint_file).read_text(encoding="utf-8"))["endpoint"]
        )
    else:
        raise SystemExit("pass --judge_b_url (or --judge_b_endpoint_file)")
    if not args.dry_run and not endpoint_is_up(judge_url):
        raise SystemExit(f"Grader B endpoint {judge_url} did not answer GET /models")
    digest = assert_published_judge()
    log(f"judge={judge_url} prompt_sha256={digest[:16]}... (matches the reported results)")

    results_root_value = args.results_root or os.path.join(
        os.environ.get("OMNISTREAM_WORKSPACE") or "", "results"
    )
    if not args.results_root and not os.environ.get("OMNISTREAM_WORKSPACE"):
        raise SystemExit("pass --results_root or set OMNISTREAM_WORKSPACE")
    results_root = Path(results_root_value) / args.run_id
    failures: list[str] = []
    for benchmark in benchmarks:
        spec = BENCHMARKS[benchmark]
        out_dir = results_root / benchmark
        try:
            result = score_one(
                spec,
                out_dir,
                judge_url,
                args.judge_b_model,
                args.workers,
                args.dry_run,
            )
        except (ScoreError, OSError, json.JSONDecodeError) as error:
            failures.append(f"{benchmark}: {error}")
            print(f"[{args.run_id}/{benchmark}] UNRESOLVED {error}", file=sys.stderr)
            continue
        if args.dry_run:
            print(f"[{args.run_id}/{benchmark}] dry-run {result['dry_run_command']}")
            continue
        target = publish(args.run_id, benchmark, out_dir, result, spec)
        percent = float(result["score_percent"])
        print(f"[{args.run_id}/{benchmark}] {percent:.2f}% -> {target}")
    if failures:
        print(f"UNRESOLVED {args.run_id}: {'; '.join(failures)}", file=sys.stderr)
        return 1
    return 0


# =========================================================================================================
# Command line
# =========================================================================================================

COMMANDS = {"metrics": metrics_main, "grade": grade_main, "summary": summary_main, "scores": scores_main}


def main(argv: list[str] | None = None) -> int | None:
    """Run one subcommand (`metrics`, `grade`, `summary` or `scores`) with the remaining arguments."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python -m eval.scoring.streaming {{{','.join(COMMANDS)}}} [options]", file=sys.stderr)
        return 2
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
