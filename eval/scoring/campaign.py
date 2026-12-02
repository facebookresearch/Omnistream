#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score every dataset of a merged campaign (`eval.generate.campaign merge`) with its benchmark's grader.

The grader is selected by the campaign dataset name:

* `qivd`, `omnistream_single`: Grader A (`score_audioq_predictions`, `eval.grader.grade_answer`);
  metric `judge_a_accuracy` = accuracy over all rows.
* `convqa` (OmniStream-Bench multi-turn): the semantic grader (`score_convqa_predictions`,
  `eval.grader.SEMANTIC_SYSTEM`); metric `convqa_llm_judge_accuracy` = accuracy over all turns.
* `audiomc`: the AudioMC dataset-card rubric grader (`eval.scoring.audiomc`) at reasoning effort high,
  temperature 0, top_p 1 and 11,264 output tokens; metric `audiomc_dataset_card_rubric_gptoss20b_pass` =
  passed rubrics / expected rubrics.

All graders call the same OpenAI-compatible gpt-oss-20b endpoint (`--judge_b_base_url`; Grader A also
receives it as `--judge_a_endpoint`). Writes `<dataset>/metrics.json` and `score_summary.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.generate.campaign import load_campaign
from eval.scoring.audiomc import (
    OpenAICompatibleRubricJudge,
    score_audiomc_predictions,
)
from eval.scoring.multi_turn import score_convqa_predictions
from eval.scoring.single_turn import score_audioq_predictions


SUMMARY_SCHEMA = "multimodal_model_campaign_score/v1"
JUDGE_B_MAX_TOKENS = 11_264


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_record(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    if name in {"omnistream_single", "qivd"}:
        return {
            "metric_namespace": "judge_a_accuracy",
            "score": metrics["accuracy"],
            "expected": metrics["expected"],
            "scored": metrics["scored"],
        }
    if name == "convqa":
        return {
            "metric_namespace": "convqa_llm_judge_accuracy",
            "score": metrics["llm_judge_accuracy"],
            "expected": metrics["num_turns"],
            "scored": round(metrics["llm_judge_coverage"] * metrics["num_turns"]),
        }
    if name == "audiomc":
        overall = metrics["overall"]
        return {
            "metric_namespace": "audiomc_dataset_card_rubric_gptoss20b_pass",
            "score": overall["observed_pass_fraction_of_expected"],
            "expected": overall["expected_rubrics"],
            "scored": overall["judged_rubrics"],
        }
    raise ValueError(f"unsupported campaign dataset {name!r}")


def score_campaign(
    campaign_path: Path,
    result_root: Path,
    *,
    judge_a_endpoint: dict[str, Any] | None,
    judge_b_base_url: str,
    judge_model: str,
    workers: int,
) -> dict[str, Any]:
    """Score every campaign dataset and write `score_summary.json` under `result_root`."""
    campaign = load_campaign(campaign_path)
    generation_summary = json.loads(
        (result_root / "generation_summary.json").read_text(encoding="utf-8")
    )
    if generation_summary.get("schema") != "multimodal_model_campaign/v1":
        raise ValueError("generation summary has an incompatible schema")
    # Opt-in escape hatch for pilots: CAMPAIGN_ALLOW_LIMITED_SCORE=1 scores a --limit generation and
    # stamps the summary as limited so it can never be mistaken for a canonical full-set score.
    limited = generation_summary.get("canonical_complete") is not True
    if limited and os.environ.get("CAMPAIGN_ALLOW_LIMITED_SCORE") != "1":
        raise ValueError("refusing to score a limited/non-canonical generation")
    model_alias = str(generation_summary["model"])
    if not model_alias:
        raise ValueError("generation summary has no model alias")
    results: dict[str, Any] = {}

    os.environ["GPTOSS_URL"] = f"{judge_b_base_url.rstrip('/')}/chat/completions"
    os.environ["GPTOSS_MODEL"] = judge_model
    os.environ["GPTOSS_MAX_TOKENS"] = str(JUDGE_B_MAX_TOKENS)
    for dataset in campaign["datasets"]:
        name = str(dataset["name"])
        directory = result_root / name
        predictions = directory / "predictions.jsonl"
        if not predictions.is_file():
            raise FileNotFoundError(predictions)
        generated = generation_summary.get("datasets", {}).get(name, {})
        if int(generated.get("prediction_rows", -1)) != int(dataset["expected_rows"]):
            raise ValueError(f"{name} generation summary has incomplete coverage")
        source = Path(str(dataset["path"]))
        if generated.get("source_sha256") != _sha256(source):
            raise ValueError(f"{name} source changed after generation")
        if name in {"omnistream_single", "qivd"}:
            metrics = score_audioq_predictions(
                predictions,
                directory / "judge_a_per_sample.jsonl",
                judge_a_endpoint,
                expected_rows=int(dataset["expected_rows"]),
                workers=workers,
            )
            if metrics["status"] != "complete":
                raise RuntimeError(f"{name} Grader A coverage is incomplete")
        elif name == "convqa":
            metrics = score_convqa_predictions(
                predictions,
                directory / "semantic_judge_per_turn.jsonl",
                judge_a_endpoint,
                expected_conversations=int(dataset["expected_rows"]),
                workers=workers,
            )
            if metrics["status"] != "complete":
                raise RuntimeError("ConvQA grader coverage is incomplete")
        elif name == "audiomc":
            rubric_judge = OpenAICompatibleRubricJudge(
                base_url=judge_b_base_url,
                model=judge_model,
                api_key="EMPTY",
                timeout_s=600,
                max_output_tokens=JUDGE_B_MAX_TOKENS,
                max_tokens_field="max_tokens",
                temperature=0.0,
                top_p=1.0,
                reasoning_effort="high",
                retries=5,
            )
            metrics = score_audiomc_predictions(
                predictions,
                directory / "judge_b_per_rubric.jsonl",
                rubric_judge,
                workers=workers,
            )
            if metrics["status"] != "complete":
                raise RuntimeError("AudioMC Grader B coverage is incomplete")
        else:
            raise ValueError(f"unsupported campaign dataset {name!r}")
        metrics_path = directory / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        results[name] = {
            **_metric_record(name, metrics),
            "metrics": str(metrics_path),
        }

    summary = {
        "schema": SUMMARY_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_alias,
        "generation_summary": str(result_root / "generation_summary.json"),
        "generation_summary_sha256": _sha256(result_root / "generation_summary.json"),
        "judge_a_endpoint": judge_a_endpoint,
        "judge_b": {
            "base_url": judge_b_base_url,
            "model": judge_model,
            "max_tokens": JUDGE_B_MAX_TOKENS,
        },
        "benchmarks": results,
    }
    if limited:
        summary["limited"] = True
        summary["canonical_complete"] = False
        summary["score_kind"] = "LIMITED_PILOT_NOT_CANONICAL"
        summary["generation_limit"] = generation_summary.get("limit")
        summary["rows_scored"] = {str(d["name"]): int(d["expected_rows"]) for d in campaign["datasets"]}
        for name, record in results.items():
            record["limited"] = True
            record["rows_scored"] = summary["rows_scored"][name]
    (result_root / "score_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run campaign scoring."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--result_root", type=Path, required=True)
    parser.add_argument("--judge_a_endpoint", default="")
    parser.add_argument("--judge_b_base_url", required=True)
    parser.add_argument("--judge_model", default="openai/gpt-oss-20b")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    endpoint = json.loads(args.judge_a_endpoint) if args.judge_a_endpoint else None
    summary = score_campaign(
        args.campaign,
        args.result_root,
        judge_a_endpoint=endpoint,
        judge_b_base_url=args.judge_b_base_url,
        judge_model=args.judge_model,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
