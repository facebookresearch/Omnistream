#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score one run's EgoConv / OmniMMI (and optionally AudioMC) predictions with Grader B (gpt-oss-20b).

Reads `<results>/<benchmark>/predictions.jsonl`, runs the benchmark's Grader B scorer, re-reads its summary
through a strict reader, and writes `{"egoconv": <percent>, ...}` (one percentage per benchmark) plus a
provenance file with the components and grader settings. A benchmark is reported only when its summary is
complete, fully covered and graded over the expected denominator:

| key       | scorer (`eval.scoring.*`), prompt      | scalar (x 100)                          | denominator   |
|-----------|----------------------------------------|-----------------------------------------|---------------|
| `egoconv` | `streaming_judge`, `_INDOMAIN_PROMPT`  | `judge_b.turn_accuracy`                 | 4,415 turns   |
| `omnimmi` | `streaming_judge`, `_INDOMAIN_PROMPT`  | `judge_b.turn_accuracy`, SG + MD + SI   | 1,690 turns   |
| `audiomc` | `audiomc`, dataset-card rubric         | `overall.rubric_pass_rate_among_judged` | 1,712 rubrics |

The OmniMMI scalar is the turn-weighted (micro) accuracy pooled over SG + MD + SI only -- not a macro-average
over the three tasks and not an average over all six; AP / PA / PT keep their native metrics and are reported
alongside. QIVD and OmniStream-Bench are scored by the campaign scorer (`eval/scoring/campaign.py`), which
also produces the reported AudioMC number (with the same rubric grader and decoding as below).

Prerequisite: a gpt-oss-20b OpenAI-compatible endpoint (`eval/serve_grader.sh stream`), passed as
`--judge_b_url`.

Usage:
    python -m eval.scoring.streaming --run_id <run_id> --results ${OMNISTREAM_WORKSPACE}/results/<run_id> \
        --judge_b_url http://127.0.0.1:8911/v1 --out ${OMNISTREAM_WORKSPACE}/results/<run_id>/scores.json
    # preflight only: checks the endpoint and prediction files, grades nothing
    python -m eval.scoring.streaming ... --dry_run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omnistream.paths import repo

# Grader B decoding. 11,264 output tokens is the budget behind the reported results: gpt-oss
# reasoning-high shares the budget with its final verdict, and smaller budgets silently truncate rare
# long judgments.
JUDGE_B_MAX_OUTPUT_TOKENS = 11_264
JUDGE_B_WORKERS = 32

# Grader B (`eval.grader.grade_one`) already retries three times internally, so the semantic scorer
# adds none. AudioMC rubric calls have no inner retry and use five.
SEMANTIC_RETRIES = 0
AUDIOMC_RETRIES = 5

# Scorer modules, run as `python -m <module>`.
SEMANTIC_SCORER = "eval.scoring.streaming_judge"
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
    """Build the `eval.scoring.streaming_judge` invocation behind the reported results."""
    return [
        sys.executable,
        "-m",
        SEMANTIC_SCORER,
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


def build_arg_parser() -> argparse.ArgumentParser:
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


def main() -> int:
    """Grade one run and write its comparable per-benchmark scores."""
    args = build_arg_parser().parse_args()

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


if __name__ == "__main__":
    raise SystemExit(main())
