#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Grade EgoConv / OmniMMI predictions with Grader B and write their `score_summary.json`.

The streaming runner leaves `results/<run_id>/<benchmark>/predictions.jsonl`; this script turns it into
`results/<run_id>/<benchmark>/score_summary.json` in the `omnistream_bench_score/v1` shape that the campaign
benchmarks use too. It runs the Grader B invocation of `eval.scoring.streaming` (`eval.scoring.streaming_judge`
at reasoning_effort=high, temperature 0, top_p 1, 11,264 output tokens, one cached verdict per turn, plus the
verdict-only repair pass) and its strict reader, so the two cannot drift. Before a single turn is sent, the
grader's `_INDOMAIN_PROMPT` (`eval.grader`) is hashed and compared with the prompt behind the
reported results.

The Grader B endpoint comes from `--judge_b_url` or, failing that, from an endpoint file (`{"endpoint": URL}`,
written for example by `eval/slurm/resolve_grader.sh`).

Usage:
    python -m eval.scoring.streaming_summary --run_id <run_id> --benchmarks egoconv,omnimmi \
        --judge_b_url http://HOST:8911/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval import grader as graders
from eval.scoring import streaming as saj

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
        raise saj.ScoreError(f"no {predictions}")
    rows = saj.count_rows(predictions)
    if rows != spec.expected_rows:
        raise saj.ScoreError(
            f"{predictions} has {rows} rows, expected {spec.expected_rows}"
        )
    command = saj.judge_b_semantic_command(
        predictions,
        out_dir,
        judge_url,
        judge_model,
        workers,
    )
    if dry_run:
        return {"score_percent": None, "dry_run_command": command}
    saj.log(f"[{spec.key}] judging {rows} rows against {judge_url}")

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
            saj.run_scorer(command, log_path)
            break
        except saj.ScoreError:
            if attempt == 2:
                raise
            saj.log(
                f"[{spec.key}] incomplete coverage; re-running to repair cached errors"
            )

    result = saj.read_semantic_summary(spec, summary_path)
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


def build_arg_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--workers", type=int, default=saj.JUDGE_B_WORKERS)
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> int:
    """Grade every requested streaming benchmark for one run and write its score files."""
    args = build_arg_parser().parse_args()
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
    if not args.dry_run and not saj.endpoint_is_up(judge_url):
        raise SystemExit(f"Grader B endpoint {judge_url} did not answer GET /models")
    digest = assert_published_judge()
    saj.log(f"judge={judge_url} prompt_sha256={digest[:16]}... (matches the reported results)")

    results_root_value = args.results_root or os.path.join(
        os.environ.get("OMNISTREAM_WORKSPACE") or "", "results"
    )
    if not args.results_root and not os.environ.get("OMNISTREAM_WORKSPACE"):
        raise SystemExit("pass --results_root or set OMNISTREAM_WORKSPACE")
    results_root = Path(results_root_value) / args.run_id
    failures: list[str] = []
    for benchmark in benchmarks:
        spec = saj.BENCHMARKS[benchmark]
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
        except (saj.ScoreError, OSError, json.JSONDecodeError) as error:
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


if __name__ == "__main__":
    raise SystemExit(main())
