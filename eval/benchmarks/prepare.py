#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build evaluation manifests from the official benchmark releases.

    python -m eval.benchmarks.prepare --benchmark {qivd,wearable_ai,omnimmi,audiomc} \
        --annotations <official annotations> --media_root <media dir> --out_jsonl <manifest> --check_media

* qivd: `labels.json` + clip dir -> harness conversation rows (`eval.benchmarks.qivd`), evaluated by the
  campaign runner.
* wearable_ai (EgoConv), omnimmi: causal `omni_streaming_v1` conversations, evaluated by the streaming
  runner (`eval.generate.streaming`).
* audiomc: `omni_streaming_v1` audio-only conversations; the embedded audio is written under `--media_root`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from eval.benchmarks import (
    adapt_audiomc,
    adapt_omnimmi,
    adapt_qivd,
    adapt_wearable_convqa,
    canonical_omnimmi_task,
    iter_audiomc_rows,
    load_json_rows,
    OMNIMMI_FILES,
)

logger: logging.Logger = logging.getLogger(__name__)


def _omnimmi_rows(
    annotation_path: Path,
    tasks: list[str],
    media_root: Path,
    poll_interval_s: float,
) -> Iterable[dict[str, Any]]:
    """Yield normalized rows from one or more OmniMMI annotation files."""
    for task in tasks:
        path = (
            annotation_path / OMNIMMI_FILES[task]
            if annotation_path.is_dir()
            else annotation_path
        )
        if not path.exists():
            raise FileNotFoundError(path)
        for sample in adapt_omnimmi(
            task,
            load_json_rows(path),
            media_root,
            poll_interval_s=poll_interval_s,
        ):
            yield sample


def prepare(args: argparse.Namespace) -> dict[str, int]:
    """Normalize annotations and write a JSONL manifest."""
    if args.benchmark == "wearable_ai":
        if args.media_root is None:
            raise ValueError("--media_root is required for Wearable-AI")
        rows: Iterable[dict[str, Any]] = adapt_wearable_convqa(
            load_json_rows(args.annotations), args.media_root
        )
    elif args.benchmark == "omnimmi":
        if args.media_root is None:
            raise ValueError("--media_root is required for OmniMMI")
        if args.task.lower() == "all" and args.annotations.is_file():
            tasks = [
                task
                for task, filename in OMNIMMI_FILES.items()
                if filename == args.annotations.name
            ]
            if not tasks:
                raise ValueError(
                    "--task is required when --annotations is one nonstandard JSON file"
                )
        else:
            tasks = (
                sorted(OMNIMMI_FILES)
                if args.task.lower() == "all"
                else [canonical_omnimmi_task(args.task)]
            )
        rows = _omnimmi_rows(
            args.annotations,
            tasks,
            args.media_root,
            args.poll_interval_s,
        )
    elif args.benchmark == "qivd":
        if args.media_root is None:
            raise ValueError("--media_root (the QIVD videos/ directory) is required for QIVD")
        rows = adapt_qivd(load_json_rows(args.annotations), args.media_root)
    else:
        media_root = args.media_root or args.out_jsonl.parent / "audiomc_media"
        source_root = (
            args.annotations if args.annotations.is_dir() else args.annotations.parent
        )
        rows = adapt_audiomc(
            iter_audiomc_rows(
                args.annotations,
                parquet_batch_size=args.parquet_batch_size,
            ),
            media_root,
            source_root=source_root,
        )

    if args.limit:
        rows = itertools.islice(rows, args.limit)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    samples = 0
    turns = 0
    missing_media = 0
    with args.out_jsonl.open("w", encoding="utf-8") as writer:
        for sample in rows:
            if args.check_media:
                media_paths = (
                    sample.get("audio_paths") or sample.get("videos") or [sample.get("video_path")]
                )
                missing_media += sum(
                    1
                    for path in media_paths
                    if not path or not Path(str(path)).exists()
                )
            writer.write(json.dumps(sample, ensure_ascii=False) + "\n")
            samples += 1
            turns += len(sample["turns"]) if "turns" in sample else 1
    summary = {
        "samples": samples,
        "turns": turns,
        "missing_media": missing_media,
    }
    logger.info("wrote %s: %s", args.out_jsonl, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=["qivd", "wearable_ai", "omnimmi", "audiomc"],
        required=True,
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help=(
            "QIVD labels.json, Wearable-AI EgoConv JSONL, OmniMMI annotation JSON or directory, "
            "or AudioMC parquet/JSONL."
        ),
    )
    parser.add_argument(
        "--media_root",
        type=Path,
        help=(
            "Benchmark media root: QIVD videos/, EgoConv video directory, OmniMMI repository root "
            "(videos/, optional clips/), or the AudioMC audio output directory (default: an "
            "audiomc_media directory beside --out_jsonl)."
        ),
    )
    parser.add_argument("--out_jsonl", type=Path, required=True)
    parser.add_argument("--task", default="all", help="OmniMMI task or 'all'.")
    parser.add_argument("--poll_interval_s", type=float, default=5.0)
    parser.add_argument(
        "--parquet_batch_size",
        type=int,
        default=1,
        help="AudioMC rows decoded per parquet batch; 1 minimizes peak memory.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--check_media", action="store_true")
    return parser


def main() -> None:
    """Run benchmark normalization."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    prepare(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
