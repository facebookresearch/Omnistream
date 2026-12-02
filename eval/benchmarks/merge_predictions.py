#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Merge deterministic external benchmark shards and verify conversation coverage."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from eval.benchmarks.common import iter_jsonl

logger: logging.Logger = logging.getLogger(__name__)


def _key(row: dict[str, Any]) -> str:
    """Return the stable conversation identity for a manifest or prediction row."""
    key = str(row.get("conversation_id") or row.get("video_path") or "")
    if not key:
        raise ValueError("row has no conversation_id or video_path")
    return key


def merge(
    manifest: Path,
    inputs: list[Path],
    output: Path,
) -> dict[str, int]:
    """Merge shards in manifest order and reject missing or duplicate predictions."""
    manifest_rows = list(iter_jsonl(manifest))
    expected = [_key(row) for row in manifest_rows]
    if len(expected) != len(set(expected)):
        raise ValueError("manifest contains duplicate conversation identities")

    predictions: dict[str, dict[str, Any]] = {}
    for path in inputs:
        for row in iter_jsonl(path):
            key = _key(row)
            if key in predictions:
                raise ValueError(f"duplicate prediction for {key}")
            predictions[key] = row
    expected_set = set(expected)
    missing = [key for key in expected if key not in predictions]
    unexpected = sorted(set(predictions) - expected_set)
    if missing or unexpected:
        raise ValueError(
            f"prediction coverage mismatch: missing={len(missing)} "
            f"unexpected={len(unexpected)}; examples={missing[:3] + unexpected[:3]}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as writer:
        for key in expected:
            writer.write(json.dumps(predictions[key], ensure_ascii=False) + "\n")
    summary = {
        "manifest_rows": len(expected),
        "prediction_rows": len(predictions),
        "input_shards": len(inputs),
    }
    logger.info("wrote %s: %s", output, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    """Run shard merging and coverage validation."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    merge(args.manifest, args.input, args.output)


if __name__ == "__main__":
    main()
