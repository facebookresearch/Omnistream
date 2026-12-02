#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Materialize and verify all causal media referenced by a streaming manifest."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import as_completed, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from eval.benchmarks.common import iter_jsonl, STREAM_SCHEMA, validate_stream_sample
from eval.benchmarks.media import resolve_turn_video

logger: logging.Logger = logging.getLogger(__name__)


def _resolve_turn_media(
    sample: dict[str, Any],
    turn: dict[str, Any],
    media_cache: Path,
) -> str:
    """Resolve a direct audio path or materialize one causal video."""
    if turn.get("audio_path"):
        return str(turn["audio_path"])
    return resolve_turn_video(sample, turn, media_cache)


def _turns(
    samples: Iterable[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Flatten normalized conversations into media-resolution work items."""
    work: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sample in samples:
        if sample.get("schema") != STREAM_SCHEMA:
            raise ValueError("media materialization only supports normalized manifests")
        validate_stream_sample(sample)
        work.extend((sample, turn) for turn in sample["turns"])
    return work


def materialize(
    manifest: Path,
    media_cache: Path,
    workers: int,
) -> dict[str, Any]:
    """Resolve every turn's media and return a verification summary."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    work = _turns(iter_jsonl(manifest))
    failures: list[dict[str, str]] = []
    resolved = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_resolve_turn_media, sample, turn, media_cache): (sample, turn)
            for sample, turn in work
        }
        for completed, future in enumerate(as_completed(futures), 1):
            sample, turn = futures[future]
            try:
                path = Path(future.result())
                if not path.exists() or path.stat().st_size == 0:
                    raise OSError(f"resolved media is missing or empty: {path}")
                resolved += 1
            except Exception as error:
                failures.append(
                    {
                        "conversation_id": str(sample.get("conversation_id") or ""),
                        "turn_id": str(turn.get("turn_id") or ""),
                        "error": str(error),
                    }
                )
                logger.error(
                    "%s/%s: %s",
                    sample.get("conversation_id"),
                    turn.get("turn_id"),
                    error,
                )
            if completed % 100 == 0 or completed == len(work):
                logger.info(
                    "media progress %d/%d, resolved=%d, failures=%d",
                    completed,
                    len(work),
                    resolved,
                    len(failures),
                )
    return {
        "manifest": str(manifest),
        "turns": len(work),
        "resolved": resolved,
        "failures": failures,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_jsonl", type=Path, required=True)
    parser.add_argument("--media_cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out_json", type=Path, required=True)
    return parser


def main() -> None:
    """Run causal media materialization."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    summary = materialize(args.eval_jsonl, args.media_cache, args.workers)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
