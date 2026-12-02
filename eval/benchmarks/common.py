#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Provide shared schema, JSON loading, and validation for external benchmarks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

STREAM_SCHEMA = "omni_streaming_v1"


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield non-empty JSONL objects from `path`."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array or JSONL file into a list of objects."""
    if path.suffix.lower() == ".jsonl":
        return list(iter_jsonl(path))
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return value


def _validate_intervals(intervals: list[Any]) -> list[list[float]]:
    """Validate and return numeric visible intervals."""
    numeric: list[list[float]] = []
    for interval in intervals:
        if len(interval) != 2:
            raise ValueError(f"invalid visible interval {interval!r}")
        start, end = float(interval[0]), float(interval[1])
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError(f"non-finite visible interval {interval!r}")
        if start < 0 or end < start:
            raise ValueError(f"invalid visible interval {interval!r}")
        numeric.append([start, end])
    return numeric


def _validate_turn(
    conversation_id: str,
    turn_index: int,
    turn: dict[str, Any],
) -> tuple[list[list[float]], float | None]:
    """Validate one normalized turn and return its visibility boundary."""
    user_text = turn.get("question") or turn.get("user_transcript")
    if not str(user_text or "").strip():
        raise ValueError(
            f"{conversation_id} turn {turn_index} has no user text metadata"
        )
    if "reference" not in turn:
        raise ValueError(f"{conversation_id} turn {turn_index} has no reference")
    intervals = _validate_intervals(turn.get("visible_intervals") or [])
    cutoff = turn.get("cutoff_s")
    return intervals, float(cutoff) if cutoff is not None else None


def validate_stream_sample(sample: dict[str, Any]) -> None:
    """Validate one normalized sample and its causal visibility boundaries."""
    if sample.get("schema") != STREAM_SCHEMA:
        raise ValueError(f"unsupported stream schema {sample.get('schema')!r}")
    conversation_id = str(sample.get("conversation_id") or "")
    if not conversation_id:
        raise ValueError("stream sample is missing conversation_id")
    turns = sample.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"{conversation_id} has no turns")
    previous_cutoff = -1.0
    for turn_index, turn in enumerate(turns):
        intervals, cutoff = _validate_turn(conversation_id, turn_index, turn)
        if cutoff is None:
            continue
        if cutoff < previous_cutoff:
            raise ValueError(
                f"{conversation_id} has decreasing cutoff at turn {turn_index}"
            )
        if intervals and max(item[1] for item in intervals) > cutoff + 1e-6:
            raise ValueError(
                f"{conversation_id} turn {turn_index} exposes future media"
            )
        previous_cutoff = cutoff
