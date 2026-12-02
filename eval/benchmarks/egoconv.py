#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize Wearable-AI EgoConv rows into the external streaming schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

from eval.benchmarks.common import STREAM_SCHEMA, validate_stream_sample

WEARABLE_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a video the user is "
    "watching. Answer directly and concisely based on what you see in the video. "
    'Do not start your response with phrases like "Sure!", "Of course!", '
    '"The answer is", or similar preambles. Just provide the answer.'
)


def adapt_wearable_convqa(
    rows: Iterable[dict[str, Any]],
    media_root: Path,
) -> Iterator[dict[str, Any]]:
    """Convert Wearable-AI EgoConv rows into causal streaming conversations."""
    for row_index, row in enumerate(rows):
        questions = list(row.get("questions") or [])
        answers = list(row.get("answers") or [])
        intervals = list(row.get("video_intervals") or [])
        if not (len(questions) == len(answers) == len(intervals)):
            raise ValueError(
                "Wearable row has mismatched questions, answers, and video_intervals: "
                f"index={row_index} counts={(len(questions), len(answers), len(intervals))}"
            )
        video_name = str(row["video_path"])
        turns: list[dict[str, Any]] = []
        visible: list[list[float]] = []
        annotation_repairs: list[dict[str, Any]] = []
        cutoff = 0.0
        for turn_index, (question, answer, interval) in enumerate(
            zip(questions, answers, intervals)
        ):
            start, end = float(interval[0]), float(interval[1])
            if end < start:
                annotation_repairs.append(
                    {
                        "turn": turn_index,
                        "issue": "reversed_interval_skipped",
                        "original": [start, end],
                    }
                )
                end = start
            visible.append([start, end])
            cutoff = max(cutoff, end)
            turns.append(
                {
                    "turn_id": f"turn_{turn_index:02d}",
                    "question": str(question),
                    "reference": str(answer),
                    "visible_intervals": [item[:] for item in visible],
                    "cutoff_s": cutoff,
                    "media_strategy": "sample_intervals",
                    "response_policy": "answer",
                    "metric": "wearable_convqa",
                }
            )
        sample = {
            "schema": STREAM_SCHEMA,
            "benchmark": "wearable_ai_convqa",
            "task": str(row.get("task") or "unknown"),
            "conversation_id": Path(video_name).stem,
            "video_path": str((media_root / video_name).resolve()),
            "system_prompt": WEARABLE_SYSTEM_PROMPT,
            "history_policy": "predicted",
            "media_placement": "first_user",
            "use_audio_in_video": False,
            "media_has_audio": False,
            "media_config": {
                "frames_per_interval": 4,
                "max_frames": 32,
                "encoded_fps": 2,
            },
            "turns": turns,
            "metadata": {
                "duration_in_sec": row.get("duration_in_sec"),
                "official_split": "val",
                "annotation_repairs": annotation_repairs,
            },
        }
        validate_stream_sample(sample)
        yield sample
