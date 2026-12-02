#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize OmniMMI tasks into the external streaming schema."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Iterator

from eval.benchmarks.common import STREAM_SCHEMA, validate_stream_sample

OMNIMMI_SYSTEM_PROMPT = (
    "You are a real-time audio-video assistant. You can only use the stream visible "
    "up to the current time. Answer the current request directly and concisely."
)

OMNIMMI_FILES = {
    "AP": "action_prediction.json",
    "SG": "dynamic_state_grounding.json",
    "MD": "multiturn_dependency_reasoning.json",
    "PA": "proactive_alerting.json",
    "PT": "proactive_turntaking.json",
    "SI": "speaker_identification.json",
}

_TASK_ALIASES = {
    "ACTION_PREDICTION": "AP",
    "DYNAMIC_STATE_GROUNDING": "SG",
    "MULTITURN_DEPENDENCY_REASONING": "MD",
    "MULTI_TURN_DEPENDENCY_REASONING": "MD",
    "MP": "MD",
    "PROACTIVE_ALERTING": "PA",
    "PROACTIVE_TURNTAKING": "PT",
    "PROACTIVE_TURN_TAKING": "PT",
    "SPEAKER_IDENTIFICATION": "SI",
}


def canonical_omnimmi_task(task: str) -> str:
    """Return the canonical two-letter OmniMMI task name."""
    normalized = task.strip().upper().replace("-", "_").replace(" ", "_")
    normalized = _TASK_ALIASES.get(normalized, normalized)
    if normalized not in OMNIMMI_FILES:
        raise ValueError(
            f"unknown OmniMMI task {task!r}; expected one of {sorted(OMNIMMI_FILES)}"
        )
    return normalized


def parse_timestamp_range(value: str) -> tuple[float, float]:
    """Parse an OmniMMI `start -- end` timestamp."""
    parts = value.split("--")
    if len(parts) != 2:
        raise ValueError(f"invalid timestamp range {value!r}")
    start, end = (float(part.strip()) for part in parts)
    if start < 0 or end < 0:
        raise ValueError(f"invalid timestamp range {value!r}")
    return min(start, end), max(start, end)


def _video_path(media_root: Path, folder: str, name: str) -> str:
    """Build an absolute benchmark media path."""
    return str((media_root / folder / name).resolve())


def _prepared_prefix_path(media_root: Path, video_name: str, end: float) -> str | None:
    """Return an existing OmniMMI cumulative clip for `end`, when available."""
    stem = Path(video_name).stem
    candidates = [
        media_root / "clips" / f"{stem}_{end:g}.mp4",
        media_root / "clips" / f"{stem}_{int(math.floor(end))}.mp4",
        media_root / "clips" / f"{stem}_{int(round(end))}.mp4",
        media_root / "clips" / f"{stem}_{int(math.ceil(end))}.mp4",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return None


def _qa_turn(
    task: str,
    index: int,
    qa: dict[str, Any],
    prepared_video: str | None,
) -> dict[str, Any]:
    """Build one normalized SG or MD turn."""
    raw_start, raw_end = (
        float(part.strip()) for part in str(qa["timestamp"]).split("--")
    )
    start, end = parse_timestamp_range(str(qa["timestamp"]))
    turn: dict[str, Any] = {
        "turn_id": f"turn_{index:02d}",
        "question": str(qa["question"]),
        "reference": str(qa["answer"]),
        "visible_intervals": [[0.0, end]],
        "evidence_interval": [start, end],
        "cutoff_s": end,
        "media_strategy": "prefix",
        "response_policy": "answer",
        "metric": "semantic_accuracy",
        "annotation_repaired": raw_end < raw_start,
    }
    if task == "MD":
        turn["question_template"] = str(qa["question"])
        turn["depends_on_previous"] = "##ANSWER##" in str(qa["question"])
    if prepared_video:
        turn["prepared_video"] = prepared_video
    return turn


def _poll_times(start: float, end: float, interval_s: float) -> list[float]:
    """Return proactive polling times including both reference boundaries."""
    if interval_s <= 0:
        raise ValueError("poll_interval_s must be positive")
    times = {
        round(step * interval_s, 6)
        for step in range(1, int(math.floor(end / interval_s)) + 1)
    }
    times.update({round(start, 6), round(end, 6)})
    return sorted(time for time in times if time > 0 and time <= end)


def adapt_omnimmi(
    task: str,
    rows: Iterable[dict[str, Any]],
    media_root: Path,
    poll_interval_s: float = 5.0,
) -> Iterator[dict[str, Any]]:
    """Convert one OmniMMI subtask into causal streaming conversations."""
    task = canonical_omnimmi_task(task)
    for row_index, row in enumerate(rows):
        video_name = str(row["video"])
        video_path = _video_path(media_root, "videos", video_name)
        conversation_id = f"{task.lower()}:{Path(video_name).stem}:{row_index:04d}"
        sample: dict[str, Any] = {
            "schema": STREAM_SCHEMA,
            "benchmark": "omnimmi",
            "task": task,
            "conversation_id": conversation_id,
            "video_path": video_path,
            "system_prompt": OMNIMMI_SYSTEM_PROMPT,
            "history_policy": "predicted",
            "media_placement": "first_user",
            "use_audio_in_video": True,
            "turns": [],
        }

        if task == "AP":
            choices = [str(choice) for choice in row.get("vocab") or []]
            choice_text = "\n".join(f"- {choice}" for choice in choices)
            sample["system_prompt"] += (
                " Select exactly one action from the supplied candidates and output only "
                "that action."
            )
            sample["turns"] = [
                {
                    "turn_id": "turn_00",
                    "question": f"{row['question']}\nCandidates:\n{choice_text}",
                    "reference": str(row["answer"]),
                    "choices": choices,
                    "media_strategy": "full",
                    "response_policy": "answer",
                    "metric": "choice_accuracy",
                }
            ]
        elif task in {"SG", "MD"}:
            sample["turns"] = [
                _qa_turn(
                    task,
                    turn_index,
                    qa,
                    _prepared_prefix_path(
                        media_root,
                        video_name,
                        parse_timestamp_range(str(qa["timestamp"]))[1],
                    ),
                )
                for turn_index, qa in enumerate(row.get("qa") or [])
            ]
        elif task == "SI":
            cutoff = float(row["timestamp"])
            sample["system_prompt"] += " Answer with only the speaker's name."
            sample["turns"] = [
                {
                    "turn_id": "turn_00",
                    "question": str(row["question"]),
                    "reference": str(row["answer"]),
                    "visible_intervals": [[0.0, cutoff]],
                    "cutoff_s": cutoff,
                    "media_strategy": "prefix",
                    "response_policy": "answer",
                    "metric": "semantic_accuracy",
                }
            ]
        elif task == "PT":
            conversation = list(row.get("conversation") or [])
            if not conversation or "human" not in conversation[-1]:
                raise ValueError(f"PT row {row_index} has no final human utterance")
            context: list[dict[str, str]] = []
            for exchange in conversation[:-1]:
                context.append({"role": "user", "content": str(exchange["human"])})
                if "assistant" in exchange:
                    context.append(
                        {"role": "assistant", "content": str(exchange["assistant"])}
                    )
            sample["context"] = context
            sample["history_policy"] = "fixed_context"
            sample["system_prompt"] += (
                " If the latest utterance does not request a response, output exactly "
                "<no_response>."
            )
            sample["turns"] = [
                {
                    "turn_id": "turn_00",
                    "question": str(conversation[-1]["human"]),
                    "reference": "<no_response>",
                    "media_strategy": "full",
                    "response_policy": "silence",
                    "metric": "silence_accuracy",
                }
            ]
        elif task == "PA":
            start, end = (float(value) for value in row["answer"])
            sample["history_policy"] = "none"
            sample["reference_interval"] = [start, end]
            sample["poll_interval_s"] = poll_interval_s
            sample["system_prompt"] += (
                " At each checkpoint, output ALERT only if the requested event is visible "
                "now; otherwise output exactly <no_response>."
            )
            turns = []
            for poll_index, poll_time in enumerate(
                _poll_times(start, end, poll_interval_s)
            ):
                expected = "ALERT" if start <= poll_time <= end else "<no_response>"
                turns.append(
                    {
                        "turn_id": f"poll_{poll_index:04d}",
                        "question": str(row["question"]),
                        "reference": expected,
                        "reference_interval": [start, end],
                        "visible_intervals": [[0.0, poll_time]],
                        "cutoff_s": poll_time,
                        "poll_time_s": poll_time,
                        "media_strategy": "prefix",
                        "response_policy": "alert_or_silence",
                        "metric": "proactive_alert_time",
                    }
                )
            sample["turns"] = turns

        validate_stream_sample(sample)
        yield sample
