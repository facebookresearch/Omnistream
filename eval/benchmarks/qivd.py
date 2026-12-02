#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Convert the official QIVD release into the harness conversation format (the QIVD manifest).

QIVD (Qualcomm Interactive Video Dataset) has 2,900 short first-person clips in which a person asks a
question out loud; the spoken question is embedded in the clip's audio track. Source layout:

    labels.json          list of 2,900 rows: video, question, answer, short_answer, timestamp, category, id
    videos/<video>.mp4   the clips

Each row becomes one single-turn `audioq` sample: the model sees only the clip (the question is heard
through `use_audio_in_video`), the user turn is a fixed placeholder, and the system prompt is the
repeat-then-answer prompt (`HEARD: <question>` / `ANSWER: <answer>`; only the answer is graded, see
`eval.harness._extract_answer_for_judge`). The transcript is kept as `qivd_question` and is what Grader A
receives as the question. The reference is the full open-ended `answer`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

QIVD_EXPECTED_ROWS = 2900

# Repeat-then-answer system prompt of the QIVD manifest.
QIVD_REPEAT_SYSTEM = (
    "You are a proactive real-time assistant watching and listening to a first-person (egocentric) "
    "video stream. The user may ask several spoken questions at different times over the stream.\n"
    "Respond in exactly two lines:\n"
    "HEARD: <write the MOST RECENT spoken question you hear in the audio, verbatim; or '(none)' if "
    "no question was asked>\n"
    "ANSWER: <if you heard a question, answer ONLY that most-recent question concisely using what "
    "you saw and heard; else if a salient event warrants a remark, give it; otherwise write exactly "
    "'<no need to response>'>"
)

# The user turn carries only the clip; the question is in its audio track.
QIVD_USER_PROMPT = "<video> Answer the spoken question in the clip audio."


def _timestamp_to_seconds(value: Any) -> float | None:
    """Convert QIVD timestamps such as `00:04.4` to seconds when possible."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    total = 0.0
    try:
        for part in text.split(":"):
            total = total * 60 + float(part)
    except ValueError:
        return None
    return total


def adapt_qivd(rows: Iterable[dict[str, Any]], media_root: Path) -> Iterator[dict[str, Any]]:
    """Yield one harness `audioq` sample per QIVD label row.

    Args:
        rows: Rows of the official `labels.json`.
        media_root: Directory holding the QIVD clips (`<media_root>/<video>`).
    """
    for row in rows:
        video = str(row["video"])
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        yield {
            "messages": [
                {"role": "system", "content": QIVD_REPEAT_SYSTEM},
                {"role": "user", "content": QIVD_USER_PROMPT},
                {"role": "assistant", "content": answer},
            ],
            "videos": [str(Path(media_root) / video)],
            "sample_type": "qivd_audioq",
            "family": str(row.get("category") or "qivd"),
            "video_uid": str(row.get("id") or Path(video).stem),
            "t": _timestamp_to_seconds(row.get("timestamp")),
            "qivd_id": row.get("id"),
            "qivd_video": video,
            "qivd_question": question,
            "qivd_answer": row.get("answer"),
            "qivd_short_answer": row.get("short_answer"),
            "qivd_timestamp": row.get("timestamp"),
            "qivd_mode": "audioq",
            "prompt_variant": "repeat_then_answer",
        }
