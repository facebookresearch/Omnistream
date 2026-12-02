# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Record types passed between pipeline steps. All records are JSON objects."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

View = Literal["ego", "exo", "third_person", "audio_only"]
Origin = Literal["native", "caption", "asr", "annotation", "llm"]

# Assistant target for silent turns in rendered training rows.
SILENT = "<no need to response>"


class Source(TypedDict, total=False):
    source_id: str
    dataset: str
    video_path: str | None
    audio_path: str | None
    duration_s: float
    view: View
    split: str
    meta: dict[str, Any]


class Event(TypedDict, total=False):
    t0: float
    t1: float
    modality: str          # visual | audio | speech | action | keystep | ...
    text: str
    origin: Origin


class Timeline(TypedDict, total=False):
    source_id: str
    events: list[Event]


class QA(TypedDict, total=False):
    """Single-turn QA item (step 2) and the fields verification reads and writes."""

    qa_id: str
    source_id: str
    task_family: str           # task family of the paper's task-family table (data_gen/tasks.py)
    skill: str                 # fine-grained question type within the family (meta["qa_type"] keeps the finest label)
    mode: Literal["reactive", "proactive", "silent"]
    question: str
    answer: str
    answer_type: str           # answer | proactive_alert | no_response
    question_time_s: float
    evidence: list[float]      # [t0, t1], t1 <= question_time_s
    answer_window: list[float]  # [t0, t1] for proactive/silent decisions
    required_modality: str     # visual | audio | audio_visual | "" (no modality required, e.g. silent items)
    gt_source: str             # where the answer comes from (annotation type or generator); sets source reliability
    origin: Origin
    generator: str
    subscores: dict[str, float]
    score: float
    quality: str               # gold | silver | train_only | drop
    meta: dict[str, Any]


class Turn(TypedDict, total=False):
    qa_id: str
    question: str          # question as asked in the conversation (after the follow-up rewrite)
    question_written: str  # original written question
    answer: str
    question_time_s: float
    depends_on: list[int]
    spoken_text: str       # step 4
    style: str
    emotion: str
    tts_wav: str           # step 5
    gain_db: float
    mix: dict[str, float]
    scores: dict[str, float]  # step 6
    keep: bool


class Conversation(TypedDict, total=False):
    conv_id: str
    source_id: str
    kind: Literal["single", "multi", "audio_only"]
    task_family: str
    turns: list[Turn]
    voice_id: str
    mixed_media: str          # step 5: the conversation's span with the requests mixed in
    mixed_media_start_s: float  # source time of t = 0 of `mixed_media`
    quality: float
    keep: bool
    meta: dict[str, Any]


def check_qa(qa: QA) -> list[str]:
    """Return schema problems of a QA record (empty list when valid)."""
    problems = [f"missing {k}" for k in ("qa_id", "source_id", "task_family", "question", "answer") if not qa.get(k)]
    evidence, t = qa.get("evidence"), qa.get("question_time_s")
    if evidence is not None and t is not None and len(evidence) == 2 and evidence[1] > t + 1e-6:
        problems.append("evidence ends after the question time")
    return problems
