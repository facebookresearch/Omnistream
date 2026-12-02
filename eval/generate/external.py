#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate predictions for one normalized `omni_streaming_v1` sample (campaign `external` datasets).

Used by `eval.generate.campaign` for AudioMC: every user turn is one independent WAV block, every earlier
assistant turn is the dataset's fixed gold text, and the backend is called once after the final user
audio (`build_audiomc_prefix`). Video-stream samples get one causal clip per turn
(`eval.benchmarks.media.resolve_turn_video`) and the predicted (or gold) answers of earlier turns as history.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from eval.benchmarks.audiomc import validate_audiomc_sample
from eval.benchmarks.common import STREAM_SCHEMA, validate_stream_sample
from eval.benchmarks.media import resolve_turn_video
from eval.models import backends as core

ExternalBackend = core.MultiturnBackend

logger: logging.Logger = logging.getLogger(__name__)


def _generation_config(
    backend: ExternalBackend, use_audio_in_video: bool | None = None
) -> dict[str, Any] | None:
    """Return optional backend settings that make a prediction reproducible."""

    config = getattr(backend, "generation_config", None)
    if not isinstance(config, dict):
        return None
    result = dict(config)
    if use_audio_in_video is not None:
        result["include_video_audio"] = use_audio_in_video
    return result


def _text_content(text: str) -> list[dict[str, str]]:
    """Wrap text in the shared structured-content format."""
    return [{"type": "text", "text": text}]


def _video_block(path: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Build one structured video block for a normalized stream turn."""
    config = sample.get("media_config") or {}
    return {
        "type": "video",
        "video": path,
        "has_audio": sample.get("media_has_audio", True),
        "fps": float(config.get("encoded_fps", core.DEFAULT_FPS)),
        "max_frames": int(config.get("max_frames", core.DEFAULT_MAX_FRAMES)),
        "max_pixels": core.DEFAULT_VIDEO_MAX_PIXELS,
        "min_pixels": core.DEFAULT_VIDEO_MIN_PIXELS,
    }


def _history_answer(
    turn: dict[str, Any],
    turn_index: int,
    generated_answers: list[str],
    history_mode: str,
) -> str:
    """Return the predicted or gold answer exposed to a later stream turn."""
    if history_mode == "predicted":
        return generated_answers[turn_index]
    return str(turn.get("reference") or "")


def _render_question(turn: dict[str, Any], previous_answer: str) -> str:
    """Resolve an OmniMMI dependent-question placeholder for the current turn."""
    template = str(turn.get("question_template") or turn.get("question") or "")
    if "##ANSWER##" not in template:
        return template
    if not previous_answer:
        logger.warning(
            "turn %s has ##ANSWER## without a prior answer; preserving annotation text",
            turn.get("turn_id"),
        )
        return template
    return template.replace("##ANSWER##", previous_answer)


def build_streaming_prefix(
    sample: dict[str, Any],
    turn_index: int,
    generated_answers: list[str],
    rendered_questions: list[str],
    history_mode: str,
    video_path: str,
) -> tuple[list[dict[str, Any]], str]:
    """Build a causal video conversation ending at the requested stream turn."""
    turns = sample["turns"]
    previous_answer = ""
    if turn_index:
        previous_answer = _history_answer(
            turns[turn_index - 1],
            turn_index - 1,
            generated_answers,
            history_mode,
        )
    current_question = _render_question(turns[turn_index], previous_answer)
    conversation: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": _text_content(str(sample.get("system_prompt") or "")),
        }
    ]
    for message in sample.get("context") or []:
        conversation.append(
            {
                "role": str(message["role"]),
                "content": _text_content(str(message.get("content") or "")),
            }
        )

    policy = str(sample.get("history_policy") or "predicted")
    if policy not in {"none", "fixed_context"}:
        for previous_index in range(turn_index):
            conversation.append(
                {
                    "role": "user",
                    "content": _text_content(rendered_questions[previous_index]),
                }
            )
            conversation.append(
                {
                    "role": "assistant",
                    "content": _text_content(
                        _history_answer(
                            turns[previous_index],
                            previous_index,
                            generated_answers,
                            history_mode,
                        )
                    ),
                }
            )

    conversation.append({"role": "user", "content": _text_content(current_question)})
    user_indices = [
        index for index, message in enumerate(conversation) if message["role"] == "user"
    ]
    media_message_index = (
        user_indices[0]
        if sample.get("media_placement") == "first_user"
        else user_indices[-1]
    )
    conversation[media_message_index]["content"].insert(
        0, _video_block(video_path, sample)
    )
    return conversation, current_question


def build_audiomc_prefix(sample: dict[str, Any]) -> list[dict[str, Any]]:
    """Build AudioMC audio turns with fixed gold text before the final request."""
    validate_stream_sample(sample)
    validate_audiomc_sample(sample)
    conversation: list[dict[str, Any]] = []
    system_prompt = str(sample.get("system_prompt") or "").strip()
    if system_prompt:
        conversation.append({"role": "system", "content": _text_content(system_prompt)})
    turns = sample["turns"]
    for turn_index, turn in enumerate(turns):
        conversation.append(
            {
                "role": "user",
                "content": [{"type": "audio", "audio": str(turn["audio_path"])}],
            }
        )
        reference = str(turn.get("reference") or "").strip()
        if turn_index < len(turns) - 1 and reference:
            conversation.append(
                {
                    "role": "assistant",
                    "content": _text_content(reference),
                }
            )
    return conversation


def _audiomc_prediction(
    backend: ExternalBackend,
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Generate only AudioMC's final answer from independent audio turns."""
    answer = backend.generate(build_audiomc_prefix(sample), False)
    if not answer.strip() or answer.lstrip().lower().startswith("__err__"):
        raise RuntimeError(f"AudioMC generation returned an invalid answer: {answer!r}")
    final_turn = sample["turns"][-1]
    final_transcript = str(final_turn.get("user_transcript") or "")
    prediction = {
        "schema": STREAM_SCHEMA,
        "benchmark": "audiomc",
        "task": sample.get("task"),
        "axis": sample.get("axis"),
        "conversation_id": sample.get("conversation_id"),
        "history_mode": "gold",
        "history_policy": sample.get("history_policy"),
        "generation_policy": sample.get("generation_policy"),
        "model": backend.name,
        "questions": [final_transcript],
        "references": [""],
        "answers": [answer],
        "audio_paths": sample.get("audio_paths"),
        "user_transcripts": sample.get("user_transcripts"),
        "gold_assistant_transcripts": sample.get("gold_assistant_transcripts"),
        "rubrics": sample.get("rubrics"),
        "turn_count": sample.get("turn_count"),
        "metadata": sample.get("metadata"),
        "turn_predictions": [
            {
                "turn_id": final_turn.get("turn_id"),
                "question": final_transcript,
                "user_transcript": final_transcript,
                "reference": "",
                "answer": answer,
                "media_path": final_turn.get("audio_path"),
                "audio_path": final_turn.get("audio_path"),
                "response_policy": final_turn.get("response_policy"),
                "metric": final_turn.get("metric"),
            }
        ],
    }
    if generation_config := _generation_config(backend, False):
        prediction["generation_config"] = generation_config
    return prediction


def run_sample(
    backend: Any,
    sample: dict[str, Any],
    history_mode: str,
    use_aiv: bool,
    media_cache: Path | None,
) -> dict[str, Any]:
    """Generate one normalized external benchmark sample."""
    validate_stream_sample(sample)
    if sample.get("benchmark") == "audiomc":
        return _audiomc_prediction(backend, sample)

    generated: list[str] = []
    questions: list[str] = []
    references: list[str] = []
    turn_predictions: list[dict[str, Any]] = []
    backend_use_aiv = bool(sample.get("use_audio_in_video", use_aiv))
    for turn_index, turn in enumerate(sample["turns"]):
        video_path = resolve_turn_video(sample, turn, media_cache)
        conversation, question = build_streaming_prefix(
            sample,
            turn_index,
            generated,
            questions,
            history_mode,
            video_path,
        )
        answer = backend.generate(conversation, backend_use_aiv)
        if answer.lstrip().lower().startswith("__err__"):
            raise RuntimeError(f"generation returned an error sentinel: {answer!r}")
        reference = str(turn.get("reference") or "")
        generated.append(answer)
        questions.append(question)
        references.append(reference)
        turn_predictions.append(
            {
                "turn_id": turn.get("turn_id"),
                "question": question,
                "reference": reference,
                "answer": answer,
                "media_path": video_path,
                "cutoff_s": turn.get("cutoff_s"),
                "poll_time_s": turn.get("poll_time_s"),
                "visible_intervals": turn.get("visible_intervals"),
                "response_policy": turn.get("response_policy"),
                "metric": turn.get("metric"),
                "choices": turn.get("choices"),
                "reference_interval": turn.get("reference_interval"),
            }
        )
    prediction = {
        "schema": STREAM_SCHEMA,
        "benchmark": sample.get("benchmark"),
        "task": sample.get("task"),
        "conversation_id": sample.get("conversation_id"),
        "video_path": sample.get("video_path"),
        "history_mode": history_mode,
        "history_policy": sample.get("history_policy"),
        "model": backend.name,
        "questions": questions,
        "references": references,
        "answers": generated,
        "reference_interval": sample.get("reference_interval"),
        "turn_predictions": turn_predictions,
    }
    if generation_config := _generation_config(backend, backend_use_aiv):
        prediction["generation_config"] = generation_config
    return prediction


def _failure_prediction(
    backend: Any,
    sample: dict[str, Any],
    history_mode: str,
) -> dict[str, Any]:
    """Build a denominator-preserving failed prediction row."""
    if sample.get("benchmark") == "audiomc":
        final_turn = sample["turns"][-1]
        final_transcript = str(final_turn.get("user_transcript") or "")
        prediction = {
            "schema": STREAM_SCHEMA,
            "benchmark": "audiomc",
            "task": sample.get("task"),
            "axis": sample.get("axis"),
            "conversation_id": sample.get("conversation_id"),
            "history_mode": "gold",
            "history_policy": sample.get("history_policy"),
            "generation_policy": sample.get("generation_policy"),
            "model": backend.name,
            "questions": [final_transcript],
            "references": [""],
            "answers": [""],
            "audio_paths": sample.get("audio_paths"),
            "user_transcripts": sample.get("user_transcripts"),
            "gold_assistant_transcripts": sample.get("gold_assistant_transcripts"),
            "rubrics": sample.get("rubrics"),
            "turn_count": sample.get("turn_count"),
            "metadata": sample.get("metadata"),
            "turn_predictions": [
                {
                    "turn_id": final_turn.get("turn_id"),
                    "question": final_transcript,
                    "user_transcript": final_transcript,
                    "reference": "",
                    "answer": "",
                    "media_path": final_turn.get("audio_path"),
                    "audio_path": final_turn.get("audio_path"),
                    "response_policy": final_turn.get("response_policy"),
                    "metric": final_turn.get("metric"),
                }
            ],
            "gen_error": True,
        }
        if generation_config := _generation_config(backend):
            prediction["generation_config"] = generation_config
        return prediction

    turns = sample["turns"]
    questions = [
        str(turn.get("question_template") or turn.get("question") or "")
        for turn in turns
    ]
    references = [str(turn.get("reference") or "") for turn in turns]
    prediction = {
        "schema": STREAM_SCHEMA,
        "benchmark": sample.get("benchmark"),
        "task": sample.get("task"),
        "conversation_id": sample.get("conversation_id"),
        "video_path": sample.get("video_path"),
        "history_mode": history_mode,
        "history_policy": sample.get("history_policy"),
        "model": backend.name,
        "questions": questions,
        "references": references,
        "answers": [""] * len(turns),
        "reference_interval": sample.get("reference_interval"),
        "turn_predictions": [
            {
                "turn_id": turn.get("turn_id"),
                "question": question,
                "reference": reference,
                "answer": "",
                "media_path": None,
                "cutoff_s": turn.get("cutoff_s"),
                "poll_time_s": turn.get("poll_time_s"),
                "visible_intervals": turn.get("visible_intervals"),
                "response_policy": turn.get("response_policy"),
                "metric": turn.get("metric"),
                "choices": turn.get("choices"),
                "reference_interval": turn.get("reference_interval"),
            }
            for turn, question, reference in zip(turns, questions, references)
        ],
        "gen_error": True,
    }
    if generation_config := _generation_config(backend):
        prediction["generation_config"] = generation_config
    return prediction
