#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Streaming protocol runner (EgoConv, OmniMMI): generate one shard of causal multi-turn predictions.

Each manifest row is an `omni_streaming_v1` conversation (`eval/benchmarks/prepare.py`). For turn k
the runner materializes the media visible at that turn (`eval/benchmarks/media.py`: a cumulative
`[0, t]` prefix for OmniMMI, the Wearable-AI starter kit's accumulated interval frames for EgoConv), builds
the conversation from the system prompt, any fixed context, the earlier questions with the model's own
earlier answers (`--history_mode predicted`), and the current question, attaches the clip to the user
message named by `media_placement`, and asks the backend for one answer. A conversation that fails is
written with empty answers and `gen_error: true`, so it stays in the denominator.

Launched per GPU group by `eval.generate.streaming_shards` (`python -m eval.generate.streaming`); the
backend comes from `eval/models/backends.py` with `protocol="streaming"`. Scoring:
`eval/scoring/streaming_metrics.py` (native metrics) and `eval/scoring/streaming_summary.py` (Grader B, the
reported numbers).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Protocol

from eval.benchmarks.common import STREAM_SCHEMA, validate_stream_sample
from eval.benchmarks.media import resolve_turn_video
from eval.models import backends

DEFAULT_FPS = backends.DEFAULT_FPS
DEFAULT_MAX_FRAMES = backends.DEFAULT_MAX_FRAMES
DEFAULT_USE_AUDIO_IN_VIDEO = backends.DEFAULT_USE_AUDIO_IN_VIDEO
DEFAULT_VIDEO_MAX_PIXELS = backends.DEFAULT_VIDEO_MAX_PIXELS
DEFAULT_VIDEO_MIN_PIXELS = backends.DEFAULT_VIDEO_MIN_PIXELS

logger: logging.Logger = logging.getLogger(__name__)


class ConvQABackend(Protocol):
    """Generate one answer from a structured conversation prefix."""

    name: str

    def generate(self, conversation: list[dict[str, Any]], use_aiv: bool) -> str:
        """Generate one answer for the current conversation turn."""
        ...


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield non-empty JSONL rows from `path`."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _stream_video_block(path: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Build one structured video block for a normalized stream turn."""
    config = sample.get("media_config") or {}
    return {
        "type": "video",
        "video": path,
        "has_audio": sample.get("media_has_audio", True),
        "fps": float(config.get("encoded_fps", DEFAULT_FPS)),
        "max_frames": int(config.get("max_frames", DEFAULT_MAX_FRAMES)),
        "max_pixels": DEFAULT_VIDEO_MAX_PIXELS,
        "min_pixels": DEFAULT_VIDEO_MIN_PIXELS,
    }


def _text_content(text: str) -> list[dict[str, str]]:
    """Wrap text in the shared structured-content format."""
    return [{"type": "text", "text": text}]


def _history_answer(
    turn: dict[str, Any],
    turn_index: int,
    generated_answers: list[str],
    history_mode: str,
) -> str:
    """Return the predicted or gold answer exposed to a later turn."""
    if history_mode == "predicted":
        return generated_answers[turn_index]
    return str(turn.get("reference") or "")


def _render_stream_question(
    turn: dict[str, Any],
    previous_answer: str,
) -> str:
    """Resolve an OmniMMI dependent-question placeholder for the current turn."""
    template = str(turn.get("question_template") or turn.get("question") or "")
    if "##ANSWER##" in template:
        if not previous_answer:
            logger.warning(
                "turn %s has ##ANSWER## without a prior turn; preserving annotation text",
                turn.get("turn_id"),
            )
            return template
        return template.replace("##ANSWER##", previous_answer)
    return template


def build_streaming_prefix(
    sample: dict[str, Any],
    turn_index: int,
    generated_answers: list[str],
    rendered_questions: list[str],
    history_mode: str,
    video_path: str,
) -> tuple[list[dict[str, Any]], str]:
    """Build a causal streaming conversation ending at the requested turn."""
    turns = sample["turns"]
    policy = str(sample.get("history_policy") or "predicted")
    previous_answer = ""
    if turn_index:
        previous_answer = _history_answer(
            turns[turn_index - 1],
            turn_index - 1,
            generated_answers,
            history_mode,
        )
    current_question = _render_stream_question(turns[turn_index], previous_answer)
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

    if policy not in {"none", "fixed_context"}:
        for previous_index in range(turn_index):
            answer = _history_answer(
                turns[previous_index],
                previous_index,
                generated_answers,
                history_mode,
            )
            conversation.append(
                {
                    "role": "user",
                    "content": _text_content(rendered_questions[previous_index]),
                }
            )
            conversation.append({"role": "assistant", "content": _text_content(answer)})

    conversation.append({"role": "user", "content": _text_content(current_question)})
    user_indices = [
        index for index, message in enumerate(conversation) if message["role"] == "user"
    ]
    if not user_indices:
        raise ValueError(f"{sample.get('conversation_id')} has no user message")
    if sample.get("media_placement") == "first_user":
        media_message_index = user_indices[0]
    else:
        media_message_index = user_indices[-1]
    conversation[media_message_index]["content"].insert(
        0,
        _stream_video_block(video_path, sample),
    )
    return conversation, current_question


def run_sample(
    backend: ConvQABackend,
    sample: dict[str, Any],
    history_mode: str,
    use_aiv: bool,
    media_cache: Path | None,
) -> dict[str, Any]:
    """Generate every causal turn in one normalized streaming sample."""
    validate_stream_sample(sample)
    generated: list[str] = []
    questions: list[str] = []
    references: list[str] = []
    turn_predictions: list[dict[str, Any]] = []
    sample_use_aiv = bool(sample.get("use_audio_in_video", use_aiv))
    backend_use_aiv = sample_use_aiv
    if hasattr(backend, "pop_reasoning_traces"):
        backend.pop_reasoning_traces()  # drop traces left over from a failed conversation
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
    row = {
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
    # The Nemotron client records per-turn traces (raw completion, token counts, frames); merge, the native
    # scorer and Grader B read only `answers` and `turn_predictions`.
    if getattr(backend, "thinking", False):
        row["reasoning_traces"] = backend.pop_reasoning_traces()  # pyre-ignore[16]
    return row


def _failure_row(
    sample: dict[str, Any], history_mode: str, model_name: str
) -> dict[str, Any]:
    """Build the denominator-preserving row written for a conversation whose generation failed."""
    turns = sample.get("turns") or []
    questions = [
        str(turn.get("question_template") or turn.get("question") or "") for turn in turns
    ]
    references = [str(turn.get("reference") or "") for turn in turns]
    turn_predictions = [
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
    ]
    return {
        "schema": STREAM_SCHEMA,
        "benchmark": sample.get("benchmark"),
        "task": sample.get("task"),
        "conversation_id": sample.get("conversation_id"),
        "video_path": sample.get("video_path"),
        "history_mode": history_mode,
        "history_policy": sample.get("history_policy"),
        "model": model_name,
        "questions": questions,
        "references": references,
        "answers": [""] * len(turns),
        "reference_interval": sample.get("reference_interval"),
        "turn_predictions": turn_predictions,
        "gen_error": True,
    }


def _sample_key(sample: dict[str, Any]) -> str:
    """Return the stable key used for sharding and resume."""
    return str(
        sample.get("conversation_id")
        or sample.get("video_path")
        or sample.get("video_uid")
        or ""
    )


def _completed_keys(path: Path) -> set[str]:
    """Load completed conversation keys from an existing prediction file."""
    if not path.exists():
        return set()
    return {_sample_key(row) for row in _iter_jsonl(path) if _sample_key(row)}


def run(args: argparse.Namespace) -> None:
    """Run streaming generation over one shard of a normalized manifest."""
    samples = list(_iter_jsonl(args.eval_jsonl))
    media_maps = backends.parse_media_path_maps(args.media_path_map)
    if media_maps:
        samples = [backends.rewrite_sample_media(sample, media_maps) for sample in samples]
    if args.limit:
        samples = samples[: args.limit]
    if args.num_shards <= 0:
        raise ValueError("--num_shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard_index must be in [0, num_shards)")
    samples = [
        sample
        for index, sample in enumerate(samples)
        if index % args.num_shards == args.shard_index
    ]
    logger.info("loaded %d streaming samples from %s", len(samples), args.eval_jsonl)
    if args.dry_run:
        for sample in samples:
            validate_stream_sample(sample)
        turns = sum(len(sample.get("turns") or []) for sample in samples)
        benchmarks = sorted({str(sample.get("benchmark") or "") for sample in samples})
        logger.info(
            "dry_run samples=%d turns=%d benchmarks=%s",
            len(samples),
            turns,
            benchmarks,
        )
        return

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _completed_keys(args.out_jsonl) if args.resume else set()
    pending = [sample for sample in samples if _sample_key(sample) not in completed]
    logger.info("pending=%d completed=%d", len(pending), len(samples) - len(pending))
    if not pending:
        logger.info("nothing to generate; %s is complete", args.out_jsonl)
        return

    backend = backends.load_backend(args, protocol="streaming")
    mode = "a" if args.resume and args.out_jsonl.exists() else "w"
    n_err = 0
    try:
        with args.out_jsonl.open(mode, encoding="utf-8") as writer:
            for idx, sample in enumerate(pending):
                try:
                    row = run_sample(
                        backend,
                        sample,
                        args.history_mode,
                        args.use_audio_in_video,
                        args.media_cache,
                    )
                except Exception:
                    # One unreadable clip must not take the shard down with it (decord raises
                    # `Out of bound indices` on a few clips). The conversation is still written, with empty
                    # answers and a `gen_error` flag, so the failure counts as wrong at scoring time
                    # instead of silently shrinking the denominator.
                    n_err += 1
                    logger.exception(
                        "generation failed on conversation_id=%s; recording empty answers",
                        sample.get("conversation_id"),
                    )
                    # OOMs can leave the CUDA allocator holding a large fragmented cache. Release it before
                    # continuing so one oversized conversation does not poison later conversations.
                    try:
                        import gc

                        import torch

                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception:
                        logger.debug("failed to clear CUDA cache after generation error", exc_info=True)
                    row = _failure_row(sample, args.history_mode, backend.name)
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.flush()
                logger.info(
                    "generated %d/%d conversation_id=%s turns=%d",
                    idx + 1,
                    len(pending),
                    row.get("conversation_id"),
                    len(row["answers"]),
                )
    finally:
        backends.free_backend(backend)
    logger.info(
        "wrote %s (%d conversations, %d failed)", args.out_jsonl, len(pending), n_err
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval_jsonl", type=Path, required=True)
    parser.add_argument("--out_jsonl", type=Path, required=True)
    parser.add_argument("--backend", choices=["qwen"], default="qwen")
    parser.add_argument("--model", default="qwen3_omni_30b_instruct")
    parser.add_argument(
        "--model_alias",
        default="",
        help="Optional result label; this does not change model loading.",
    )
    parser.add_argument("--adapter")
    parser.add_argument("--media_path_map", action="append", default=[])
    parser.add_argument(
        "--media_cache",
        type=Path,
        help="Cache for causal prefix clips and Wearable interval-frame videos.",
    )
    parser.add_argument(
        "--history_mode",
        choices=["predicted", "gold"],
        default="predicted",
        help="Expose the model's own earlier answers (predicted, the protocol) or the references (gold).",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--use_audio_in_video",
        action="store_true",
        default=DEFAULT_USE_AUDIO_IN_VIDEO,
    )
    return parser


def main() -> None:
    """Run the streaming generation CLI."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
