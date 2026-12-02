#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate OmniStream-Bench multi-turn (ConvQA) predictions turn by turn.

Each manifest row is a multi-turn conversation in the harness format (`messages` with `<video>` / `<audio>`
tags, `videos`, `audios`). Turn k sees the conversation prefix up to its user message; with
`history_mode="predicted"` (the benchmark protocol) the earlier assistant turns are the model's own answers.
Used by `eval.generate.campaign` (`convqa` datasets); `python -m eval.generate.multi_turn` runs one shard
standalone.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

from eval.models import backends as core

AUD_TAG = core.AUD_TAG
VID_TAG = core.VID_TAG
ConvQABackend = core.MultiturnBackend

logger: logging.Logger = logging.getLogger(__name__)


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield non-empty JSONL rows from `path`."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _assistant_turns(sample: dict[str, Any]) -> int:
    """Return the number of assistant turns in a multi-turn SFT sample."""
    return sum(
        1 for message in sample["messages"] if message.get("role") == "assistant"
    )


def _structured_user_blocks(
    text: str,
    videos: list[str],
    audios: list[str],
    video_index: int,
    audio_index: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Replace inline media tags in one user message with structured content blocks."""
    blocks: list[dict[str, Any]] = []
    for part in core.base._split_media_tags(text):
        if part == VID_TAG:
            blocks.append(
                {
                    "type": "video",
                    "video": videos[video_index],
                    "fps": core.DEFAULT_FPS,
                    "max_frames": core.DEFAULT_MAX_FRAMES,
                    "max_pixels": core.DEFAULT_VIDEO_MAX_PIXELS,
                    "min_pixels": core.DEFAULT_VIDEO_MIN_PIXELS,
                }
            )
            video_index += 1
        elif part == AUD_TAG:
            blocks.append({"type": "audio", "audio": audios[audio_index]})
            audio_index += 1
        elif part.strip():
            blocks.append({"type": "text", "text": part.strip()})
    if not blocks:
        blocks = [{"type": "text", "text": ""}]
    return blocks, video_index, audio_index


def build_convqa_prefix(
    sample: dict[str, Any],
    upto_turn: int,
    generated_answers: list[str],
    history_mode: str,
) -> list[dict[str, Any]]:
    """Build a structured conversation ending at the current user turn."""
    messages = sample["messages"]
    videos = list(sample.get("videos") or [])
    audios = list(sample.get("audios") or [])
    last_user_index = 2 * upto_turn + 1
    conversation: list[dict[str, Any]] = []
    video_index = 0
    audio_index = 0
    assistant_index = 0
    for message_index, message in enumerate(messages[: last_user_index + 1]):
        role = message["role"]
        text = message.get("content", "") or ""
        if role == "user":
            blocks, video_index, audio_index = _structured_user_blocks(
                text, videos, audios, video_index, audio_index
            )
            conversation.append({"role": "user", "content": blocks})
        elif role == "assistant":
            content = (
                generated_answers[assistant_index]
                if history_mode == "predicted"
                else text
            )
            conversation.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": content}],
                }
            )
            assistant_index += 1
        else:
            conversation.append(
                {"role": role, "content": [{"type": "text", "text": text}]}
            )
        if message_index == last_user_index:
            break
    return conversation


def _question_text(sample: dict[str, Any], turn_index: int) -> str:
    """Return the canonical question text for a user turn."""
    questions = sample.get("questions") or []
    if turn_index < len(questions) and str(questions[turn_index]).strip():
        return str(questions[turn_index]).strip()
    turn_metadata = sample.get("turn_metadata") or []
    if turn_index < len(turn_metadata):
        metadata = turn_metadata[turn_index] or {}
        question = metadata.get("question") or metadata.get("q")
        if str(question or "").strip():
            return str(question).strip()
    text = sample["messages"][2 * turn_index + 1].get("content", "") or ""
    return " ".join(text.replace(VID_TAG, "").replace(AUD_TAG, "").split())


def run_sample(
    backend: ConvQABackend,
    sample: dict[str, Any],
    history_mode: str,
    use_aiv: bool,
    media_cache: Path | None = None,
) -> dict[str, Any]:
    """Generate all turns for one ConvQA sample."""
    del media_cache
    generated: list[str] = []
    references: list[str] = []
    questions: list[str] = []
    for turn_index in range(_assistant_turns(sample)):
        conversation = build_convqa_prefix(sample, turn_index, generated, history_mode)
        generated.append(backend.generate(conversation, use_aiv))
        references.append(
            (sample["messages"][2 * turn_index + 2].get("content") or "").strip()
        )
        questions.append(_question_text(sample, turn_index))
    return {
        "conversation_id": sample.get("conversation_id"),
        "video_uid": sample.get("video_uid"),
        "video_path": sample.get("video_path"),
        "audio_path": sample.get("audio_path"),
        "source": sample.get("source"),
        "required_modality": sample.get("required_modality"),
        "turn_ids": sample.get("turn_ids"),
        "turn_metadata": sample.get("turn_metadata"),
        "history_mode": history_mode,
        "model": backend.name,
        "questions": questions,
        "references": references,
        "answers": generated,
    }


def load_backend(args: argparse.Namespace) -> ConvQABackend:
    """Load the selected shared multimodal backend."""
    return core.load_backend(args)


def free_backend(backend: ConvQABackend) -> None:
    """Release resources owned by a shared multimodal backend."""
    core.free_backend(backend)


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
    """Run generation over a ConvQA manifest shard."""
    samples = list(_iter_jsonl(args.eval_jsonl))
    media_maps = core.parse_media_path_maps(args.media_path_map)
    if media_maps:
        samples = [core.rewrite_sample_media(sample, media_maps) for sample in samples]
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
    logger.info("loaded %d ConvQA samples", len(samples))
    if args.dry_run:
        logger.info(
            "dry_run samples=%d turns=%d",
            len(samples),
            sum(_assistant_turns(sample) for sample in samples),
        )
        return

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    completed = _completed_keys(args.out_jsonl) if args.resume else set()
    pending = [sample for sample in samples if _sample_key(sample) not in completed]
    if not pending:
        logger.info("nothing to generate; %s is complete", args.out_jsonl)
        return

    backend = load_backend(args)
    mode = "a" if args.resume and args.out_jsonl.exists() else "w"
    failed = 0
    try:
        with args.out_jsonl.open(mode, encoding="utf-8") as writer:
            for index, sample in enumerate(pending):
                try:
                    row = run_sample(
                        backend,
                        sample,
                        args.history_mode,
                        args.use_audio_in_video,
                        args.media_cache,
                    )
                except Exception:
                    failed += 1
                    logger.exception(
                        "generation failed for conversation_id=%s",
                        sample.get("conversation_id"),
                    )
                    turns = _assistant_turns(sample)
                    row = {
                        "conversation_id": sample.get("conversation_id"),
                        "video_uid": sample.get("video_uid"),
                        "source": sample.get("source"),
                        "history_mode": args.history_mode,
                        "model": backend.name,
                        "questions": [
                            _question_text(sample, turn) for turn in range(turns)
                        ],
                        "references": [
                            (
                                sample["messages"][2 * turn + 2].get("content") or ""
                            ).strip()
                            for turn in range(turns)
                        ],
                        "answers": [""] * turns,
                        "gen_error": True,
                    }
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.flush()
                logger.info(
                    "generated %d/%d conversation_id=%s turns=%d",
                    index + 1,
                    len(pending),
                    row.get("conversation_id"),
                    len(row["answers"]),
                )
    finally:
        free_backend(backend)
    logger.info("wrote %s (%d failed)", args.out_jsonl, failed)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the ConvQA generation argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_jsonl", type=Path, required=True)
    parser.add_argument("--out_jsonl", type=Path, required=True)
    core.add_backend_arguments(parser)
    parser.add_argument(
        "--media_cache",
        type=Path,
        help="Unused by ConvQA manifests (their clips are already causal); accepted for symmetry.",
    )
    parser.add_argument(
        "--history_mode",
        choices=["predicted", "gold"],
        default="predicted",
        help="Use model-generated prior answers for the standard ConvQA setting.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def main() -> None:
    """Run the ConvQA generation CLI."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
