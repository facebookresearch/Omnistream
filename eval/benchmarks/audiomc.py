#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize and materialize the Hugging Face AudioMC benchmark."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Iterator

from eval.benchmarks.common import iter_jsonl, load_json_rows, STREAM_SCHEMA, validate_stream_sample

AUDIOMC_MAX_TURNS = 8
AUDIOMC_SYSTEM_PROMPT = ""


def _annotation_files(annotation_path: Path) -> list[Path]:
    """Return supported AudioMC parquet or JSON files in deterministic order."""
    if annotation_path.is_file():
        return [annotation_path]
    files = sorted(annotation_path.glob("*.parquet"))
    files.extend(sorted((annotation_path / "data").glob("*.parquet")))
    if not files:
        files = sorted(annotation_path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"no AudioMC parquet or JSONL files under {annotation_path}"
        )
    return files


def iter_audiomc_rows(
    annotation_path: Path,
    parquet_batch_size: int = 1,
) -> Iterator[dict[str, Any]]:
    """Yield AudioMC rows without retaining the full parquet dataset in memory."""
    if parquet_batch_size <= 0:
        raise ValueError("parquet_batch_size must be positive")
    for path in _annotation_files(annotation_path):
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            yield from iter_jsonl(path)
            continue
        if suffix == ".json":
            yield from load_json_rows(path)
            continue
        if suffix != ".parquet":
            raise ValueError(f"unsupported AudioMC annotation file {path}")
        try:
            import pyarrow.parquet as parquet
        except ImportError as error:
            raise RuntimeError(
                "pyarrow is required to prepare the official AudioMC parquet"
            ) from error
        parquet_file = parquet.ParquetFile(path)
        for row_group in range(parquet_file.num_row_groups):
            batches = parquet_file.iter_batches(
                batch_size=parquet_batch_size,
                row_groups=[row_group],
                use_threads=False,
            )
            for batch in batches:
                yield from batch.to_pylist()


def _conversation_directory(conversation_id: str) -> str:
    """Return a deterministic filesystem-safe AudioMC conversation directory."""
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", conversation_id).strip("._-")
    if not safe_id:
        safe_id = "conversation"
    if safe_id != conversation_id:
        digest = hashlib.sha256(conversation_id.encode()).hexdigest()[:10]
        safe_id = f"{safe_id}-{digest}"
    return safe_id


def _audio_bytes(value: Any) -> bytes | None:
    """Return embedded audio bytes from a Hugging Face audio value."""
    if not isinstance(value, dict):
        return None
    raw = value.get("bytes")
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = base64.b64decode(raw, validate=True)
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    if isinstance(raw, bytearray):
        raw = bytes(raw)
    if not isinstance(raw, bytes):
        raise TypeError(f"unsupported AudioMC embedded audio type {type(raw).__name__}")
    return raw


def _validate_wav_header(data: bytes, description: str) -> None:
    """Reject non-WAV media before it reaches an explicit-audio backend."""
    if len(data) < 12 or data[:4] not in {b"RIFF", b"RF64"} or data[8:12] != b"WAVE":
        raise ValueError(f"{description} is not a WAV file")


def _materialize_audio(
    value: Any,
    target: Path,
    source_root: Path | None,
) -> str:
    """Materialize one embedded or path-backed AudioMC turn as a deterministic WAV."""
    embedded = _audio_bytes(value)
    source_value = value.get("path") if isinstance(value, dict) else value
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")

    if embedded is not None:
        _validate_wav_header(embedded, str(target))
        if not target.exists() or target.stat().st_size != len(embedded):
            temporary.write_bytes(embedded)
            temporary.replace(target)
        return str(target.resolve())

    if not str(source_value or "").strip():
        raise ValueError(
            f"AudioMC turn has neither embedded bytes nor a source path: {value!r}"
        )
    source = Path(str(source_value))
    if not source.is_absolute() and source_root is not None:
        source = source_root / source
    if not source.exists():
        raise FileNotFoundError(source)
    with source.open("rb") as handle:
        _validate_wav_header(handle.read(12), str(source))
    if source.resolve() != target.resolve() and (
        not target.exists() or target.stat().st_size != source.stat().st_size
    ):
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    return str(target.resolve())


def _rubrics(value: Any) -> list[str]:
    """Normalize AudioMC's JSON-encoded rubric list."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("AudioMC rubric must be a JSON list of strings")
    return [item.strip() for item in value if item.strip()]


def validate_audiomc_sample(sample: dict[str, Any]) -> None:
    """Validate AudioMC's fixed-history, final-turn-only protocol."""
    conversation_id = str(sample["conversation_id"])
    if sample.get("history_policy") != "fixed_gold":
        raise ValueError(f"{conversation_id} must use fixed AudioMC gold history")
    if sample.get("generation_policy") != "final_turn_only":
        raise ValueError(f"{conversation_id} must generate only the final AudioMC turn")
    turns = sample["turns"]
    for turn_index, turn in enumerate(turns):
        if not str(turn.get("audio_path") or "").strip():
            raise ValueError(f"{conversation_id} turn {turn_index} has no audio_path")


def adapt_audiomc(
    rows: Iterable[dict[str, Any]],
    media_root: Path,
    source_root: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Convert Hugging Face AudioMC rows into final-turn audio conversations."""
    for row_index, row in enumerate(rows):
        conversation_id = str(row.get("id") or "").strip()
        if not conversation_id:
            raise ValueError(f"AudioMC row {row_index} has no id")
        axis = str(row.get("axis") or "unknown").strip()
        conversation_root = media_root / _conversation_directory(conversation_id)
        turns: list[dict[str, Any]] = []
        user_transcripts: list[str] = []
        assistant_transcripts: list[str | None] = []
        audio_paths: list[str] = []
        saw_gap = False
        for turn_number in range(1, AUDIOMC_MAX_TURNS + 1):
            audio = row.get(f"user_turn_{turn_number}_audio")
            transcript_value = row.get(f"user_turn_{turn_number}_transcript")
            transcript = str(transcript_value or "").strip()
            if audio is None and not transcript:
                saw_gap = bool(turns)
                continue
            if saw_gap:
                raise ValueError(
                    f"AudioMC {conversation_id} has a non-contiguous turn {turn_number}"
                )
            if audio is None or not transcript:
                raise ValueError(
                    f"AudioMC {conversation_id} turn {turn_number} is missing audio or transcript"
                )
            audio_path = _materialize_audio(
                audio,
                conversation_root / f"user_turn_{turn_number:02d}.wav",
                source_root,
            )
            assistant_value = row.get(f"assistant_turn_{turn_number}_transcript")
            assistant = (
                str(assistant_value).strip() if assistant_value is not None else None
            )
            turns.append(
                {
                    "turn_id": f"turn_{turn_number:02d}",
                    "user_transcript": transcript,
                    "reference": assistant or "",
                    "audio_path": audio_path,
                    "response_policy": "gold_history",
                    "metric": "context_only",
                }
            )
            user_transcripts.append(transcript)
            assistant_transcripts.append(assistant)
            audio_paths.append(audio_path)

        if not turns:
            raise ValueError(f"AudioMC {conversation_id} has no user turns")
        turns[-1]["response_policy"] = "answer"
        turns[-1]["metric"] = "audiomc_rubric"
        turns[-1]["is_final"] = True
        sample = {
            "schema": STREAM_SCHEMA,
            "benchmark": "audiomc",
            "task": axis,
            "axis": axis,
            "conversation_id": conversation_id,
            "system_prompt": AUDIOMC_SYSTEM_PROMPT,
            "history_policy": "fixed_gold",
            "generation_policy": "final_turn_only",
            "media_placement": "per_user_turn",
            "input_modality": "audio",
            "use_audio_in_video": False,
            "audio_paths": audio_paths,
            "user_transcripts": user_transcripts,
            "gold_assistant_transcripts": assistant_transcripts,
            "rubrics": _rubrics(row.get("rubric")),
            "turn_count": len(turns),
            "turns": turns,
            "metadata": {
                "official_split": "test",
                "id": conversation_id,
                "axis": axis,
                "turn_count": len(turns),
                "user_transcripts": user_transcripts,
                "gold_assistant_transcripts": assistant_transcripts,
            },
        }
        validate_audiomc_sample(sample)
        validate_stream_sample(sample)
        yield sample
