#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build speaking-only, video-disjoint Batch-GRPO prompt manifests."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from rl.runtime import (
    SILENT_TARGET,
    atomic_write_json,
    normalize_and_validate_media,
    prompt_messages,
    sha256_file,
    sha256_json,
    video_identity_keys,
)

logger = logging.getLogger(__name__)
ELIGIBLE_TYPES = {"reactive", "proactive"}
# Per-row reward fields copied to the top level of each prompt record (rl/rewards/judge.py reads them).
REWARD_FIELDS = (
    "reward_type",
    "answer",
    "accepted_answers",
    "forbidden_answers",
    "options",
    "answer_index",
    "speaker_names",
    "min_words",
    "reference_words",
    "pool_source",
    # Rubric rows (multi-turn pool rows): per-requirement checklist and one transcript per user turn.
    "requirements",
    "user_transcripts",
)
PROMPT_SCHEMA = "batch_grpo_prompt_v1"


def _sample_type(
    sample: dict[str, Any], default_sample_type: str | None = None
) -> tuple[str, bool]:
    value = str(sample.get("sample_type") or "").strip().lower()
    inferred = False
    if not value and default_sample_type:
        value = str(default_sample_type).strip().lower()
        inferred = True
    return value, inferred


def infer_video_uid(video_path: str | Path) -> str:
    """Recover the source-video identity used by the metadata-stripped streaming-QA export."""

    stem = Path(video_path).stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    parts = stem.split("_")
    if stem.startswith(("cc4d_", "egoexo4d_", "ha_", "avd_")) and len(parts) >= 2:
        return "_".join(parts[:2])
    if stem.startswith("paraling_") and len(parts) >= 3:
        return "_".join(parts[:3])
    if stem.startswith("hdepic_") and len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return stem


def is_eligible_speaking_row(
    sample: dict[str, Any], default_sample_type: str | None = None
) -> bool:
    """Return whether a row has an allowed type and a non-silent final target."""

    sample_type, _ = _sample_type(sample, default_sample_type)
    if sample_type not in ELIGIBLE_TYPES:
        return False
    try:
        _, target = prompt_messages(sample)
    except ValueError:
        return False
    return target != SILENT_TARGET


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _question_text(sample: dict[str, Any], prefix: list[dict[str, Any]]) -> str:
    for key in ("question", "query", "user_question", "transcript"):
        if str(sample.get(key) or "").strip():
            return str(sample[key]).strip()
    text = str(prefix[-1].get("content") or "")
    return " ".join(text.replace("<video>", "").replace("<audio>", "").split())


def _source_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in sample.items()
        if key not in {"messages", "videos", "audios"}
    }


def make_prompt_record(
    sample: dict[str, Any],
    *,
    source_path: Path,
    source_sha256: str,
    row_index: int,
    media_root: Path,
    require_media_exists: bool = True,
    default_sample_type: str | None = None,
    infer_missing_video_uid: bool = False,
    require_nonempty_question: bool = False,
) -> dict[str, Any]:
    """Validate one source row and hide its final assistant answer."""

    sample_type, sample_type_inferred = _sample_type(sample, default_sample_type)
    if sample_type not in ELIGIBLE_TYPES:
        raise ValueError(f"ineligible sample_type: {sample_type or '<missing>'}")
    normalized, ordered_media = normalize_and_validate_media(
        sample, media_root, require_exists=require_media_exists
    )
    video_uid_inferred = False
    if infer_missing_video_uid and not normalized.get("video_uid"):
        videos = normalized.get("videos") or []
        if videos:
            normalized["video_uid"] = infer_video_uid(videos[0])
            video_uid_inferred = True
    prefix, reference = prompt_messages(normalized)
    if reference == SILENT_TARGET:
        raise ValueError("silent target is excluded from answer-quality GRPO")
    question = _question_text(normalized, prefix)
    if require_nonempty_question and not question:
        raise ValueError("question/context is empty")
    prompt_id = hashlib.sha256(
        f"{source_sha256}:{row_index}".encode("utf-8")
    ).hexdigest()[:24]
    return {
        "schema": PROMPT_SCHEMA,
        "prompt_id": prompt_id,
        "sample_type": sample_type,
        "sample_type_inferred": sample_type_inferred,
        "video_uid": normalized.get("video_uid"),
        "video_uid_inferred": video_uid_inferred,
        "messages": prefix,
        "videos": normalized.get("videos") or [],
        "audios": normalized.get("audios") or [],
        "reference": reference,
        "question": question,
        "source": {
            "jsonl": str(source_path.resolve()),
            "jsonl_sha256": source_sha256,
            "row_index": row_index,
            "metadata": _source_metadata(normalized),
        },
        "media_order": [
            {"kind": kind, "path": path} for kind, path in ordered_media
        ],
        "video_keys": sorted(video_identity_keys(normalized)),
        **{key: normalized[key] for key in REWARD_FIELDS if normalized.get(key) is not None},
    }


def _video_components(prompts: list[dict[str, Any]]) -> list[list[int]]:
    """Join rows that share any video UID/path into indivisible split components."""

    union_find = _UnionFind(len(prompts))
    owner: dict[str, int] = {}
    for index, prompt in enumerate(prompts):
        for key in prompt["video_keys"]:
            if key in owner:
                union_find.union(index, owner[key])
            else:
                owner[key] = index
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for index in range(len(prompts)):
        groups[union_find.find(index)].append(index)
    return list(groups.values())


def split_video_disjoint(
    prompts: list[dict[str, Any]], validation_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a deterministic validation split without sharing a video identity."""

    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    if not prompts or validation_fraction == 0:
        return list(prompts), []
    components = _video_components(prompts)
    components.sort(
        key=lambda members: sha256_json(
            {"seed": seed, "prompt_ids": sorted(prompts[i]["prompt_id"] for i in members)}
        )
    )
    target = max(1, round(len(prompts) * validation_fraction))
    selected: list[list[int]] = []
    selected_count = 0
    for component in components:
        if selected_count >= target:
            break
        without_distance = abs(target - selected_count)
        with_distance = abs(target - (selected_count + len(component)))
        if with_distance <= without_distance or not selected:
            selected.append(component)
            selected_count += len(component)
    validation_indices = {index for component in selected for index in component}
    train = [prompt for i, prompt in enumerate(prompts) if i not in validation_indices]
    validation = [prompt for i, prompt in enumerate(prompts) if i in validation_indices]
    return train, validation


def partition_cycles(
    prompts: Iterable[dict[str, Any]], cycles: int, seed: int
) -> list[list[dict[str, Any]]]:
    """Partition prompts once, deterministically, with balanced cycle row counts."""

    if cycles <= 0:
        raise ValueError("cycles must be positive")
    ordered = sorted(
        prompts,
        key=lambda prompt: sha256_json(
            {"seed": seed, "prompt_id": prompt["prompt_id"]}
        ),
    )
    result: list[list[dict[str, Any]]] = [[] for _ in range(cycles)]
    for index, prompt in enumerate(ordered):
        cycle = index % cycles
        copied = dict(prompt)
        copied["cycle"] = cycle + 1
        copied["split"] = "train"
        result[cycle].append(copied)
    return result


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def build_manifests(
    input_jsonl: Path,
    output_dir: Path,
    *,
    validation_fraction: float,
    cycles: int,
    seed: int,
    media_root: Path | None = None,
    require_media_exists: bool = True,
    default_sample_type: str | None = None,
    infer_missing_video_uid: bool = False,
    require_nonempty_question: bool = False,
    limit: int = 0,
) -> dict[str, Any]:
    """Build all prompt, rejection, and manifest files."""

    source_sha256 = sha256_file(input_jsonl)
    root = media_root or input_jsonl.parent
    prompts: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counts: collections.Counter[str] = collections.Counter()
    total_rows = 0
    with input_jsonl.open(encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            total_rows += 1
            if limit and total_rows > limit:
                break
            try:
                sample = json.loads(line)
                if not isinstance(sample, dict):
                    raise ValueError("row is not a JSON object")
                prompts.append(
                    make_prompt_record(
                        sample,
                        source_path=input_jsonl,
                        source_sha256=source_sha256,
                        row_index=row_index,
                        media_root=root,
                        require_media_exists=require_media_exists,
                        default_sample_type=default_sample_type,
                        infer_missing_video_uid=infer_missing_video_uid,
                        require_nonempty_question=require_nonempty_question,
                    )
                )
            except Exception as error:  # per-row validation must not abort the full build
                reason = str(error)
                reason_counts[reason] += 1
                rejected.append(
                    {
                        "row_index": row_index,
                        "error_type": type(error).__name__,
                        "reason": reason,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "rejected.jsonl", rejected)
    train, validation = split_video_disjoint(prompts, validation_fraction, seed)
    if not train:
        top_reasons = reason_counts.most_common(10)
        raise ValueError(
            "prompt filtering/splitting produced no training rows; "
            f"scanned={total_rows}, eligible={len(prompts)}, "
            f"top_rejection_reasons={top_reasons}"
        )
    cycle_rows = partition_cycles(train, cycles, seed)
    validation_rows = [dict(prompt, split="validation", cycle=None) for prompt in validation]
    cycle_counts = []
    for cycle, rows in enumerate(cycle_rows, 1):
        cycle_counts.append(_write_jsonl(output_dir / f"train_cycle_{cycle}.jsonl", rows))
    validation_count = _write_jsonl(output_dir / "validation.jsonl", validation_rows)

    train_video_keys = {key for row in train for key in row["video_keys"]}
    validation_video_keys = {key for row in validation for key in row["video_keys"]}
    overlap = train_video_keys & validation_video_keys
    if overlap:
        raise AssertionError(f"video-disjoint split leaked keys: {sorted(overlap)[:3]}")

    manifest = {
        "schema": "batch_grpo_prompt_manifest_v1",
        "input_jsonl": str(input_jsonl.resolve()),
        "input_sha256": source_sha256,
        "seed": seed,
        "cycles": cycles,
        "validation_fraction_requested": validation_fraction,
        "validation_fraction_actual": (
            validation_count / len(prompts) if prompts else 0.0
        ),
        "total_rows_scanned": total_rows,
        "eligible_rows": len(prompts),
        "sample_type_inferred_rows": sum(
            bool(prompt.get("sample_type_inferred")) for prompt in prompts
        ),
        "video_uid_inferred_rows": sum(
            bool(prompt.get("video_uid_inferred")) for prompt in prompts
        ),
        "nonempty_question_rows": sum(bool(prompt.get("question")) for prompt in prompts),
        "require_nonempty_question": require_nonempty_question,
        "train_rows": len(train),
        "validation_rows": validation_count,
        "cycle_rows": cycle_counts,
        "rejected_rows": len(rejected),
        "rejection_reasons": dict(reason_counts),
        "video_key_overlap": 0,
    }
    manifest["fingerprint"] = sha256_json(manifest)
    atomic_write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--skip-media-existence-check", action="store_true")
    parser.add_argument("--require-nonempty-question", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    manifest = build_manifests(
        args.input,
        args.output_dir,
        validation_fraction=args.validation_fraction,
        cycles=args.cycles,
        seed=args.seed,
        media_root=args.media_root,
        require_media_exists=not args.skip_media_existence_check,
        require_nonempty_question=args.require_nonempty_question,
        limit=args.limit,
    )
    logger.info("built prompts: %s", json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
