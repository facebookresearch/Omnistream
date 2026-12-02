# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rollout records shared by the three students' samplers: schema, prompt selection and resume.

`qwen3_omni/rollouts.py` (HF generate), `gemma4/rollouts.py` (HF, batch 1) and `nemotron/rollouts.py` (vLLM on
the merged policy) all write `ROLLOUT_SCHEMA` records: one line per (prompt, candidate) with the completion token
ids and the unwarped old-policy log-probs, keyed by `candidate_key`. The helpers below pick this shard's prompts
(`_select_prompts`), derive per-prompt sampling seeds (`_prompt_seed`) and resume an interrupted shard
(`load_completed_candidates`, `load_excluded_prompts`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from rl.runtime import iter_jsonl

ROLLOUT_SCHEMA = "batch_grpo_rollout_v1"


def candidate_key(record: dict[str, Any]) -> tuple[str, int]:
    return str(record["prompt_id"]), int(record["candidate_id"])


def load_completed_candidates(
    output_path: Path,
    *,
    expected_policy_fingerprint: str,
    expected_rollout_context_fingerprint: str,
    expected_sampling: dict[str, Any],
    expected_prompt_file_sha256: str,
) -> set[tuple[str, int]]:
    """Read an append-only shard and reject duplicates or stale-policy records."""

    completed: set[tuple[str, int]] = set()
    if not output_path.exists():
        return completed
    for record in iter_jsonl(output_path):
        if record.get("schema") != ROLLOUT_SCHEMA:
            raise ValueError(f"unexpected rollout schema in {output_path}")
        if record.get("policy_fingerprint") != expected_policy_fingerprint:
            raise ValueError(
                f"stale policy fingerprint in {output_path}: "
                f"{record.get('policy_fingerprint')} != {expected_policy_fingerprint}"
            )
        if (
            record.get("rollout_context_fingerprint")
            != expected_rollout_context_fingerprint
        ):
            raise ValueError(f"runtime/media-setting mismatch in {output_path}")
        if record.get("sampling") != expected_sampling:
            raise ValueError(f"sampling-parameter mismatch in {output_path}")
        if record.get("prompt_file_sha256") != expected_prompt_file_sha256:
            raise ValueError(f"prompt-manifest mismatch in {output_path}")
        key = candidate_key(record)
        if key in completed:
            raise ValueError(f"duplicate rollout candidate in {output_path}: {key}")
        completed.add(key)
    return completed


def load_excluded_prompts(
    errors_path: Path,
    expected_policy_fingerprint: str,
    expected_rollout_context_fingerprint: str,
) -> set[str]:
    excluded: set[str] = set()
    if not errors_path.exists():
        return excluded
    for record in iter_jsonl(errors_path):
        if (
            record.get("terminal")
            and record.get("policy_fingerprint") == expected_policy_fingerprint
            and record.get("rollout_context_fingerprint")
            == expected_rollout_context_fingerprint
        ):
            excluded.add(str(record["prompt_id"]))
    return excluded


def _prompt_seed(base_seed: int, prompt_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{prompt_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _select_prompts(
    prompt_path: Path, limit: int, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    prompts = list(iter_jsonl(prompt_path))
    if limit:
        prompts = prompts[:limit]
    return [
        prompt
        for index, prompt in enumerate(prompts)
        if index % num_shards == shard_index
    ]
