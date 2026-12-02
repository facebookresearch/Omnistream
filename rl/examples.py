# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training examples of one update: rollouts joined with their rewards (GRPO) or teacher scores (OPD).

Both loaders validate that every record belongs to the same rollout set (policy, rollout, judge or teacher
fingerprints) before any example is built:

* `load_training_examples` (GRPO): rollouts + judge rewards -> one example per completion with its group-relative
  advantage (`losses.normalize_group_advantages`; single-candidate and zero-variance groups are skipped).
* `load_opd_examples` (OPD): rollouts + teacher token log-probs -> one example per completion with per-token
  advantages (`losses.opd_token_advantages`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from rl.losses import normalize_group_advantages, opd_token_advantages, summarize_teacher_records
from rl.runtime import iter_jsonl, record_fingerprint

def _rollout_fingerprint(record: Mapping[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "rollout_fingerprint"}
    actual = record_fingerprint(body)
    if record.get("rollout_fingerprint") != actual:
        raise ValueError(
            f"corrupt rollout record {record.get('prompt_id')}/{record.get('candidate_id')}"
        )
    return actual


def load_training_examples(
    rollout_paths: Sequence[Path],
    reward_paths: Sequence[Path],
    *,
    expected_policy_fingerprint: str,
    expected_judge_fingerprint: str | None = None,
    expected_sampling: Mapping[str, Any] | None = None,
    expected_rollout_context_fingerprint: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join rollouts/rewards, validate fingerprints, and assign group advantages."""

    rollouts: dict[tuple[str, int], dict[str, Any]] = {}
    prompt_file_fingerprints: set[str] = set()
    for record in iter_jsonl(rollout_paths):
        key = (str(record["prompt_id"]), int(record["candidate_id"]))
        if key in rollouts:
            raise ValueError(f"duplicate rollout candidate: {key}")
        if record.get("policy_fingerprint") != expected_policy_fingerprint:
            raise ValueError(
                f"rollout {key} policy fingerprint does not match the source checkpoint"
            )
        if (
            expected_rollout_context_fingerprint is not None
            and record.get("rollout_context_fingerprint")
            != expected_rollout_context_fingerprint
        ):
            raise ValueError(f"rollout {key} has stale media/runtime settings")
        if expected_sampling is not None:
            for name, expected in expected_sampling.items():
                if record.get("sampling", {}).get(name) != expected:
                    raise ValueError(
                        f"rollout {key} sampling field {name!r} does not match: "
                        f"{record.get('sampling', {}).get(name)!r} != {expected!r}"
                    )
        _rollout_fingerprint(record)
        if len(record.get("completion_token_ids") or []) != len(
            record.get("old_token_logprobs") or []
        ):
            raise ValueError(f"rollout {key} has mismatched token/log-prob lengths")
        if not all(math.isfinite(float(value)) for value in record["old_token_logprobs"]):
            raise ValueError(f"rollout {key} has non-finite old-policy log probabilities")
        prompt_file_fingerprints.add(str(record.get("prompt_file_sha256")))
        rollouts[key] = record
    if len(prompt_file_fingerprints) > 1:
        raise ValueError(
            f"rollout shards mix prompt manifests: {prompt_file_fingerprints}"
        )

    rewards: dict[tuple[str, int], dict[str, Any]] = {}
    judge_fingerprints: set[str] = set()
    for record in iter_jsonl(reward_paths):
        key = (str(record["prompt_id"]), int(record["candidate_id"]))
        if key in rewards:
            raise ValueError(f"duplicate reward candidate: {key}")
        rollout = rollouts.get(key)
        if rollout is None:
            raise ValueError(f"reward has no matching rollout: {key}")
        if record.get("policy_fingerprint") != expected_policy_fingerprint:
            raise ValueError(f"reward {key} has a stale policy fingerprint")
        if record.get("rollout_fingerprint") != rollout["rollout_fingerprint"]:
            raise ValueError(f"reward {key} refers to a different rollout")
        judge_fingerprints.add(str(record.get("judge_fingerprint")))
        if (
            expected_judge_fingerprint is not None
            and record.get("judge_fingerprint") != expected_judge_fingerprint
        ):
            raise ValueError(f"reward {key} has a stale judge fingerprint")
        rewards[key] = record
    if len(judge_fingerprints) > 1:
        raise ValueError(f"mixed judge fingerprints: {judge_fingerprints}")
    missing_reward_keys = set(rollouts) - set(rewards)
    if missing_reward_keys:
        raise ValueError(
            f"{len(missing_reward_keys)} rollout candidates have no judge record; "
            f"first={sorted(missing_reward_keys)[:3]}"
        )

    by_prompt: dict[str, list[tuple[dict[str, Any], float]]] = {}
    failed_rewards = 0
    for key, rollout in rollouts.items():
        reward_record = rewards.get(key)
        if reward_record is None or reward_record.get("status") != "ok":
            failed_rewards += 1
            continue
        reward = reward_record.get("reward")
        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            failed_rewards += 1
            continue
        reward = float(reward)
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError(f"reward out of range for {key}: {reward}")
        by_prompt.setdefault(key[0], []).append((rollout, reward))

    examples: list[dict[str, Any]] = []
    skipped_too_few = 0
    skipped_zero_variance = 0
    for prompt_id, group in sorted(by_prompt.items()):
        normalized = normalize_group_advantages([reward for _, reward in group])
        if normalized is None:
            if len(group) < 2:
                skipped_too_few += 1
            else:
                skipped_zero_variance += 1
            continue
        for (rollout, reward), advantage in zip(group, normalized):
            if not rollout["completion_token_ids"]:
                continue
            examples.append(
                {
                    "rollout": rollout,
                    "reward": reward,
                    "advantage": advantage,
                }
            )
    stats = {
        "rollout_records": len(rollouts),
        "reward_records": len(rewards),
        "failed_rewards": failed_rewards,
        "prompt_groups_with_valid_rewards": len(by_prompt),
        "skipped_groups_too_few_scores": skipped_too_few,
        "skipped_groups_zero_variance": skipped_zero_variance,
        "training_completions": len(examples),
        "judge_fingerprint": next(iter(judge_fingerprints), None),
        "prompt_file_sha256": next(iter(prompt_file_fingerprints), None),
    }
    return examples, stats


def load_opd_examples(
    rollout_paths: Sequence[Path],
    teacher_paths: Sequence[Path],
    *,
    expected_policy_fingerprint: str,
    expected_teacher_fingerprint: str,
    advantage_clip: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join rollouts with teacher scores, validate fingerprints, and attach token advantages."""

    rollouts: dict[tuple[str, int], dict[str, Any]] = {}
    for record in iter_jsonl(rollout_paths):
        key = (str(record["prompt_id"]), int(record["candidate_id"]))
        if key in rollouts:
            raise ValueError(f"duplicate rollout {key}")
        if record.get("policy_fingerprint") != expected_policy_fingerprint:
            raise ValueError(f"rollout {key} policy fingerprint does not match the student")
        body = {k: v for k, v in record.items() if k != "rollout_fingerprint"}
        if record_fingerprint(body) != record.get("rollout_fingerprint"):
            raise ValueError(f"corrupt rollout {key}")
        rollouts[key] = record
    examples: list[dict[str, Any]] = []
    joined: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for record in iter_jsonl(teacher_paths):
        key = (str(record["prompt_id"]), int(record["candidate_id"]))
        if key in seen:
            raise ValueError(f"duplicate teacher record {key}")
        seen.add(key)
        rollout = rollouts.get(key)
        if rollout is None:
            raise ValueError(f"teacher record without rollout {key}")
        if record.get("rollout_fingerprint") != rollout["rollout_fingerprint"]:
            raise ValueError(f"teacher record {key} refers to a different rollout")
        if record.get("teacher_fingerprint") != expected_teacher_fingerprint:
            raise ValueError(f"teacher record {key} has a stale teacher fingerprint")
        mask = [bool(value) for value in record["answer_mask"]]
        if not any(mask):
            continue
        advantages = opd_token_advantages(
            record["teacher_token_logprobs"], rollout["old_token_logprobs"], mask, advantage_clip=advantage_clip
        )
        examples.append({"rollout": rollout, "token_advantages": advantages, "answer_mask": mask})
        joined.append({**record, "old_token_logprobs": rollout["old_token_logprobs"]})
    stats = {
        "rollout_records": len(rollouts),
        "teacher_records": len(seen),
        "training_completions": len(examples),
        "unscored_rollouts": len(set(rollouts) - seen),
        "teacher_summary": summarize_teacher_records(joined),
    }
    return examples, stats
