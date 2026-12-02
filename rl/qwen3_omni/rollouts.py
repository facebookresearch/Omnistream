#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate grouped Qwen Omni candidates with old-policy token log-probabilities."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from rl.rollouts import ROLLOUT_SCHEMA, _prompt_seed, _select_prompts, load_completed_candidates, load_excluded_prompts
from rl.runtime import (
    append_jsonl,
    atomic_write_json,
    InvalidPromptError,
    iter_jsonl,
    load_omni_runtime,
    load_yaml,
    policy_identity,
    record_fingerprint,
    repair_incomplete_jsonl_tail,
    resolve_policy_checkpoint,
    rollout_context_identity,
    sha256_file,
)

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num-shards)")
    config = load_yaml(args.config)
    candidate_count = args.candidates or int(config["rollout"]["candidates"])
    if candidate_count < 2:
        raise ValueError("GRPO requires at least two candidates per prompt")
    identity = policy_identity(config, args.policy_checkpoint)
    policy_fingerprint = str(identity["fingerprint"])
    rollout_context = rollout_context_identity(config, identity)
    prompt_file_sha256 = sha256_file(args.prompts)
    sampling = {
        "candidate_count": candidate_count,
        "temperature": float(config["rollout"]["temperature"]),
        "top_p": float(config["rollout"]["top_p"]),
        "max_new_tokens": int(config["rollout"]["max_new_tokens"]),
        "seed": int(config.get("seed", 1337)),
        "prompt_limit": int(args.limit),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
    }
    if config["rollout"].get("top_k") is not None:
        sampling["top_k"] = int(config["rollout"]["top_k"])
    prompts = _select_prompts(
        args.prompts, args.limit, args.shard_index, args.num_shards
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors_path = args.output.with_suffix(".errors.jsonl")
    repair_incomplete_jsonl_tail(args.output)
    repair_incomplete_jsonl_tail(errors_path)
    completed = load_completed_candidates(
        args.output,
        expected_policy_fingerprint=policy_fingerprint,
        expected_rollout_context_fingerprint=str(rollout_context["fingerprint"]),
        expected_sampling=sampling,
        expected_prompt_file_sha256=prompt_file_sha256,
    )
    excluded = load_excluded_prompts(
        errors_path, policy_fingerprint, str(rollout_context["fingerprint"])
    )
    pending_prompt_count = sum(
        prompt["prompt_id"] not in excluded
        and any((prompt["prompt_id"], candidate) not in completed for candidate in range(candidate_count))
        for prompt in prompts
    )
    logger.info(
        "rollout shard=%d/%d prompts=%d pending_prompts=%d completed_candidates=%d policy=%s",
        args.shard_index,
        args.num_shards,
        len(prompts),
        pending_prompt_count,
        len(completed),
        policy_fingerprint,
    )
    if args.dry_run:
        return {
            "prompts": len(prompts),
            "pending_prompts": pending_prompt_count,
            "policy_fingerprint": policy_fingerprint,
        }

    runtime = load_omni_runtime(
        config, args.policy_checkpoint, for_training=False
    )
    if runtime.identity["fingerprint"] != policy_fingerprint:
        raise AssertionError("runtime policy identity changed during model loading")
    written = 0
    failed = 0
    with args.output.open("a", encoding="utf-8") as writer, errors_path.open(
        "a", encoding="utf-8"
    ) as error_writer:
        for prompt_index, prompt in enumerate(prompts, 1):
            if prompt["prompt_id"] in excluded:
                continue
            missing = [
                candidate
                for candidate in range(candidate_count)
                if (prompt["prompt_id"], candidate) not in completed
            ]
            if not missing:
                continue
            seed = _prompt_seed(int(config.get("seed", 1337)), prompt["prompt_id"])
            try:
                # Always regenerate the full deterministic group.  If an interruption left a
                # partial group on disk, only missing candidate IDs are appended.
                candidates = runtime.generate_group(
                    prompt,
                    config,
                    candidate_count=candidate_count,
                    seed=seed,
                )
                if len(candidates) != candidate_count:
                    raise RuntimeError(
                        f"model returned {len(candidates)} candidates, expected {candidate_count}"
                    )
                for candidate in candidates:
                    key = (prompt["prompt_id"], int(candidate["candidate_id"]))
                    if key in completed:
                        continue
                    if len(candidate["completion_token_ids"]) != len(
                        candidate["old_token_logprobs"]
                    ):
                        raise ValueError(f"token/log-prob length mismatch for {key}")
                    record = {
                        "schema": ROLLOUT_SCHEMA,
                        "prompt_id": prompt["prompt_id"],
                        "candidate_id": int(candidate["candidate_id"]),
                        "sample_type": prompt["sample_type"],
                        "completion_text": candidate["completion_text"],
                        "completion_token_ids": candidate["completion_token_ids"],
                        "old_token_logprobs": candidate["old_token_logprobs"],
                        "sampling": sampling,
                        "group_seed": seed,
                        "policy_fingerprint": policy_fingerprint,
                        "rollout_context_fingerprint": rollout_context["fingerprint"],
                        "prompt_file_sha256": prompt_file_sha256,
                        "source": prompt.get("source"),
                        "prompt": prompt,
                    }
                    for field in (
                        "completion_reasoning",
                        "completion_final_answer",
                        "thinking_present",
                        "thinking_closed",
                    ):
                        if field in candidate:
                            record[field] = candidate[field]
                    record["rollout_fingerprint"] = record_fingerprint(record)
                    append_jsonl(writer, record)
                    completed.add(key)
                    written += 1
            except InvalidPromptError as error:
                failed += 1
                excluded.add(str(prompt["prompt_id"]))
                logger.warning(
                    "excluding invalid prompt_id=%s: %s", prompt["prompt_id"], error
                )
                append_jsonl(
                    error_writer,
                    {
                        "prompt_id": prompt["prompt_id"],
                        "error_type": type(error).__name__,
                        "reason": str(error),
                        "policy_fingerprint": policy_fingerprint,
                        "rollout_context_fingerprint": rollout_context["fingerprint"],
                        "terminal": True,
                    },
                )
            except Exception as error:
                failed += 1
                logger.exception("rollout failed for prompt_id=%s", prompt["prompt_id"])
                append_jsonl(
                    error_writer,
                    {
                        "prompt_id": prompt["prompt_id"],
                        "error_type": type(error).__name__,
                        "reason": str(error),
                        "policy_fingerprint": policy_fingerprint,
                        "rollout_context_fingerprint": rollout_context["fingerprint"],
                        "terminal": False,
                    },
                )
            if prompt_index % 10 == 0:
                logger.info(
                    "processed %d/%d prompts; wrote=%d failed=%d",
                    prompt_index,
                    len(prompts),
                    written,
                    failed,
                )

    active_prompt_ids = {
        str(prompt["prompt_id"])
        for prompt in prompts
        if prompt["prompt_id"] not in excluded
    }
    expected = len(active_prompt_ids) * candidate_count
    prompt_ids = {str(prompt["prompt_id"]) for prompt in prompts}
    shard_keys = {key for key in completed if key[0] in active_prompt_ids}
    manifest = {
        "schema": "batch_grpo_rollout_shard_v1",
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "prompt_file": str(args.prompts.resolve()),
        "prompt_file_sha256": prompt_file_sha256,
        "prompts": len(prompts),
        "expected_candidates": expected,
        "completed_candidates": len(shard_keys),
        "failed_prompts_this_run": failed,
        "excluded_invalid_prompts": len(
            {prompt_id for prompt_id in excluded if prompt_id in prompt_ids}
        ),
        "policy_checkpoint": (
            str(resolve_policy_checkpoint(config, args.policy_checkpoint) or "__INITIAL__")
        ),
        "policy_fingerprint": policy_fingerprint,
        "policy_identity": identity,
        "rollout_context_identity": rollout_context,
        "complete": len(shard_keys) == expected,
    }
    if config.get("model", {}).get("thinking"):
        thinking_records = [
            record
            for record in iter_jsonl(args.output)
            if str(record.get("prompt_id")) in active_prompt_ids
        ]
        manifest["thinking"] = {
            "records": len(thinking_records),
            "present": sum(bool(record.get("thinking_present")) for record in thinking_records),
            "closed": sum(bool(record.get("thinking_closed")) for record in thinking_records),
            "nonempty_final_answers": sum(
                bool(str(record.get("completion_final_answer") or "").strip())
                for record in thinking_records
            ),
        }
    atomic_write_json(args.done, manifest)
    if not manifest["complete"]:
        raise RuntimeError(
            f"rollout shard incomplete: {len(shard_keys)}/{expected} candidates"
        )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--done", type=Path, required=True)
    parser.add_argument("--policy-checkpoint")
    parser.add_argument("--candidates", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    manifest = run(build_arg_parser().parse_args())
    logger.info("rollout result: %s", json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
