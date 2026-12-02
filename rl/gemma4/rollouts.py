#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate Gemma-4 student rollouts (old-policy token log-probs) for cross-tokenizer OPD.

Drop-in counterpart of `rl/qwen3_omni/rollouts.py` for a Gemma-4
student (`model.family: gemma4`): same CLI, shard/resume logic and record fields
(`completion_token_ids`, `old_token_logprobs`, `policy_fingerprint`, `rollout_fingerprint`, ...)
plus `student_media` (frames / audio cap actually used, replayed by `rl/gemma4/train.py`). Prompt
encoding and sampling live in `rl/gemma4/student.py` (Gemma eval route, batch-1 sampling).

Usage:
    python rl/gemma4/rollouts.py --config configs/opd_gemma4.yaml --prompts P.jsonl \
        --output CYCLE/rollouts/shard-00000.jsonl --done CYCLE/rollouts/shard-00000.done.json \
        --policy-checkpoint __INITIAL__ --candidates 2 --shard-index 0 --num-shards 16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from rl.gemma4.student import (
    generate_group,
    import_eval_route,
    load_student,
    resolve_student_policy,
    student_context_identity,
    student_policy_identity,
)
from rl.rollouts import ROLLOUT_SCHEMA, _prompt_seed, _select_prompts, load_completed_candidates, load_excluded_prompts
from rl.runtime import (
    InvalidPromptError,
    append_jsonl,
    atomic_write_json,
    load_yaml,
    record_fingerprint,
    repair_incomplete_jsonl_tail,
    sha256_file,
)

logger = logging.getLogger(__name__)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("bad shard index/count")
    config = load_yaml(args.config)
    candidate_count = args.candidates or int(config["rollout"]["candidates"])
    eval_module = import_eval_route(config)
    identity = student_policy_identity(config, args.policy_checkpoint)
    policy_fingerprint = str(identity["fingerprint"])
    context = student_context_identity(config, identity, eval_module)
    prompt_file_sha256 = sha256_file(args.prompts)
    sampling = {
        "candidate_count": candidate_count,
        "temperature": float(config["rollout"]["temperature"]),
        "top_p": float(config["rollout"]["top_p"]),
        "top_k": int(config["rollout"].get("top_k") or 0),
        "max_new_tokens": int(config["rollout"]["max_new_tokens"]),
        "seed": int(config.get("seed", 1337)),
        "prompt_limit": int(args.limit),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "batch1_sequential": True,
    }
    prompts = _select_prompts(args.prompts, args.limit, args.shard_index, args.num_shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors_path = args.output.with_suffix(".errors.jsonl")
    repair_incomplete_jsonl_tail(args.output)
    repair_incomplete_jsonl_tail(errors_path)
    completed = load_completed_candidates(
        args.output,
        expected_policy_fingerprint=policy_fingerprint,
        expected_rollout_context_fingerprint=str(context["fingerprint"]),
        expected_sampling=sampling,
        expected_prompt_file_sha256=prompt_file_sha256,
    )
    excluded = load_excluded_prompts(errors_path, policy_fingerprint, str(context["fingerprint"]))
    logger.info(
        "gemma rollout shard=%d/%d prompts=%d completed=%d excluded=%d policy=%s",
        args.shard_index, args.num_shards, len(prompts), len(completed), len(excluded), policy_fingerprint,
    )
    device = f"cuda:{int(os.environ.get('LOCAL_GPU', '0'))}"
    model, processor = load_student(config, args.policy_checkpoint, device=device, trainable=False, with_reference=False)
    written = failed = 0
    started = time.time()
    tokens = 0
    with args.output.open("a", encoding="utf-8") as writer, errors_path.open("a", encoding="utf-8") as error_writer:
        for prompt_index, prompt in enumerate(prompts, 1):
            if prompt["prompt_id"] in excluded:
                continue
            if all((prompt["prompt_id"], c) in completed for c in range(candidate_count)):
                continue
            seed = _prompt_seed(int(config.get("seed", 1337)), prompt["prompt_id"])
            try:
                candidates, media = generate_group(
                    model, processor, eval_module, prompt, config, candidate_count=candidate_count, seed=seed
                )
                for candidate in candidates:
                    key = (prompt["prompt_id"], int(candidate["candidate_id"]))
                    if key in completed:
                        continue
                    if len(candidate["completion_token_ids"]) != len(candidate["old_token_logprobs"]):
                        raise ValueError(f"token/log-prob length mismatch for {key}")
                    record = {
                        "schema": ROLLOUT_SCHEMA,
                        "student_family": "gemma4",
                        "prompt_id": prompt["prompt_id"],
                        "candidate_id": int(candidate["candidate_id"]),
                        "sample_type": prompt.get("sample_type"),
                        "completion_text": candidate["completion_text"],
                        "completion_token_ids": candidate["completion_token_ids"],
                        "old_token_logprobs": candidate["old_token_logprobs"],
                        "student_media": media,
                        "sampling": sampling,
                        "group_seed": seed,
                        "policy_fingerprint": policy_fingerprint,
                        "rollout_context_fingerprint": context["fingerprint"],
                        "prompt_file_sha256": prompt_file_sha256,
                        "source": prompt.get("source"),
                        "prompt": prompt,
                    }
                    record["rollout_fingerprint"] = record_fingerprint(record)
                    append_jsonl(writer, record)
                    writer.flush()
                    completed.add(key)
                    written += 1
                    tokens += len(candidate["completion_token_ids"])
            except InvalidPromptError as error:
                failed += 1
                excluded.add(str(prompt["prompt_id"]))
                logger.warning("excluding invalid prompt_id=%s: %s", prompt["prompt_id"], error)
                append_jsonl(error_writer, {
                    "prompt_id": prompt["prompt_id"], "error_type": type(error).__name__, "reason": str(error),
                    "policy_fingerprint": policy_fingerprint, "rollout_context_fingerprint": context["fingerprint"],
                    "terminal": True,
                })
            except Exception as error:  # noqa: BLE001 - logged and retried on resume
                failed += 1
                logger.exception("gemma rollout failed for prompt_id=%s", prompt["prompt_id"])
                append_jsonl(error_writer, {
                    "prompt_id": prompt["prompt_id"], "error_type": type(error).__name__, "reason": str(error),
                    "policy_fingerprint": policy_fingerprint, "rollout_context_fingerprint": context["fingerprint"],
                    "terminal": False,
                })
            if prompt_index % 10 == 0 or prompt_index <= 2:
                logger.info(
                    "processed %d/%d prompts; wrote=%d failed=%d tokens=%d %.1fs",
                    prompt_index, len(prompts), written, failed, tokens, time.time() - started,
                )
    active = {str(p["prompt_id"]) for p in prompts if p["prompt_id"] not in excluded}
    expected = len(active) * candidate_count
    shard_keys = {key for key in completed if key[0] in active}
    manifest = {
        "schema": "batch_grpo_rollout_shard_v1",
        "student_family": "gemma4",
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "prompt_file": str(args.prompts.resolve()),
        "prompt_file_sha256": prompt_file_sha256,
        "prompts": len(prompts),
        "expected_candidates": expected,
        "completed_candidates": len(shard_keys),
        "failed_prompts_this_run": failed,
        "excluded_invalid_prompts": len({p for p in excluded if p in {str(q["prompt_id"]) for q in prompts}}),
        "policy_checkpoint": str(resolve_student_policy(config, args.policy_checkpoint)),
        "policy_fingerprint": policy_fingerprint,
        "policy_identity": identity,
        "rollout_context_identity": context,
        "seconds": time.time() - started,
        "complete": len(shard_keys) == expected,
    }
    atomic_write_json(args.done, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"rollout shard incomplete: {len(shard_keys)}/{expected} candidates")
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
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest = run(build_arg_parser().parse_args())
    logger.info("gemma rollout result: %s", json.dumps({k: v for k, v in manifest.items() if "identity" not in k}))


if __name__ == "__main__":
    main()
