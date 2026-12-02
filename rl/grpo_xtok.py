#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-tokenizer GRPO update for a Nemotron-Omni or Gemma-4 student (wraps the OPD update trainers).

GRPO reuses the cross-tokenizer OPD update machinery unchanged
(`rl/nemotron/train.py`: HF + PEFT teacher forcing on 4 ranks x 2 GPUs, PPO ratio against the HF
cycle-start policy; `rl/gemma4/train.py`: 8 single-GPU ranks, ratio against the sampler log-probs;
both: token-level clipped surrogate `losses.opd_objective` + `kl_coefficient` x k3 KL to the frozen SFT
adapter, manual gradient all-reduce, adapter saved in the SFT adapter's layout). Only the advantage
differs: instead of the per-token teacher-minus-student log-ratio, every completion token carries its
completion's group-relative reward advantage `(r - mean_group) / std_group` over the prompt's candidates
(`examples.load_training_examples` / `normalize_group_advantages`, so zero-variance and single-candidate
groups are skipped exactly as in the Qwen GRPO run). Rewards come from
`rl/rewards/score_xtok.py` (gpt-oss-20b grader). All completion tokens are in the loss mask, as in
`qwen3_omni.train_grpo.completion_token_mask`. With a constant per-sequence advantage `opd_objective` is
`losses.grpo_objective` (masked token mean of the clipped surrogate + KL), i.e. the Qwen GRPO loss.

Mechanism: the trainer module's two OPD hooks are swapped before its `run()` executes:
`load_opd_examples` -> `load_grpo_examples` (rollouts joined with REWARD_DIR/judge-*.jsonl, policy and
judge fingerprints validated) and `xtok_teacher_identity` -> `rewards.judge.judge_identity` (the
manifest's `teacher_identity` field records the judge). Rank 0 then writes `grpo_summary.json` (data and
reward statistics, first/last step metrics), the stage's completion marker.

Usage (inside the update worker; the trainer module must be imported before torch so that the Nemotron
GPU-pair pinning runs first):
    OPD_PIN_GPU_PAIRS=1 torchrun --nproc-per-node 4 rl/grpo_xtok.py --family nemotron \
        --config CFG --rollout-dir CYCLE/rollouts --reward-dir CYCLE/rewards --output-dir CYCLE/update \
        --policy-checkpoint __INITIAL__ [--max-steps N --effective-batch-size B]
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

TRAINERS = {"nemotron": "rl.nemotron.train", "gemma": "rl.gemma4.train"}
STATS: dict[str, Any] = {}


def load_grpo_examples(
    rollout_paths: Sequence[Path],
    reward_paths: Sequence[Path],
    *,
    expected_policy_fingerprint: str,
    expected_judge_fingerprint: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """GRPO examples in the OPD trainers' format: rollout + per-token advantage + all-token answer mask."""

    from rl.examples import load_training_examples

    if not reward_paths:
        raise ValueError("no judge-*.jsonl reward shards")
    examples, stats = load_training_examples(
        rollout_paths, reward_paths,
        expected_policy_fingerprint=expected_policy_fingerprint,
        expected_judge_fingerprint=expected_judge_fingerprint,
    )
    advantages = [float(e["advantage"]) for e in examples]
    rewards = [float(e["reward"]) for e in examples]
    if not examples or not all(math.isfinite(a) for a in advantages):
        raise ValueError(f"no usable / non-finite GRPO advantages: {stats}")
    for example in examples:
        n = len(example["rollout"]["completion_token_ids"])
        example["token_advantages"] = [float(example["advantage"])] * n
        example["answer_mask"] = [True] * n
    stats = dict(stats)
    stats["advantage_abs_mean"] = sum(abs(a) for a in advantages) / len(advantages)
    stats["advantage_min"], stats["advantage_max"] = min(advantages), max(advantages)
    stats["training_reward_mean"] = sum(rewards) / len(rewards)
    STATS.update(stats)
    return examples, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--family", choices=sorted(TRAINERS), required=True)
    parser.add_argument("--reward-dir", type=Path, required=True)
    ours, rest = parser.parse_known_args()
    trainer = importlib.import_module(TRAINERS[ours.family])  # Nemotron: pins this rank's GPU pair before torch
    from rl.rewards.judge import judge_identity

    reward_paths = sorted(ours.reward_dir.glob("judge-*.jsonl"))

    def loader(rollout_paths, _teacher_paths, *, expected_policy_fingerprint, expected_teacher_fingerprint, advantage_clip):
        del advantage_clip
        return load_grpo_examples(
            rollout_paths, reward_paths,
            expected_policy_fingerprint=expected_policy_fingerprint,
            expected_judge_fingerprint=expected_teacher_fingerprint,
        )

    trainer.load_opd_examples = loader
    trainer.xtok_teacher_identity = judge_identity
    trainer.logging.basicConfig(level=trainer.logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = trainer.build_arg_parser().parse_args([*rest, "--teacher-dir", str(ours.reward_dir)])
    manifest = trainer.run(args)
    if int(os.environ.get("RANK", "0")) != 0:
        return
    if not manifest:
        sys.exit("trainer returned no manifest on rank 0")
    metrics = [json.loads(line) for line in (args.output_dir / "training_metrics.jsonl").read_text().splitlines() if line.strip()]
    done = json.loads((ours.reward_dir / "judge-00000.done.json").read_text())
    summary = {
        "schema": "grpo_xtok_update_summary_v1",
        "family": ours.family,
        "config": str(args.config.resolve()),
        "policy_checkpoint": str(args.policy_checkpoint),
        "data": STATS,
        "reward_stage": done.get("stats"),
        "optimizer_steps": manifest.get("optimizer_steps"),
        "world_size": manifest.get("world_size"),
        "effective_batch_size": manifest.get("effective_batch_size"),
        "learning_rate": manifest.get("learning_rate"),
        "kl_coefficient": manifest.get("kl_coefficient"),
        "adapter": str(args.output_dir / "adapter"),
        "adapter_relative_l2_change_vs_init": manifest.get("adapter_relative_l2_change_vs_init"),
        "trainable_tensors_changed": manifest.get("trainable_tensors_changed"),
        "first_step": metrics[0] if metrics else None,
        "last_step": metrics[-1] if metrics else None,
        "loss_finite": all(math.isfinite(float(m.get("loss", float("nan")))) for m in metrics),
    }
    (args.output_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("GRPO summary", json.dumps({k: v for k, v in summary.items() if k not in ("first_step",)}, default=str))


if __name__ == "__main__":
    main()
