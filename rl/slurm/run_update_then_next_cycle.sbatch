#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=grpo-update-next-cycle

set -euo pipefail

: "${GRPO_CODE_DIR:?}"
: "${GRPO_NEXT_PROMPTS:?}"
: "${GRPO_NEXT_CYCLE_DIR:?}"
: "${GRPO_NEXT_POLICY_CHECKPOINT:?}"

# Finish the current cycle's policy update using the ordinary update worker.
bash "${GRPO_CODE_DIR}/rl/slurm/run_policy_update.sbatch"

# Reuse the identical two-node allocation for the next cycle. This wrapper is
# only a QOS-submit-count optimization; rollout, judging, and updating still use
# the same stage scripts, fingerprints, resume checks, and output layout.
export GRPO_PROMPTS="${GRPO_NEXT_PROMPTS}"
export GRPO_CYCLE_DIR="${GRPO_NEXT_CYCLE_DIR}"
export GRPO_POLICY_CHECKPOINT="${GRPO_NEXT_POLICY_CHECKPOINT}"

bash "${GRPO_CODE_DIR}/rl/slurm/run_rollout_judge.sbatch"
bash "${GRPO_CODE_DIR}/rl/slurm/run_policy_update.sbatch"
