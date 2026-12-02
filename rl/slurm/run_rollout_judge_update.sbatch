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
#SBATCH --job-name=grpo-rollout-judge-update

set -euo pipefail

# A combined tail stage is useful when the cluster QOS submit-count limit does
# not leave room for separate dependent rollout/judge and update jobs. Both
# stages require the same two-node, eight-GPU-per-node allocation, so retaining
# the allocation is safe and preserves the normal stage implementations.
bash "${GRPO_CODE_DIR:?}/rl/slurm/run_rollout_judge.sbatch"
bash "${GRPO_CODE_DIR}/rl/slurm/run_policy_update.sbatch"
