#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=opd-rollout-gemma
# Gemma student rollouts: 8 workers x 1 GPU per node (OPD_* env vars set by rl/slurm/submit_opd.sh).
set -euo pipefail
: "${GRPO_CODE_DIR:?}" "${OPD_CONFIG:?}" "${OPD_PROMPTS:?}" "${OPD_CYCLE_DIR:?}" "${OPD_POLICY_CHECKPOINT:?}" "${OPD_CANDIDATES:?}"
mkdir -p "${OPD_CYCLE_DIR}/rollouts"
srun --exclusive --ntasks=$((SLURM_NNODES * 8)) --ntasks-per-node=8 --gpus-per-task=1 --cpus-per-task=12 \
  bash "${GRPO_CODE_DIR}/rl/slurm/opd_rollout_worker_gemma.sh"
