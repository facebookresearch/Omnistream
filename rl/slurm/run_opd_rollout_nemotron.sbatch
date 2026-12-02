#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=opd-rollout-nemo
# Nemotron student rollouts: per node 8 vLLM TP1 servers on the merged policy + one sampling
# client (OPD_* env vars set by rl/slurm/submit_opd.sh). Removes the per-cycle merged copy once every shard is complete.
set -euo pipefail
: "${GRPO_CODE_DIR:?}" "${OPD_CONFIG:?}" "${OPD_PROMPTS:?}" "${OPD_CYCLE_DIR:?}" "${OPD_POLICY_CHECKPOINT:?}" "${OPD_CANDIDATES:?}"
mkdir -p "${OPD_CYCLE_DIR}/rollouts"
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96 \
  bash "${GRPO_CODE_DIR}/rl/slurm/opd_rollout_worker_nemotron.sh"
bash "${GRPO_CODE_DIR}/rl/slurm/opd_rollout_cleanup_nemotron.sh" "${OPD_CYCLE_DIR}" "${SLURM_NNODES}"
