#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=8
#SBATCH --job-name=grpo-update

set -euo pipefail

: "${GRPO_CODE_DIR:?}"
: "${GRPO_CONFIG:?}"
: "${GRPO_CYCLE_DIR:?}"
: "${GRPO_POLICY_CHECKPOINT:?}"
: "${GRPO_UPDATE_NODES:?}"
: "${GRPO_GPUS_PER_NODE:?}"

export GRPO_MASTER_ADDR
GRPO_MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export GRPO_MASTER_PORT=${GRPO_MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}

srun --nodes="${GRPO_UPDATE_NODES}" --ntasks="${GRPO_UPDATE_NODES}" --ntasks-per-node=1 \
  --gpus-per-node="${GRPO_GPUS_PER_NODE}" \
  bash "${GRPO_CODE_DIR}/rl/slurm/update_worker.sh"
