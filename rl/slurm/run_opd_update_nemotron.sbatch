#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=opd-update-nemo
# Nemotron OPD policy update: per node 4 data-parallel ranks x 2 GPUs (device_map split).
set -euo pipefail
: "${GRPO_CODE_DIR:?}" "${OPD_CONFIG:?}" "${OPD_CYCLE_DIR:?}" "${OPD_POLICY_CHECKPOINT:?}"
export OPD_MASTER_ADDR
OPD_MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
export OPD_MASTER_PORT=${OPD_MASTER_PORT:-$((20000 + SLURM_JOB_ID % 20000))}
srun --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96 \
  bash "${GRPO_CODE_DIR}/rl/slurm/opd_update_worker_nemotron.sh"
