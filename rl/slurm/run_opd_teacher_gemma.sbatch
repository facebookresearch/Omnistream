#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=opd-teacher-xtok
# Cross-tokenizer teacher scoring of Gemma student rollouts: 4 workers x 2 GPUs per node.
set -euo pipefail
: "${GRPO_CODE_DIR:?}" "${OPD_CONFIG:?}" "${OPD_CYCLE_DIR:?}"
srun --exclusive --ntasks=$((SLURM_NNODES * 4)) --ntasks-per-node=4 --gpus-per-task=2 --cpus-per-task=12 \
  bash "${GRPO_CODE_DIR}/rl/slurm/opd_teacher_worker_gemma.sh"
