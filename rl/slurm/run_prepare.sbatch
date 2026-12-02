#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=grpo-prepare

set -euo pipefail

: "${GRPO_CODE_DIR:?}"
: "${GRPO_CONFIG:?}"

srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 \
  bash "${GRPO_CODE_DIR}/rl/slurm/prepare_worker.sh"

