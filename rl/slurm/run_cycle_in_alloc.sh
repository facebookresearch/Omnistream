#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Run one Gemma cross-tokenizer OPD cycle (rollout -> teacher -> update) inside an EXISTING 1-node
# 8-GPU allocation via `srun --overlap` (same worker scripts and task layout as the
# run_opd_*_gemma.sbatch stages of rl/slurm/submit_opd.sh).
# Usage: run_cycle_in_alloc.sh JOBID CONFIG PROMPTS CYCLE_DIR [POLICY=__INITIAL__]
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
JOB=$1; CFG=$2; PROMPTS=$3; C=$4; POLICY=${5:-__INITIAL__}
export GRPO_CODE_DIR=${OMNISTREAM_REPO}
export OPD_CONFIG=${CFG} OPD_PROMPTS=${PROMPTS} OPD_CYCLE_DIR=${C} OPD_POLICY_CHECKPOINT=${POLICY} OPD_CANDIDATES=2 OPD_LIMIT=0
W=${GRPO_CODE_DIR}/rl/slurm
mkdir -p "${C}/logs" "${C}/rollouts"
echo "$(date -u +%FT%TZ) rollout start" >> "${C}/logs/alloc_driver.log"
srun --jobid="${JOB}" --overlap --ntasks=8 --gpus-per-task=1 --cpus-per-task=12 \
  bash "${W}/opd_rollout_worker_gemma.sh" > "${C}/logs/rollout-alloc${JOB}.log" 2>&1
echo "$(date -u +%FT%TZ) teacher start" >> "${C}/logs/alloc_driver.log"
srun --jobid="${JOB}" --overlap --ntasks=4 --gpus-per-task=2 --cpus-per-task=12 \
  bash "${W}/opd_teacher_worker_gemma.sh" > "${C}/logs/teacher-alloc${JOB}.log" 2>&1
echo "$(date -u +%FT%TZ) update start" >> "${C}/logs/alloc_driver.log"
export OPD_MASTER_ADDR
OPD_MASTER_ADDR=$(squeue -j "${JOB}" -h -o %N)
export OPD_MASTER_PORT=$((20000 + JOB % 20000))
srun --jobid="${JOB}" --overlap --ntasks=1 --gpus=8 --cpus-per-task=64 \
  bash "${W}/opd_update_worker_gemma.sh" > "${C}/logs/update-alloc${JOB}.log" 2>&1
echo "$(date -u +%FT%TZ) cycle done" >> "${C}/logs/alloc_driver.log"
