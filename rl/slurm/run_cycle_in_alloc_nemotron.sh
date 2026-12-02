#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Run one Nemotron cross-tokenizer OPD cycle (rollout -> teacher -> update) inside an EXISTING 1-node 8-GPU
# allocation via `srun --overlap` (same workers and task layout as the rl/slurm/submit_opd.sh stages:
# rollout = 1 task x 8 GPUs (8 vLLM servers), teacher = opd_teacher_worker_gemma.sh 4 tasks x 2 GPUs (the generic
# cross-tokenizer scorer), update = 1 task x 8 GPUs (4 ranks x 2 GPUs)). A stage whose outputs are complete is
# skipped on re-run (rollout: all shard done markers complete; teacher: all 4 done markers; update: adapter/).
# Usage: run_cycle_in_alloc_nemotron.sh JOBID CONFIG PROMPTS CYCLE_DIR [POLICY=__INITIAL__]
# Env passthrough: OPD_LIMIT OPD_MAX_STEPS OPD_EFFECTIVE_BATCH OPD_CANDIDATES OPD_CONCURRENCY.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
JOB=$1; CFG=$2; PROMPTS=$3; C=$4; POLICY=${5:-__INITIAL__}
export GRPO_CODE_DIR=${OMNISTREAM_REPO}
export OPD_CONFIG=${CFG} OPD_PROMPTS=${PROMPTS} OPD_CYCLE_DIR=${C} OPD_POLICY_CHECKPOINT=${POLICY}
export OPD_CANDIDATES=${OPD_CANDIDATES:-2} OPD_LIMIT=${OPD_LIMIT:-0}
W=${GRPO_CODE_DIR}/rl/slurm
mkdir -p "${C}/logs" "${C}/rollouts"
function log { echo "$(date -u +%FT%TZ) $*" >> "${C}/logs/alloc_driver.log"; }
if [[ -s "${C}/rollouts/shard-00000.done.json" ]] && grep -q '"complete": true' "${C}/rollouts/shard-00000.done.json"; then
  log "rollout complete; skipped"
else
  log "rollout start"
  SLURM_NNODES=1 SLURM_NODEID=0 srun --jobid="${JOB}" --overlap --ntasks=1 --gpus=8 --cpus-per-task=96 \
    bash "${W}/opd_rollout_worker_nemotron.sh" > "${C}/logs/rollout-alloc${JOB}.log" 2>&1
  bash "${W}/opd_rollout_cleanup_nemotron.sh" "${C}" 1 >> "${C}/logs/alloc_driver.log"
fi
if [[ $(grep -l '"complete": true' "${C}"/teacher/teacher-*.done.json 2>/dev/null | wc -l) -ge 4 ]]; then
  log "teacher complete; skipped"
else
  log "teacher start"
  srun --jobid="${JOB}" --overlap --ntasks=4 --gpus-per-task=2 --cpus-per-task=12 \
    bash "${W}/opd_teacher_worker_gemma.sh" > "${C}/logs/teacher-alloc${JOB}.log" 2>&1
fi
log "update start"
export OPD_MASTER_ADDR
OPD_MASTER_ADDR=$(squeue -j "${JOB}" -h -o %N)
export OPD_MASTER_PORT=$((20000 + JOB % 20000))
SLURM_NNODES=1 SLURM_NODEID=0 srun --jobid="${JOB}" --overlap --ntasks=1 --gpus=8 --cpus-per-task=96 \
  bash "${W}/opd_update_worker_nemotron.sh" > "${C}/logs/update-alloc${JOB}.log" 2>&1
log "cycle done"
