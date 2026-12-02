#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One cross-tokenizer GRPO cycle (rollout -> judge reward -> update) inside an EXISTING 1-node 8-GPU allocation.
# Same stage layout as rl/slurm/run_cycle_in_alloc{,_nemotron}.sh, with the teacher stage replaced by CPU reward
# scoring through the gpt-oss-20b grader server (rl/rewards/score_xtok.py, runs on the batch host):
#   rollout  nemotron: rl/slurm/opd_rollout_worker_nemotron.sh (8 vLLM TP1 servers on the merged policy, 1 shard)
#            gemma:    rl/slurm/opd_rollout_worker_gemma.sh x 8 tasks (HF generate, 1 GPU each, 8 shards)
#   reward   rl/slurm/grpo_reward_worker.sh (no GPU)
#   update   rl/slurm/grpo_update_worker_{nemotron,gemma}.sh (4 ranks x 2 GPUs / 8 ranks x 1 GPU)
# A stage whose outputs are complete is skipped on re-run (requeue-safe); rollout workers also resume partial shards.
# Usage: run_grpo_cycle_in_alloc.sh JOBID FAMILY(nemotron|gemma) CONFIG PROMPTS CYCLE_DIR [POLICY=__INITIAL__]
# Env passthrough: GRPO_LIMIT (prompts, 0 = all), GRPO_MAX_STEPS, GRPO_EFFECTIVE_BATCH, GRPO_CANDIDATES (default: the
#   config's rollout.candidates), GRPO_CONCURRENCY (rollout requests in flight), GRPO_JUDGE_CONCURRENCY, GRPO_GPUS (GPUs of
#   the allocation, default 8; smoke tests use 4: Nemotron 4 vLLM servers / 2 update ranks, Gemma 4 shards / 4 ranks).
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
JOB=$1; FAMILY=$2; CFG=$3; PROMPTS=$4; C=$5; POLICY=${6:-__INITIAL__}
export GRPO_CODE_DIR=${OMNISTREAM_REPO}
W=${GRPO_CODE_DIR}/rl/slurm
X=${GRPO_CODE_DIR}/rl/slurm
CANDS=${GRPO_CANDIDATES:-$(sed -n 's/^  candidates: *//p' "${CFG}" | head -n 1)}
export OPD_CONFIG=${CFG} OPD_PROMPTS=${PROMPTS} OPD_CYCLE_DIR=${C} OPD_POLICY_CHECKPOINT=${POLICY}
export OPD_CANDIDATES=${CANDS} OPD_LIMIT=${GRPO_LIMIT:-0} OPD_CONCURRENCY=${GRPO_CONCURRENCY:-48}
export OPD_MAX_STEPS=${GRPO_MAX_STEPS:-0} OPD_EFFECTIVE_BATCH=${GRPO_EFFECTIVE_BATCH:-}
GPUS=${GRPO_GPUS:-8}
case ${FAMILY} in
  nemotron) NSHARDS=1; export GRPO_UPDATE_RANKS=$((GPUS / 2)) ;;
  gemma) NSHARDS=${GPUS}; export GRPO_UPDATE_RANKS=${GPUS} ;;
  *) echo "unknown FAMILY ${FAMILY}" >&2; exit 2 ;;
esac
mkdir -p "${C}/logs" "${C}/rollouts" "${C}/rewards"
function log { echo "$(date -u +%FT%TZ) $*" | tee -a "${C}/logs/alloc_driver.log"; }
function rollouts_complete {
  local ok=0 i f
  for (( i = 0; i < NSHARDS; i++ )); do
    f=${C}/rollouts/shard-$(printf '%05d' "${i}").done.json
    if [[ -s ${f} ]] && grep -q '"complete": true' "${f}"; then ok=$((ok + 1)); fi
  done
  (( ok == NSHARDS ))
}
log "cycle ${C} family=${FAMILY} policy=${POLICY} prompts=${PROMPTS} candidates=${CANDS} limit=${OPD_LIMIT} gpus=${GPUS} job=${JOB}"

# Stage 1: student rollouts (group of CANDS completions per prompt).
if rollouts_complete; then
  log "rollout complete; skipped"
else
  log "rollout start"
  if [[ ${FAMILY} == nemotron ]]; then
    SLURM_NNODES=1 SLURM_NODEID=0 srun --jobid="${JOB}" --overlap --ntasks=1 --gpus="${GPUS}" --cpus-per-task=$((12 * GPUS)) \
      bash "${W}/opd_rollout_worker_nemotron.sh" > "${C}/logs/rollout-alloc${JOB}.log" 2>&1 || true
    bash "${W}/opd_rollout_cleanup_nemotron.sh" "${C}" 1 >> "${C}/logs/alloc_driver.log"
  else
    srun --jobid="${JOB}" --overlap --ntasks="${GPUS}" --gpus-per-task=1 --cpus-per-task=12 \
      bash "${W}/opd_rollout_worker_gemma.sh" > "${C}/logs/rollout-alloc${JOB}.log" 2>&1 || true
  fi
  rollouts_complete || { log "rollout incomplete; see ${C}/logs/rollout-alloc${JOB}.log"; exit 3; }
  log "rollout done"
fi

# Stage 2: judge rewards (CPU on the batch host).
if [[ -s ${C}/rewards/judge-00000.done.json ]] && grep -q '"complete": true' "${C}/rewards/judge-00000.done.json"; then
  log "reward complete; skipped"
else
  log "reward start"
  NSHARDS=${NSHARDS} bash "${X}/grpo_reward_worker.sh" > "${C}/logs/reward-alloc${JOB}.log" 2>&1 \
    || { log "reward stage failed; see ${C}/logs/reward-alloc${JOB}.log"; exit 4; }
  log "reward done"
fi

# Stage 3: GRPO update.
if [[ -s ${C}/update/grpo_summary.json && -s ${C}/update/adapter/adapter_model.safetensors ]]; then
  log "update complete; skipped"
else
  log "update start"
  export OPD_MASTER_ADDR
  OPD_MASTER_ADDR=$(squeue -j "${JOB}" -h -o %N)
  export OPD_MASTER_PORT=$((20000 + JOB % 20000))
  if [[ ${FAMILY} == nemotron ]]; then
    SLURM_NNODES=1 SLURM_NODEID=0 srun --jobid="${JOB}" --overlap --ntasks=1 --gpus="${GPUS}" --cpus-per-task=$((12 * GPUS)) \
      bash "${X}/grpo_update_worker_nemotron.sh" > "${C}/logs/update-alloc${JOB}.log" 2>&1 || true
  else
    SLURM_NNODES=1 SLURM_NODEID=0 srun --jobid="${JOB}" --overlap --ntasks=1 --gpus="${GPUS}" --cpus-per-task=$((8 * GPUS)) \
      bash "${X}/grpo_update_worker_gemma.sh" > "${C}/logs/update-alloc${JOB}.log" 2>&1 || true
  fi
  [[ -s ${C}/update/grpo_summary.json ]] || { log "update failed; see ${C}/logs/update-alloc${JOB}.log"; exit 5; }
  log "update done"
fi
log "cycle done: ${C}/update/adapter"
