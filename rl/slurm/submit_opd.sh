#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Submit one OPD cycle as three chained Slurm jobs: student rollouts -> teacher scoring -> update.
# Usage: rl/slurm/submit_opd.sh CONFIG PROMPTS CYCLE_DIR [POLICY_CHECKPOINT=__INITIAL__]
# Env overrides: SLURM_ACCOUNT / SLURM_QOS (passed to sbatch as -A / -q when set; OPD_QOS overrides SLURM_QOS),
#   OPD_ROLLOUT_NODES (2), OPD_TEACHER_NODES (1),
#   OPD_UPDATE_NODES (2; Gemma 1), OPD_CANDIDATES (2), OPD_LIMIT (0 = all prompts), OPD_MAX_STEPS (0),
#   OPD_AFTER (job id the first job waits on), OPD_SKIP_ROLLOUT=1 (rollouts done), OPD_TIME_ROLLOUT/TEACHER/UPDATE,
#   OPD_EFFECTIVE_BATCH (Gemma update only; overrides train.effective_batch_size, e.g. for smoke tests).
# The config's `model.family` selects the stages: qwen3_omni uses run_opd_{rollout,teacher,update}.sbatch;
#   gemma4 selects the cross-tokenizer Gemma-student stages (run_opd_{rollout,teacher,update}_gemma.sbatch:
#   rl/gemma4/rollouts.py, rl/teacher/score_xtok.py, rl/gemma4/train.py);
#   nemotron_omni selects run_opd_rollout_nemotron.sbatch (vLLM on the merged policy,
#   rl/nemotron/rollouts.py), the same cross-tokenizer teacher stage as Gemma (run_opd_teacher_gemma.sbatch runs
#   the family-agnostic rl/teacher/score_xtok.py) and run_opd_update_nemotron.sbatch (rl/nemotron/train.py,
#   4 ranks x 2 GPUs per node; OPD_UPDATE_NODES default 1). OPD_CONCURRENCY = rollout requests in flight per node.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
# If a later sbatch is rejected (e.g. by a per-user submit limit), cancel the stages already submitted so no orphan
# teacher/update job is left pending on DependencyNeverSatisfied.
RJ=""; TJ=""; UJ=""
function cancel_partial {
  local rc=$?
  if [[ -z "${UJ}" ]]; then
    for j in ${RJ} ${TJ}; do [[ "${j}" =~ ^[0-9]+$ ]] && scancel "${j}" 2>/dev/null; done
    echo "submit_opd: submission incomplete; cancelled rollout=${RJ:-none} teacher=${TJ:-none}" >&2
  fi
  exit "${rc}"
}
trap cancel_partial ERR
CONFIG=$(readlink -f "$1"); PROMPTS=$(readlink -f "$2"); CYCLE_DIR="$3"; POLICY="${4:-__INITIAL__}"
CODE=${OMNISTREAM_REPO}
G="${CODE}/rl/slurm"
QOS=${OPD_QOS:-${SLURM_QOS:-}}
FAMILY=$(sed -n 's/^  family: *//p' "${CONFIG}" | head -n 1 | tr -d "\"' ")
RSUF=""; TSUF=""; USUF=""
UPDATE_NODES_DEFAULT=2
if [[ "${FAMILY}" == gemma4 ]]; then RSUF=_gemma; TSUF=_gemma; USUF=_gemma; UPDATE_NODES_DEFAULT=1; fi
if [[ "${FAMILY}" == nemotron_omni ]]; then RSUF=_nemotron; TSUF=_gemma; USUF=_nemotron; UPDATE_NODES_DEFAULT=1; fi
mkdir -p "${CYCLE_DIR}/logs"
COMMON="ALL,GRPO_CODE_DIR=${CODE},OPD_CONFIG=${CONFIG},OPD_PROMPTS=${PROMPTS},OPD_CYCLE_DIR=${CYCLE_DIR},OPD_POLICY_CHECKPOINT=${POLICY},OPD_CANDIDATES=${OPD_CANDIDATES:-2},OPD_LIMIT=${OPD_LIMIT:-0},OPD_MAX_STEPS=${OPD_MAX_STEPS:-0},OPD_VERIFY_RELOAD=${OPD_VERIFY_RELOAD:-0},OPD_EFFECTIVE_BATCH=${OPD_EFFECTIVE_BATCH:-},OPD_CONCURRENCY=${OPD_CONCURRENCY:-48}"
DEP=()
if [[ -n "${OPD_AFTER:-}" ]]; then DEP=(--dependency "afterok:${OPD_AFTER}"); fi
if [[ "${OPD_SKIP_ROLLOUT:-0}" == 1 ]]; then
  # Rollouts already complete (all shard done markers present): start at teacher scoring.
  RJ=skipped
  TDEP=("${DEP[@]}")
else
  RJ=$(sbatch --parsable ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${QOS:+-q "$QOS"} --nodes "${OPD_ROLLOUT_NODES:-2}" \
    --time "${OPD_TIME_ROLLOUT:-24:00:00}" "${DEP[@]}" --output "${CYCLE_DIR}/logs/rollout-%j.log" \
    --export "${COMMON}" "${G}/run_opd_rollout${RSUF}.sbatch")
  TDEP=(--dependency "afterok:${RJ}")
fi
TJ=$(sbatch --parsable ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${QOS:+-q "$QOS"} --nodes "${OPD_TEACHER_NODES:-1}" \
  --time "${OPD_TIME_TEACHER:-12:00:00}" "${TDEP[@]}" --output "${CYCLE_DIR}/logs/teacher-%j.log" \
  --export "${COMMON}" "${G}/run_opd_teacher${TSUF}.sbatch")
UJ=$(sbatch --parsable ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${QOS:+-q "$QOS"} --nodes "${OPD_UPDATE_NODES:-${UPDATE_NODES_DEFAULT}}" \
  --time "${OPD_TIME_UPDATE:-24:00:00}" --dependency "afterok:${TJ}" --output "${CYCLE_DIR}/logs/update-%j.log" \
  --export "${COMMON}" "${G}/run_opd_update${USUF}.sbatch")
echo "rollout=${RJ} teacher=${TJ} update=${UJ}"
