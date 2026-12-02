#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --cpus-per-gpu=12
#SBATCH --job-name=grpo-rollout-judge

set -euo pipefail

: "${GRPO_CODE_DIR:?}"
: "${GRPO_CONFIG:?}"
: "${GRPO_PROMPTS:?}"
: "${GRPO_CYCLE_DIR:?}"
: "${GRPO_POLICY_CHECKPOINT:?}"
: "${GRPO_ROLLOUT_WORKERS:?}"
: "${GRPO_ROLLOUT_GPUS:?}"
: "${GRPO_JUDGE_REPLICAS:?}"

mapfile -t GRPO_NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
if [[ ${#GRPO_NODES[@]} -lt 2 ]]; then
  echo "rollout/judge stage requires two allocated nodes" >&2
  exit 2
fi

mkdir -p "${GRPO_CYCLE_DIR}/rollouts" "${GRPO_CYCLE_DIR}/rewards" "${GRPO_CYCLE_DIR}/logs"

srun --exclusive --nodes=1 --nodelist="${GRPO_NODES[0]}" \
  --ntasks="${GRPO_ROLLOUT_WORKERS}" --gpus-per-task="${GRPO_ROLLOUT_GPUS}" \
  --cpus-per-task=12 \
  bash "${GRPO_CODE_DIR}/rl/slurm/rollout_worker.sh" &
GRPO_ROLLOUT_STEP_PID=$!

srun --exclusive --nodes=1 --nodelist="${GRPO_NODES[1]}" \
  --ntasks="${GRPO_JUDGE_REPLICAS}" --gpus-per-task=1 --cpus-per-task=12 \
  bash "${GRPO_CODE_DIR}/rl/slurm/judge_worker.sh" &
GRPO_JUDGE_STEP_PID=$!

cleanup_steps() {
  kill "${GRPO_ROLLOUT_STEP_PID}" "${GRPO_JUDGE_STEP_PID}" 2>/dev/null || true
}
trap cleanup_steps EXIT INT TERM

set +e
wait "${GRPO_ROLLOUT_STEP_PID}"
GRPO_ROLLOUT_STATUS=$?
set -e
if [[ ${GRPO_ROLLOUT_STATUS} -ne 0 ]]; then
  echo "rollout step failed with status ${GRPO_ROLLOUT_STATUS}" >&2
  exit "${GRPO_ROLLOUT_STATUS}"
fi
wait "${GRPO_JUDGE_STEP_PID}"
trap - EXIT INT TERM
