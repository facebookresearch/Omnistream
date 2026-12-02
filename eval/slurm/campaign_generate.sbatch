#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: multi-node campaign generation. Runs the prepare stage of `python -m eval.run` on the batch
# host, one generation shard per Slurm task (campaign_worker.sh -> `python -m eval.run --stage generate --shard_index
# $SLURM_PROCID --num_shards $SLURM_NTASKS`), then the merge. Score afterwards with campaign_score.sbatch.
#
# Usage:
#   mkdir -p logs
#   BENCHMARK=qivd,omnistream_st BACKBONE=qwen3_omni RUN_ID=my_run RUN_CHECKPOINT=/path/to/checkpoint-N \
#     sbatch --nodes=2 ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} \
#     eval/slurm/campaign_generate.sbatch
#
# Scale with nodes, not shards per node: each node runs two 2-GPU shards. Resume a run with the node count that
# wrote it (shard files are per index). Qwen3-Omni and Gemma-4 only; Nemotron generation runs inside one job
# (eval_campaign.sbatch).
#
# Env: as eval_campaign.sbatch; TASKS_PER_NODE (2) and GPUS_PER_TASK (2) must match the #SBATCH header.
#SBATCH -N 1
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=20
#SBATCH --mem=500G
#SBATCH -t 16:00:00
#SBATCH -J omnistream_campaign_generate
#SBATCH -o logs/campaign_generate_%x_%j.log

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
# Optional: activate a virtualenv with the eval dependencies (pip install -e ".[eval]").
if [[ -n "${OMNISTREAM_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "${OMNISTREAM_VENV}/bin/activate"
fi
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU

BENCHMARK=${BENCHMARK:?BENCHMARK is required}
BACKBONE=${BACKBONE:-qwen3_omni}
RUN_ID=${RUN_ID:?RUN_ID is required}
TASKS_PER_NODE=${TASKS_PER_NODE:-2}
GPUS_PER_TASK=${GPUS_PER_TASK:-2}
NUM_SHARDS=$(( ${SLURM_NNODES:-1} * TASKS_PER_NODE ))
PY=${PYTHON:-python3}
RUN_ARGS=(--benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID}")
if [[ -n "${RUN_CHECKPOINT:-}" ]]; then
  RUN_ARGS+=(--checkpoint "${RUN_CHECKPOINT}")
fi
export PYTHON=${PY} GPUS_PER_TASK

"${PY}" -m eval.run "${RUN_ARGS[@]}" --stage prepare
LOG_DIR=$("${PY}" -m eval.run "${RUN_ARGS[@]}" --stage merge --num_shards "${NUM_SHARDS}" --dry_run \
  | "${PY}" -c 'import json, sys; print(json.load(sys.stdin)["settings"]["result_root"])')
echo "$(date -Is) START job=${SLURM_JOB_ID:-local} run=${RUN_ID} shards=${NUM_SHARDS} logs=${LOG_DIR}/shard_%t.{log,err}"
srun --nodes="${SLURM_NNODES:-1}" --ntasks="${NUM_SHARDS}" --ntasks-per-node="${TASKS_PER_NODE}" \
  --gpus-per-task="${GPUS_PER_TASK}" --cpus-per-task="${SLURM_CPUS_PER_TASK:-20}" --kill-on-bad-exit=1 \
  --output="${LOG_DIR}/shard_%t.log" --error="${LOG_DIR}/shard_%t.err" \
  bash "${OMNISTREAM_REPO}/eval/slurm/campaign_worker.sh" "${RUN_ARGS[@]}" --stage generate --num_shards "${NUM_SHARDS}"
"${PY}" -m eval.run "${RUN_ARGS[@]}" --stage merge --num_shards "${NUM_SHARDS}"
echo "$(date -Is) DONE generation run=${RUN_ID}; score with campaign_score.sbatch"
