#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: one run on the campaign benchmarks (QIVD, OmniStream-Bench ST / MT, AudioMC) on one
# 4-GPU node. Everything happens in `python -m eval.run`: adapter normalization, two 2-GPU generation shards (or the
# Nemotron vLLM servers + 32 CPU clients), merge, the gpt-oss-20b grader server on GPU 0, scoring and publishing.
#
# Usage (Slurm writes the job log to ./logs/, so create it first):
#   mkdir -p logs
#   BENCHMARK=qivd,omnistream_st BACKBONE=qwen3_omni RUN_ID=my_run RUN_CHECKPOINT=/path/to/checkpoint-N \
#     sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} eval/slurm/eval_campaign.sbatch
#
# Env: OMNISTREAM_REPO / OMNISTREAM_STORAGE / OMNISTREAM_WORKSPACE (configs/paths.example.env); BENCHMARK
# (qivd,omnistream_st | omnistream_mt | audiomc, or any comma-joined subset); BACKBONE (qwen3_omni | gemma4 |
# nemotron); RUN_ID; optional RUN_CHECKPOINT (LoRA checkpoint, empty = pretrained), PYTHON, EVAL_ARGS (extra
# `python -m eval.run` arguments, e.g. "--limit 8" for a smoke test), OMNISTREAM_VENV (virtualenv to activate).
#
# Multi-node generation: eval/slurm/campaign_generate.sbatch + campaign_score.sbatch run the same
# stages with N x 2 shards.
#SBATCH -N 1
# Two shards per node (two GPUs each): each shard holds a full model plus decord video buffers in host
# memory.
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=40
#SBATCH --mem=500G
#SBATCH -t 16:00:00
#SBATCH -J omnistream_eval_campaign
#SBATCH -o logs/eval_campaign_%x_%j.log

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
# Optional: activate a virtualenv with the eval dependencies (pip install -e ".[eval]").
if [[ -n "${OMNISTREAM_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "${OMNISTREAM_VENV}/bin/activate"
fi
# A job submitted from inside another Slurm job inherits that job's SLURM_MEM_* values; drop them so srun
# steps (vLLM servers) get this job's own allocation.
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU

BENCHMARK=${BENCHMARK:?BENCHMARK is required, e.g. qivd,omnistream_st}
BACKBONE=${BACKBONE:-qwen3_omni}
RUN_ID=${RUN_ID:?RUN_ID is required}
# shellcheck disable=SC2086
"${PYTHON:-python3}" -m eval.run \
  --benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID}" \
  ${RUN_CHECKPOINT:+--checkpoint "${RUN_CHECKPOINT}"} ${EVAL_ARGS:-}
