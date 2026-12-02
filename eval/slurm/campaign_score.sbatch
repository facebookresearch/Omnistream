#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: score and publish a merged campaign (after campaign_generate.sbatch). `python -m eval.run`
# starts the gpt-oss-20b grader server on GPU 0 (eval/serve_grader.sh campaign), runs
# `python -m eval.scoring.campaign` and writes results/<run_id>/<benchmark>/{metrics,score_summary}.json.
#
# Usage:
#   BENCHMARK=qivd,omnistream_st BACKBONE=qwen3_omni RUN_ID=my_run RUN_CHECKPOINT=/path/to/checkpoint-N \
#     sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} eval/slurm/campaign_score.sbatch
#
# Env: as campaign_generate.sbatch (the same BENCHMARK / BACKBONE / RUN_ID / RUN_CHECKPOINT identify the run).
#SBATCH -N 1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH -t 48:00:00
#SBATCH -J omnistream_campaign_score
#SBATCH -o logs/campaign_score_%x_%j.log

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
# Optional: activate a virtualenv with the eval dependencies (pip install -e ".[eval]").
if [[ -n "${OMNISTREAM_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "${OMNISTREAM_VENV}/bin/activate"
fi

BENCHMARK=${BENCHMARK:?BENCHMARK is required}
BACKBONE=${BACKBONE:-qwen3_omni}
RUN_ID=${RUN_ID:?RUN_ID is required}
PY=${PYTHON:-python3}
RUN_ARGS=(--benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID}")
if [[ -n "${RUN_CHECKPOINT:-}" ]]; then
  RUN_ARGS+=(--checkpoint "${RUN_CHECKPOINT}")
fi
"${PY}" -m eval.run "${RUN_ARGS[@]}" --stage score
"${PY}" -m eval.run "${RUN_ARGS[@]}" --stage publish
