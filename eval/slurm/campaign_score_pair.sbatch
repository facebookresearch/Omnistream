#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: score two merged campaigns of the same benchmarks side by side (e.g. the pretrained
# model and a fine-tuned checkpoint), one gpt-oss-20b grader server per GPU, then publish both.
#
# Usage:
#   BENCHMARK=qivd,omnistream_st BACKBONE=qwen3_omni RUN_ID_A=pretrained RUN_ID_B=my_run RUN_CHECKPOINT_B=/path/ckpt \
#     sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} eval/slurm/campaign_score_pair.sbatch
#
# Env: BENCHMARK, BACKBONE, RUN_ID_A / RUN_ID_B, optional RUN_CHECKPOINT_A / RUN_CHECKPOINT_B (as used for
# generation), PYTHON.
#SBATCH -N 1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH -t 48:00:00
#SBATCH -J omnistream_campaign_score_pair
#SBATCH -o logs/campaign_score_pair_%x_%j.log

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
PY=${PYTHON:-python3}
ARGS_A=(--benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID_A:?RUN_ID_A is required}")
ARGS_B=(--benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID_B:?RUN_ID_B is required}")
if [[ -n "${RUN_CHECKPOINT_A:-}" ]]; then ARGS_A+=(--checkpoint "${RUN_CHECKPOINT_A}"); fi
if [[ -n "${RUN_CHECKPOINT_B:-}" ]]; then ARGS_B+=(--checkpoint "${RUN_CHECKPOINT_B}"); fi

"${PY}" -m eval.run "${ARGS_A[@]}" --stage score --grader_gpus 0 --grader_port 18000 &
PID_A=$!
"${PY}" -m eval.run "${ARGS_B[@]}" --stage score --grader_gpus 1 --grader_port 18100 &
PID_B=$!
set +e
wait "${PID_A}"; STATUS_A=$?
wait "${PID_B}"; STATUS_B=$?
set -e
if [[ "${STATUS_A}" != 0 || "${STATUS_B}" != 0 ]]; then
  echo "paired scoring failed: ${RUN_ID_A}=${STATUS_A} ${RUN_ID_B}=${STATUS_B}" >&2
  exit 3
fi
"${PY}" -m eval.run "${ARGS_A[@]}" --stage publish
"${PY}" -m eval.run "${ARGS_B[@]}" --stage publish
