#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: one run on one streaming benchmark (EgoConv or OmniMMI) on one 8-GPU node.
# `python -m eval.run` audits the manifest, generates with `eval.generate.streaming_shards` (Qwen3-Omni: four 2-GPU
# shards; Gemma-4: eight 1-GPU shards; Nemotron: vLLM servers on all GPUs + 32 CPU clients), merges, computes the
# native metrics, then starts the gpt-oss-20b Grader B on two GPUs and writes
# results/<run_id>/<benchmark>/score_summary.json.
#
# Usage (Slurm writes the job log to ./logs/, so create it first):
#   mkdir -p logs
#   BENCHMARK=egoconv BACKBONE=gemma4 RUN_ID=my_run RUN_CHECKPOINT=/path/to/checkpoint-N \
#     sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} eval/slurm/eval_streaming.sbatch
#
# To score against a long-lived Grader B server instead (serve_grader.sbatch + resolve_grader.sh), pass
# EVAL_ARGS="--grader_url http://<node>:8911/v1".
#
# Env: OMNISTREAM_REPO / OMNISTREAM_STORAGE / OMNISTREAM_WORKSPACE; BENCHMARK (egoconv | omnimmi); BACKBONE;
# RUN_ID; optional RUN_CHECKPOINT, PYTHON, EVAL_ARGS, OMNISTREAM_VENV (virtualenv to activate).
#SBATCH -N 1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 06:00:00
#SBATCH -J omnistream_eval_stream
#SBATCH -o logs/eval_stream_%x_%j.log

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
# Optional: activate a virtualenv with the eval dependencies (pip install -e ".[eval]").
if [[ -n "${OMNISTREAM_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "${OMNISTREAM_VENV}/bin/activate"
fi

BENCHMARK=${BENCHMARK:?BENCHMARK is required (egoconv|omnimmi)}
BACKBONE=${BACKBONE:-qwen3_omni}
RUN_ID=${RUN_ID:?RUN_ID is required}
# shellcheck disable=SC2086
"${PYTHON:-python3}" -m eval.run \
  --benchmark "${BENCHMARK}" --backbone "${BACKBONE}" --run_id "${RUN_ID}" \
  ${RUN_CHECKPOINT:+--checkpoint "${RUN_CHECKPOINT}"} ${EVAL_ARGS:-}
