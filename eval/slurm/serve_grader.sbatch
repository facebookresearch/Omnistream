#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Example Slurm launcher: a long-lived Grader B server (gpt-oss-20b, `eval/serve_grader.sh stream`, served as
# `gptoss` on two GPUs) for scoring several streaming runs. resolve_grader.sh finds it by the job name
# `judge_b` (keep the -J below) and prints its URL for `python -m eval.run --grader_url`.
#
# Usage:
#   mkdir -p logs
#   sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} eval/slurm/serve_grader.sbatch
#   url=$(bash eval/slurm/resolve_grader.sh --wait 3600)
#
# Env: OMNISTREAM_REPO, OMNISTREAM_STORAGE; JUDGE_PORT (8911); PYTHON (interpreter with vllm).
#SBATCH -N 1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH -t 48:00:00
#SBATCH -J judge_b
#SBATCH -o logs/judge_b_%j.log

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
export JUDGE_PORT=${JUDGE_PORT:-8911}
echo "$(date -Is) endpoint: http://$(hostname):${JUDGE_PORT}/v1"
exec bash "${OMNISTREAM_REPO}/eval/serve_grader.sh" stream
