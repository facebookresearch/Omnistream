#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Slurm entry point for Qwen3-Omni-30B-A3B-Instruct LoRA training: allocates the nodes and runs `python -m sft.train`, which
# starts this backbone's worker.sh once per node. Every training setting comes from the config.
#
# Usage (Slurm writes the job log to ./logs/, so create it first):
#   mkdir -p logs
#   CONFIG=configs/sft/vsft_qwen3_omni.yaml sbatch sft/backbones/qwen3_omni/train.sbatch     # or the sft_ config
#
# Env: OMNISTREAM_REPO / OMNISTREAM_STORAGE / OMNISTREAM_WORKSPACE (configs/paths.example.env); CONFIG (required);
# optional PYTHON, OMNISTREAM_VENV (virtualenv to activate) and TRAIN_ARGS (extra `sft.train` flags, e.g. `--limit 2`).
# Slurm account / QOS are not set here; pass them to sbatch (-A / -q) if your cluster needs them.
#SBATCH -N 2
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH -t 20:00:00
#SBATCH -J qwen3_omni_train
#SBATCH -o logs/train_%x_%j.out

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
: "${CONFIG:?set CONFIG to a configs/sft/*.yaml file}"
set -euo pipefail
cd "${OMNISTREAM_REPO}"
if [[ -n "${OMNISTREAM_VENV:-}" ]]; then
  # shellcheck source=/dev/null
  source "${OMNISTREAM_VENV}/bin/activate"
fi
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
# shellcheck disable=SC2086  # TRAIN_ARGS holds several flags
"${PYTHON:-python3}" -m sft.train --config "${CONFIG}" ${TRAIN_ARGS:-}
