#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail

GRPO_WORKER_INDEX=${SLURM_LOCALID:-${SLURM_PROCID:-0}}
GRPO_PYTHON=${GRPO_PYTHON:-${PYTHON:-python3}}
GRPO_CACHE_DIR="${GRPO_CYCLE_DIR}/cache/rollout-${GRPO_WORKER_INDEX}"
test -d ${OMNISTREAM_STORAGE}
test -d "${GRPO_CODE_DIR}/rl"
mkdir -p "${GRPO_CACHE_DIR}" "${GRPO_CACHE_DIR}/xdg/torch/kernels"

export HF_HOME="${GRPO_CACHE_DIR}/hf"
export XDG_CACHE_HOME="${GRPO_CACHE_DIR}/xdg"
export TORCHINDUCTOR_CACHE_DIR="${GRPO_CACHE_DIR}/inductor"
export TRITON_CACHE_DIR="${GRPO_CACHE_DIR}/triton"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export FORCE_QWENVL_VIDEO_READER=decord
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GRPO_CODE_DIR is the repository root (`import rl`, `import eval`, ...); patches/pth holds the sitecustomize.py
# that every Python process on this PYTHONPATH auto-imports; OMNISTREAM_SWIFT_SITE = patched ms-swift / deepspeed.
export PYTHONPATH="${GRPO_CODE_DIR}:${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
# ffmpeg from imageio-ffmpeg, linked into this dir by sft/backbones/qwen3_omni/worker.sh.
export PATH="${OMNISTREAM_WORKSPACE}/swift/bin:${PATH}"

GRPO_SHARD=$(printf '%05d' "${GRPO_WORKER_INDEX}")
GRPO_ARGS=(
  "${GRPO_CODE_DIR}/rl/qwen3_omni/rollouts.py"
  --config "${GRPO_CONFIG}"
  --prompts "${GRPO_PROMPTS}"
  --output "${GRPO_CYCLE_DIR}/rollouts/shard-${GRPO_SHARD}.jsonl"
  --done "${GRPO_CYCLE_DIR}/rollouts/shard-${GRPO_SHARD}.done.json"
  --policy-checkpoint "${GRPO_POLICY_CHECKPOINT}"
  --candidates "${GRPO_CANDIDATES}"
  --limit "${GRPO_LIMIT}"
  --shard-index "${GRPO_WORKER_INDEX}"
  --num-shards "${GRPO_ROLLOUT_WORKERS}"
)
"${GRPO_PYTHON}" "${GRPO_ARGS[@]}"
