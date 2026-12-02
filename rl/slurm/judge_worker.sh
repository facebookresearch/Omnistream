#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}"
set -euo pipefail

GRPO_JUDGE_INDEX=${GRPO_JUDGE_INDEX_OVERRIDE:-${SLURM_LOCALID:-${SLURM_PROCID:-0}}}
GRPO_PYTHON=${GRPO_PYTHON:-${PYTHON:-python3}}
GRPO_CACHE_DIR="${GRPO_CYCLE_DIR}/cache/judge-${GRPO_JUDGE_INDEX}"
test -d ${OMNISTREAM_STORAGE}
test -d "${GRPO_CODE_DIR}/rl"
mkdir -p "${GRPO_CACHE_DIR}" "${GRPO_CACHE_DIR}/xdg/torch/kernels"

export HF_HOME="${GRPO_CACHE_DIR}/hf"
export XDG_CACHE_HOME="${GRPO_CACHE_DIR}/xdg"
export VLLM_CACHE_ROOT="${GRPO_CACHE_DIR}/vllm"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export OMP_NUM_THREADS=1
# GRPO_CODE_DIR is the repository root (`import rl`, `import eval`, ...); patches/pth holds the sitecustomize.py
# that every Python process on this PYTHONPATH auto-imports; OMNISTREAM_SWIFT_SITE = patched ms-swift / deepspeed.
export PYTHONPATH="${GRPO_CODE_DIR}:${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}${PYTHONPATH:+:${PYTHONPATH}}"

GRPO_SHARD=$(printf '%05d' "${GRPO_JUDGE_INDEX}")
"${GRPO_PYTHON}" "${GRPO_CODE_DIR}/rl/rewards/judge.py" \
  --config "${GRPO_CONFIG}" \
  --rollout-dir "${GRPO_CYCLE_DIR}/rollouts" \
  --output "${GRPO_CYCLE_DIR}/rewards/judge-${GRPO_SHARD}.jsonl" \
  --done "${GRPO_CYCLE_DIR}/rewards/judge-${GRPO_SHARD}.done.json" \
  --replica-index "${GRPO_JUDGE_INDEX}" \
  --replicas "${GRPO_JUDGE_REPLICAS}" \
  --expected-rollout-shards "${GRPO_ROLLOUT_WORKERS}" \
  --watch
