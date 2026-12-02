#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail

GRPO_PYTHON=${GRPO_PYTHON:-${PYTHON:-python3}}
GRPO_NODE_RANK=${SLURM_NODEID:-${SLURM_PROCID:-0}}
GRPO_CACHE_DIR="${GRPO_CYCLE_DIR}/cache/update-node-${GRPO_NODE_RANK}"
test -d ${OMNISTREAM_STORAGE}
test -d "${GRPO_CODE_DIR}/rl"
mkdir -p "${GRPO_CACHE_DIR}" "${GRPO_CYCLE_DIR}/update"

export HF_HOME="${GRPO_CACHE_DIR}/hf"
export XDG_CACHE_HOME="${GRPO_CACHE_DIR}/xdg"
export TORCHINDUCTOR_CACHE_DIR="${GRPO_CACHE_DIR}/inductor"
export TRITON_CACHE_DIR="${GRPO_CACHE_DIR}/triton"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export FORCE_QWENVL_VIDEO_READER=decord
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GRPO_CODE_DIR is the repository root (`import rl`, `import eval`, ...); patches/pth holds the sitecustomize.py
# that every Python process on this PYTHONPATH auto-imports; OMNISTREAM_SWIFT_SITE = patched ms-swift / deepspeed.
export PYTHONPATH="${GRPO_CODE_DIR}:${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
# ffmpeg from imageio-ffmpeg, linked into this dir by sft/backbones/qwen3_omni/worker.sh.
export PATH="${OMNISTREAM_WORKSPACE}/swift/bin:${PATH}"

GRPO_ARGS=(
  --nnodes "${GRPO_UPDATE_NODES}"
  --nproc-per-node "${GRPO_GPUS_PER_NODE}"
  --node-rank "${GRPO_NODE_RANK}"
  --master-addr "${GRPO_MASTER_ADDR}"
  --master-port "${GRPO_MASTER_PORT}"
  "${GRPO_CODE_DIR}/rl/qwen3_omni/train_grpo.py"
  --config "${GRPO_CONFIG}"
  --rollout-dir "${GRPO_CYCLE_DIR}/rollouts"
  --reward-dir "${GRPO_CYCLE_DIR}/rewards"
  --output-dir "${GRPO_CYCLE_DIR}/update"
  --policy-checkpoint "${GRPO_POLICY_CHECKPOINT}"
  --expected-candidates "${GRPO_CANDIDATES}"
)
if [[ "${GRPO_MAX_STEPS:-0}" -gt 0 ]]; then
  GRPO_ARGS+=(--max-steps "${GRPO_MAX_STEPS}")
fi
if [[ "${GRPO_VERIFY_PREUPDATE:-0}" == 1 ]]; then
  GRPO_ARGS+=(--verify-preupdate)
fi
if [[ "${GRPO_VERIFY_RELOAD:-0}" == 1 ]]; then
  GRPO_ARGS+=(--verify-reload)
fi

"${GRPO_PYTHON}" -m torch.distributed.run "${GRPO_ARGS[@]}"
