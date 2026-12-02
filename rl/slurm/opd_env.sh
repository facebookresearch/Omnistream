#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Shared environment for OPD stage workers (sourced). Mirrors rl/slurm/*_worker.sh.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
GRPO_PYTHON=${GRPO_PYTHON:-${PYTHON:-python3}}
OPD_CACHE_DIR="${OPD_CYCLE_DIR}/cache/${OPD_STAGE}-${SLURM_PROCID:-0}"
test -d ${OMNISTREAM_STORAGE}
mkdir -p "${OPD_CACHE_DIR}/xdg/torch/kernels"
export HF_HOME="${OPD_CACHE_DIR}/hf"
export XDG_CACHE_HOME="${OPD_CACHE_DIR}/xdg"
export TORCHINDUCTOR_CACHE_DIR="${OPD_CACHE_DIR}/inductor"
export TRITON_CACHE_DIR="${OPD_CACHE_DIR}/triton"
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
