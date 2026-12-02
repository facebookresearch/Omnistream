#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Shared environment for Nemotron-student OPD / GRPO stage workers (sourced).
# Starts from opd_env.sh (per-stage caches, offline HF, ffmpeg on PATH) and switches PYTHONPATH to the Nemotron SFT
# trainer's (sft/backbones/nemotron/worker.sh: the repository, then OMNISTREAM_SWIFT_SITE), without the patches/pth
# sitecustomize. The media budget is the Nemotron evaluation's (configs/eval/defaults.yaml: FPS 2, 45 frames, audio
# in video), so prompts are encoded exactly as the evaluation and SFT encode them. vLLM servers get
# NEMOTRON_EVAL_PYTHONPATH, i.e. the same server environment as the evaluation.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
source "${GRPO_CODE_DIR}/rl/slurm/opd_env.sh"
ROOT=${OMNISTREAM_STORAGE}
export REPO_ROOT=${REPO_ROOT:-${OMNISTREAM_REPO}}  # read by eval/models/serve_nemotron.sh (LoRA merge)
export NEMOTRON_EVAL_PYTHONPATH="${GRPO_CODE_DIR}"
export PYTHONPATH="${GRPO_CODE_DIR}:${OMNISTREAM_SWIFT_SITE}"
export FPS=2 FPS_MAX_FRAMES=45 VIDEO_MAX_PIXELS=100352 VIDEO_MIN_PIXELS=25088 USE_AUDIO_IN_VIDEO=true
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
# Shared HF cache (as sft/backbones/nemotron/worker.sh): the vision config's auto_map points at the hub repo
# nvidia/C-RADIOv4-H, which is cached only there (a per-stage HF_HOME cannot load the model offline).
# Remote-code modules are copied into a per-task HF_MODULES_CACHE.
export HF_HOME=${ROOT}/hf_cache HF_HUB_DISABLE_XET=1 HF_MODULES_CACHE=${OPD_CACHE_DIR}/hfmod
export NEMOTRON_WAV_CACHE="/tmp/nemotron_opd_wav_${SLURM_JOB_ID:-x}_${OPD_STAGE}_${SLURM_PROCID:-0}"
mkdir -p "${NEMOTRON_WAV_CACHE}"
