#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Shared environment for Gemma-student OPD / GRPO stage workers (sourced).
# Starts from opd_env.sh (caches, offline HF, ffmpeg on PATH) and then switches PYTHONPATH to the evaluation
# environment (the repository only: no patches/pth sitecustomize, no ms-swift site), so student prompts are encoded
# exactly as the Gemma evaluation (eval/harness.py) encodes them. Clip-audio WAVs go to a per-process local cache
# (ffmpeg extraction is deterministic; no cross-process races on segment files).
source "${GRPO_CODE_DIR}/rl/slurm/opd_env.sh"
export PYTHONPATH="${GRPO_CODE_DIR}"
export EXPLICIT_AUDIO_WAV_CACHE="/tmp/gemma_opd_wav_${SLURM_JOB_ID:-x}_${OPD_STAGE}_${SLURM_PROCID:-0}_${LOCAL_RANK:-0}"
mkdir -p "${EXPLICIT_AUDIO_WAV_CACHE}"
