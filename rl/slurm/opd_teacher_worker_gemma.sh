#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One cross-tokenizer teacher scoring worker (Qwen3-Omni teacher on 2 GPUs) for Gemma rollouts.
set -euo pipefail
OPD_STAGE=teacher
source "${GRPO_CODE_DIR}/rl/slurm/opd_env.sh"
SHARD=$(printf '%05d' "${SLURM_PROCID}")
mkdir -p "${OPD_CYCLE_DIR}/teacher"
"${GRPO_PYTHON}" "${GRPO_CODE_DIR}/rl/teacher/score_xtok.py" \
  --config "${OPD_CONFIG}" --rollout-dir "${OPD_CYCLE_DIR}/rollouts" \
  --output "${OPD_CYCLE_DIR}/teacher/teacher-${SHARD}.jsonl" \
  --done "${OPD_CYCLE_DIR}/teacher/teacher-${SHARD}.done.json" \
  --shard-index "${SLURM_PROCID}" --num-shards "${SLURM_NTASKS}"
