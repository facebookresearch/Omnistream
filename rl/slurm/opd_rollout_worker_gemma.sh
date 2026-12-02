#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One Gemma student rollout worker (1 GPU); global worker index = SLURM_PROCID.
set -euo pipefail
OPD_STAGE=rollout
source "${GRPO_CODE_DIR}/rl/slurm/opd_env_gemma.sh"
SHARD=$(printf '%05d' "${SLURM_PROCID}")
"${GRPO_PYTHON}" "${GRPO_CODE_DIR}/rl/gemma4/rollouts.py" \
  --config "${OPD_CONFIG}" --prompts "${OPD_PROMPTS}" \
  --output "${OPD_CYCLE_DIR}/rollouts/shard-${SHARD}.jsonl" \
  --done "${OPD_CYCLE_DIR}/rollouts/shard-${SHARD}.done.json" \
  --policy-checkpoint "${OPD_POLICY_CHECKPOINT}" --candidates "${OPD_CANDIDATES}" \
  --limit "${OPD_LIMIT:-0}" --shard-index "${SLURM_PROCID}" --num-shards "${SLURM_NTASKS}"
