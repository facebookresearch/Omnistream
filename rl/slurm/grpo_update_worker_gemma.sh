#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One node of the Gemma GRPO update: rl/slurm/opd_update_worker_gemma.sh with the
# trainer swapped for rl/grpo_xtok.py --family gemma (8 single-GPU data-parallel ranks; rewards from
# OPD_CYCLE_DIR/rewards instead of a teacher dir).
set -euo pipefail
OPD_STAGE=update
source "${GRPO_CODE_DIR}/rl/slurm/opd_env_gemma.sh"
mkdir -p "${OPD_CYCLE_DIR}/update"
ARGS=(--nnodes "${SLURM_NNODES}" --nproc-per-node "${GRPO_UPDATE_RANKS:-8}" --node-rank "${SLURM_NODEID}"
  --master-addr "${OPD_MASTER_ADDR}" --master-port "${OPD_MASTER_PORT}"
  "${GRPO_CODE_DIR}/rl/grpo_xtok.py" --family gemma --config "${OPD_CONFIG}"
  --rollout-dir "${OPD_CYCLE_DIR}/rollouts" --reward-dir "${OPD_CYCLE_DIR}/rewards"
  --output-dir "${OPD_CYCLE_DIR}/update" --policy-checkpoint "${OPD_POLICY_CHECKPOINT}")
if [[ "${OPD_MAX_STEPS:-0}" -gt 0 ]]; then ARGS+=(--max-steps "${OPD_MAX_STEPS}"); fi
if [[ -n "${OPD_EFFECTIVE_BATCH:-}" ]]; then ARGS+=(--effective-batch-size "${OPD_EFFECTIVE_BATCH}"); fi
"${GRPO_PYTHON}" -m torch.distributed.run "${ARGS[@]}"
