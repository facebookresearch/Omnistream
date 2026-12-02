#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One node of the OPD update (torchrun over all nodes).
set -euo pipefail
OPD_STAGE=update
source "${GRPO_CODE_DIR}/rl/slurm/opd_env.sh"
mkdir -p "${OPD_CYCLE_DIR}/update"
ARGS=(--nnodes "${SLURM_NNODES}" --nproc-per-node 8 --node-rank "${SLURM_NODEID}"
  --master-addr "${OPD_MASTER_ADDR}" --master-port "${OPD_MASTER_PORT}"
  "${GRPO_CODE_DIR}/rl/qwen3_omni/train_opd.py" --config "${OPD_CONFIG}"
  --rollout-dir "${OPD_CYCLE_DIR}/rollouts" --teacher-dir "${OPD_CYCLE_DIR}/teacher"
  --output-dir "${OPD_CYCLE_DIR}/update" --policy-checkpoint "${OPD_POLICY_CHECKPOINT}")
if [[ "${OPD_MAX_STEPS:-0}" -gt 0 ]]; then ARGS+=(--max-steps "${OPD_MAX_STEPS}"); fi
if [[ "${OPD_VERIFY_RELOAD:-0}" == 1 ]]; then ARGS+=(--verify-reload); fi
"${GRPO_PYTHON}" -m torch.distributed.run "${ARGS[@]}"
