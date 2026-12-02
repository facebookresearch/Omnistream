#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One node of the Nemotron OPD update: torchrun, 4 data-parallel ranks x 2 GPUs each
# (OPD_PIN_GPU_PAIRS: every rank restricts CUDA_VISIBLE_DEVICES to its pair before CUDA starts; the model is
# split over the pair with device_map=auto).
set -euo pipefail
OPD_STAGE=update
source "${GRPO_CODE_DIR}/rl/slurm/opd_env_nemotron.sh"
mkdir -p "${OPD_CYCLE_DIR}/update"
export OPD_PIN_GPU_PAIRS=1 OPD_GPUS_PER_RANK=2
ARGS=(--nnodes "${SLURM_NNODES}" --nproc-per-node 4 --node-rank "${SLURM_NODEID}"
  --master-addr "${OPD_MASTER_ADDR}" --master-port "${OPD_MASTER_PORT}"
  "${GRPO_CODE_DIR}/rl/nemotron/train.py" --config "${OPD_CONFIG}"
  --rollout-dir "${OPD_CYCLE_DIR}/rollouts" --teacher-dir "${OPD_CYCLE_DIR}/teacher"
  --output-dir "${OPD_CYCLE_DIR}/update" --policy-checkpoint "${OPD_POLICY_CHECKPOINT}")
if [[ "${OPD_MAX_STEPS:-0}" -gt 0 ]]; then ARGS+=(--max-steps "${OPD_MAX_STEPS}"); fi
if [[ -n "${OPD_EFFECTIVE_BATCH:-}" ]]; then ARGS+=(--effective-batch-size "${OPD_EFFECTIVE_BATCH}"); fi
"${GRPO_PYTHON}" -m torch.distributed.run "${ARGS[@]}"
