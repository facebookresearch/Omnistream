#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One node of the Nemotron student rollout stage (one srun task per node, all 8 GPUs).
# Serves the MERGED policy with one vLLM TP1 server per GPU (eval/models/serve_nemotron.sh, the
# evaluation's server flags) and runs rl/nemotron/rollouts.py for prompt shard SLURM_NODEID of SLURM_NNODES.
# Merged policy: student.initial_merged_dir when its MERGED_FROM is the policy adapter (cycle 1: the merged copy of
# the SFT run that the evaluation serves), else ${OPD_CYCLE_DIR}/merged/policy, built once by sft/backbones/nemotron/merge_lora.py
# under the serve_nemotron.sh mkdir lock (shared by the nodes) and removed by run_opd_rollout_nemotron.sbatch afterwards.
set -euo pipefail
OPD_STAGE=rollout
source "${GRPO_CODE_DIR}/rl/slurm/opd_env_nemotron.sh"
NODE=${SLURM_NODEID:-0}
NNODES=${SLURM_NNODES:-1}
SHARD=$(printf '%05d' "${NODE}")
POLICY_DIR=$("${GRPO_PYTHON}" -m rl.nemotron.student resolve-policy --config "${OPD_CONFIG}" --policy "${OPD_POLICY_CHECKPOINT}")
INIT_MERGED=$("${GRPO_PYTHON}" -m rl.nemotron.student initial-merged --config "${OPD_CONFIG}")
source "${OMNISTREAM_REPO}/eval/models/serve_nemotron.sh"
if [[ -n "${INIT_MERGED}" && -s "${INIT_MERGED}/MERGED_FROM" && "$(cat "${INIT_MERGED}/MERGED_FROM")" == "${POLICY_DIR}" ]]; then
  SERVE=${INIT_MERGED}
else
  WORK_ROOT=${OPD_CYCLE_DIR} RUN_ID=policy RUN_CHECKPOINT=${POLICY_DIR} nemotron_prepare_weights
  SERVE=${NEMOTRON_SERVE_DIR}
fi
echo "$(date -Is) node=${NODE}/${NNODES} policy=${POLICY_DIR} serve=${SERVE}"
trap nemotron_stop_servers EXIT
PYTHONPATH=${NEMOTRON_EVAL_PYTHONPATH} NEMOTRON_MAX_MODEL_LEN=${NEMOTRON_MAX_MODEL_LEN:-32768} \
  nemotron_start_servers "${SERVE}" "${OPD_CYCLE_DIR}/logs/servers_${SLURM_JOB_ID:-local}_n${NODE}"
"${GRPO_PYTHON}" "${GRPO_CODE_DIR}/rl/nemotron/rollouts.py" \
  --config "${OPD_CONFIG}" --prompts "${OPD_PROMPTS}" \
  --output "${OPD_CYCLE_DIR}/rollouts/shard-${SHARD}.jsonl" \
  --done "${OPD_CYCLE_DIR}/rollouts/shard-${SHARD}.done.json" \
  --policy-checkpoint "${OPD_POLICY_CHECKPOINT}" --served-weights "${SERVE}" --candidates "${OPD_CANDIDATES}" \
  --limit "${OPD_LIMIT:-0}" --shard-index "${NODE}" --num-shards "${NNODES}" --concurrency "${OPD_CONCURRENCY:-48}"
