#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One cross-tokenizer GRPO cycle (vLLM/HF rollouts -> judge rewards -> HF+PEFT update) for the Nemotron or Gemma student
# inside a single 1-node 8-GPU job (the GRPO counterpart of opd_cycle_1node.sbatch). The stages run through
# rl/slurm/run_grpo_cycle_in_alloc.sh; completed stages are skipped on requeue.
# Env (via --export):
#   FAMILY     nemotron | gemma
#   CONFIG     configs/rl/grpo_nemotron.yaml or grpo_gemma4.yaml
#   PROMPTS    the cycle's prompt partition: <output_root of grpo_qwen3_omni.yaml>/prompts/train_cycle_<n>.jsonl
#              (written by `rl/submit.py prepare`)
#   CYCLE_DIR  output directory of this cycle (rollouts/, rewards/, update/, logs/)
#   POLICY     __INITIAL__ for cycle 1 (= the config's SFT adapter), else the previous cycle's CYCLE_DIR/update/adapter
#   optional   GRPO_LIMIT GRPO_MAX_STEPS GRPO_EFFECTIVE_BATCH (see run_grpo_cycle_in_alloc.sh)
# Cycles are chained by hand: submit cycle n+1 once cycle n has written CYCLE_DIR/update/grpo_summary.json, e.g.
#   sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} \
#     --export=ALL,FAMILY=gemma,CONFIG=$CFG,PROMPTS=$P/train_cycle_2.jsonl,CYCLE_DIR=$OUT/c2,POLICY=$OUT/c1/update/adapter \
#     rl/slurm/grpo_xtok_cycle_1node.sbatch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=0
#SBATCH -t 16:00:00
#SBATCH --requeue
#SBATCH -J grpo-xtok
#SBATCH -o logs/grpo_xtok_%j.log
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
: "${FAMILY:?}" "${CONFIG:?}" "${PROMPTS:?}" "${CYCLE_DIR:?}" "${POLICY:?}"
D=${OMNISTREAM_REPO}/rl/slurm/run_grpo_cycle_in_alloc.sh
echo "$(date -u +%FT%TZ) ${FAMILY} GRPO cycle ${CYCLE_DIR} policy ${POLICY} prompts ${PROMPTS} on $(hostname)"
bash "${D}" "${SLURM_JOB_ID}" "${FAMILY}" "${CONFIG}" "${PROMPTS}" "${CYCLE_DIR}" "${POLICY}"
test -s "${CYCLE_DIR}/update/grpo_summary.json" && echo "$(date -u +%FT%TZ) cycle done: ${CYCLE_DIR}/update/adapter"
