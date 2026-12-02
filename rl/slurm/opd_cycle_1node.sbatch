#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One cross-tokenizer OPD cycle (rollout -> teacher -> update) inside a single 1-node 8-GPU job instead of three chained
# jobs (same workers as rl/slurm/submit_opd.sh; the update runs on 4 ranks with the config effective_batch_size, so only wall
# time differs from the 2-node update). Completed stages are skipped on requeue.
# Env (via --export): RUNNER=nemotron|gemma, CONFIG (configs/rl/opd_{nemotron,gemma4}.yaml), PROMPTS (the
#   cycle's prompt file), CYCLE_DIR (output dir of this cycle), POLICY (__INITIAL__ for cycle 1 = the config's SFT adapter,
#   else the previous cycle's CYCLE_DIR/update/adapter). Account/QOS are given at submit time:
#   sbatch ${SLURM_ACCOUNT:+-A "$SLURM_ACCOUNT"} ${SLURM_QOS:+-q "$SLURM_QOS"} --export=ALL,RUNNER=...,... opd_cycle_1node.sbatch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-gpu=12
#SBATCH --mem=0
#SBATCH -t 14:00:00
#SBATCH --requeue
#SBATCH -J opd-1node
#SBATCH -o logs/opd_1node_%j.log
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
: "${RUNNER:?}" "${CONFIG:?}" "${PROMPTS:?}" "${CYCLE_DIR:?}" "${POLICY:?}"
W=${OMNISTREAM_REPO}/rl/slurm
case ${RUNNER} in
  nemotron) S=${W}/run_cycle_in_alloc_nemotron.sh ;;
  gemma) S=${W}/run_cycle_in_alloc.sh ;;
  *) echo "unknown RUNNER ${RUNNER}"; exit 2 ;;
esac
echo "$(date -u +%FT%TZ) ${RUNNER} cycle ${CYCLE_DIR} policy ${POLICY} prompts ${PROMPTS}"
bash "${S}" "${SLURM_JOB_ID}" "${CONFIG}" "${PROMPTS}" "${CYCLE_DIR}" "${POLICY}"
test -d "${CYCLE_DIR}/update/adapter" && echo "$(date -u +%FT%TZ) cycle done: ${CYCLE_DIR}/update/adapter"
