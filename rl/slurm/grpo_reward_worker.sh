#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# GRPO reward stage: score every rollout candidate of OPD_CYCLE_DIR with the Qwen GRPO reward through the gpt-oss-20b
# grader server (eval/slurm/serve_grader.sbatch) via rl/rewards/score_xtok.py (CPU only, runs on the
# allocation's batch host). Resumable.
# Env: GRPO_CODE_DIR OPD_CONFIG OPD_CYCLE_DIR NSHARDS (rollout shard count) [GRPO_JUDGE_CONCURRENCY].
set -euo pipefail
OPD_STAGE=reward
source "${GRPO_CODE_DIR}/rl/slurm/opd_env.sh"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
"${GRPO_PYTHON}" -m rl.rewards.score_xtok --config "${OPD_CONFIG}" \
  --rollout-dir "${OPD_CYCLE_DIR}/rollouts" --reward-dir "${OPD_CYCLE_DIR}/rewards" \
  --expected-shards "${NSHARDS:?}" --concurrency "${GRPO_JUDGE_CONCURRENCY:-24}"
