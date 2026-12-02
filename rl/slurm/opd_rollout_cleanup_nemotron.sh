#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Delete CYCLE_DIR/merged (the per-cycle merged policy, ~63 GB) once all NSHARDS rollout shards report complete.
# Usage: opd_rollout_cleanup_nemotron.sh CYCLE_DIR NSHARDS
set -euo pipefail
C=$1; N=$2
ok=0
for (( i = 0; i < N; i++ )); do
  f=${C}/rollouts/shard-$(printf '%05d' "${i}").done.json
  if [[ -s "${f}" ]] && grep -q '"complete": true' "${f}"; then ok=$((ok + 1)); fi
done
if (( ok == N )) && [[ -d "${C}/merged" ]]; then
  rm -rf "${C}/merged"
  echo "$(date -Is) all ${N} rollout shards complete; removed ${C}/merged"
fi
