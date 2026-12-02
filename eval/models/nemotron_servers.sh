#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Run evaluation clients against Nemotron-3-Nano-Omni vLLM servers started on this node's GPUs.
#
#   bash eval/models/nemotron_servers.sh LOG_DIR NUM_CLIENTS -- COMMAND [ARGS...]
#
# Starts one vLLM server per visible GPU with eval/models/serve_nemotron.sh (weights:
# NEMOTRON_SERVE_DIR, the base checkpoint or a merged fine-tuned copy), exports NEMOTRON_VLLM_URLS, and runs
# COMMAND as CPU-only clients (CUDA_VISIBLE_DEVICES=-1):
#   * NUM_CLIENTS > 1: NUM_CLIENTS copies in parallel, the literal token {shard} in ARGS replaced by the client
#     index 0..NUM_CLIENTS-1; client i logs to LOG_DIR/shard_i.log and LOG_DIR/shard_i.err (`python -m eval.run`
#     uses this for the campaign protocol: one `python -m eval.generate.campaign generate --shard_index {shard}`
#     per client);
#   * NUM_CLIENTS = 1: one foreground command ({shard} -> 0), e.g. the streaming
#     `python -m eval.generate.streaming_shards`, whose own workers are the clients.
# The servers are stopped afterwards, also on failure, which frees the GPUs for the grader server. Exits non-zero when
# any client fails. Server logs: LOG_DIR/servers/.
#
# Env: NEMOTRON_SERVE_DIR (required); NEMOTRON_LIMIT_VIDEO (videos per prompt, 16 for OmniStream-Bench
# multi-turn), NEMOTRON_TP, NEMOTRON_MAX_MODEL_LEN, ... (see serve_nemotron.sh); OMNISTREAM_REPO,
# OMNISTREAM_STORAGE. The repository root is put first on PYTHONPATH for the clients.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

if (( $# < 3 )); then
  echo "usage: $0 LOG_DIR NUM_CLIENTS -- COMMAND [ARGS...]" >&2
  exit 2
fi
LOG_DIR=$1
NUM_CLIENTS=$2
shift 2
if [[ "${1:-}" == "--" ]]; then
  shift
fi
NEMOTRON_SERVE_DIR=${NEMOTRON_SERVE_DIR:?NEMOTRON_SERVE_DIR is required}
TOKEN='{shard}'

mkdir -p "${LOG_DIR}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
# shellcheck source=/dev/null
source "${OMNISTREAM_REPO}/eval/models/serve_nemotron.sh"
trap nemotron_stop_servers EXIT
nemotron_start_servers "${NEMOTRON_SERVE_DIR}" "${LOG_DIR}/servers"
echo "$(date -Is) clients=${NUM_CLIENTS} servers=${NEMOTRON_VLLM_URLS}"

FAILED=0
if (( NUM_CLIENTS == 1 )); then
  if ! CUDA_VISIBLE_DEVICES=-1 "${@//"${TOKEN}"/0}"; then
    FAILED=1
  fi
else
  declare -a CLIENTS
  for (( i = 0; i < NUM_CLIENTS; i++ )); do
    CUDA_VISIBLE_DEVICES=-1 XDG_CACHE_HOME=/tmp/nemotron_client_${SLURM_JOB_ID:-$$}_${i} \
      "${@//"${TOKEN}"/${i}}" > "${LOG_DIR}/shard_${i}.log" 2> "${LOG_DIR}/shard_${i}.err" &
    CLIENTS+=($!)
  done
  for (( i = 0; i < NUM_CLIENTS; i++ )); do
    if ! wait "${CLIENTS[$i]}"; then
      echo "$(date -Is) client ${i} failed; see ${LOG_DIR}/shard_${i}.err" >&2
      FAILED=$((FAILED + 1))
    fi
  done
fi
nemotron_stop_servers
trap - EXIT
if (( FAILED )); then
  echo "FATAL ${FAILED}/${NUM_CLIENTS} Nemotron client(s) failed" >&2
  exit 1
fi
