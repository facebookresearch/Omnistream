#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Resolve the live Grader B endpoint (served by serve_grader.sbatch) and refresh judge_b_endpoint.json.
#
# A preempted and requeued `judge_b` job comes back on a different node, so a stored endpoint goes stale.
# This script asks squeue for the RUNNING judge_b allocation, probes its port and rewrites the file
# (`{"endpoint": URL}`, readable by `python -m eval.scoring.streaming summary --judge_b_endpoint_file`).
#
# Prints the base URL on success. Exits 1 when no replica answers.
#
# Usage:
#   url=$(bash resolve_grader.sh) || exit 1
#   bash resolve_grader.sh --wait 3600     # block until a replica answers
#
# Env:
#   OMNISTREAM_WORKSPACE   required (see configs/paths.example.env)
#   JUDGE_B_ENDPOINT_FILE  endpoint file to write (default ${WORK_ROOT}/judge_b_endpoint.json,
#                          WORK_ROOT defaulting to ${OMNISTREAM_WORKSPACE})
#   JUDGE_B_PORT           server port (default 8911)
#   JUDGE_B_JOB_NAME       Slurm job name of the Grader B server (default judge_b)
: "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -uo pipefail

WORK_ROOT=${WORK_ROOT:-${OMNISTREAM_WORKSPACE}}
ENDPOINT_FILE=${JUDGE_B_ENDPOINT_FILE:-${WORK_ROOT}/judge_b_endpoint.json}
PORT=${JUDGE_B_PORT:-8911}
JOB_NAME=${JUDGE_B_JOB_NAME:-judge_b}
WAIT_S=0
if [[ "${1:-}" == "--wait" ]]; then
  WAIT_S=${2:-1800}
fi

deadline=$(( $(date +%s) + WAIT_S ))
while true; do
  while read -r job node; do
    [[ -n "${node}" ]] || continue
    if curl -fsS --max-time 8 "http://${node}:${PORT}/v1/models" >/dev/null 2>&1; then
      url="http://${node}:${PORT}/v1"
      printf '{"endpoint": "%s", "model": "gptoss", "job": "%s"}\n' "${url}" "${job}" \
        > "${ENDPOINT_FILE}"
      echo "${url}"
      exit 0
    fi
  done < <(squeue -u "${USER}" -h -n "${JOB_NAME}" -t RUNNING -o "%i %N")

  if (( $(date +%s) >= deadline )); then
    echo "no live ${JOB_NAME} replica on :${PORT}" >&2
    exit 1
  fi
  sleep 30
done
