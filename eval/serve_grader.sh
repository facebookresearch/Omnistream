#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Serve gpt-oss-20b behind vLLM's OpenAI-compatible server for the evaluation graders (eval/grader.py and the
# AudioMC rubric grader).
#
#   bash eval/serve_grader.sh [campaign]   # graders of QIVD, OmniStream-Bench ST/MT and AudioMC (default)
#   bash eval/serve_grader.sh stream       # Grader B of EgoConv and OmniMMI
#
# `python -m eval.run` starts the right profile itself in its score stage (and stops it afterwards); run this
# script by hand only to keep one grader server up for several scoring calls (then pass
# `python -m eval.run --grader_url`).
#
# Profiles (the settings behind the reported numbers; the context length also bounds the graders' effective
# output budget, so keep them):
#   campaign  served as openai/gpt-oss-20b on 1 GPU: --tensor-parallel-size 1 --max-model-len 32768
#             --max-num-seqs 8 --gpu-memory-utilization 0.90 (default port 18000)
#   stream    served as gptoss on 2 GPUs: --tensor-parallel-size 2 --max-model-len 8192
#             --gpu-memory-utilization 0.85 (default port 8911)
#
# Env:
#   OMNISTREAM_REPO      required; put first on PYTHONPATH (configs/paths.example.env)
#   OMNISTREAM_STORAGE   required; weights at ${OMNISTREAM_STORAGE}/models/gpt-oss-20b (JUDGE_MODEL_PATH overrides).
#                        The harmony encoder reads o200k_base.tiktoken from ${OMNISTREAM_STORAGE}/tiktoken_encodings
#                        (TIKTOKEN_ENCODINGS_BASE) and caches in ${OMNISTREAM_STORAGE}/tiktoken_cache: pre-seed them
#                        on nodes without internet access, otherwise the first grader call hangs.
#   JUDGE_PORT           server port (profile default above)
#   JUDGE_SERVED_MODEL   served model name (profile default above; the scorers' model name must match)
#   CUDA_VISIBLE_DEVICES GPUs of the server (1 for campaign, 2 for stream)
#   PYTHON               interpreter with vllm installed (default python3)
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

PROFILE=${1:-campaign}
JUDGE_MODEL_PATH=${JUDGE_MODEL_PATH:-${OMNISTREAM_STORAGE}/models/gpt-oss-20b}
case "${PROFILE}" in
  campaign)
    PORT=${JUDGE_PORT:-18000}
    SERVED=${JUDGE_SERVED_MODEL:-openai/gpt-oss-20b}
    ARGS=(--tokenizer "${JUDGE_MODEL_PATH}" --tensor-parallel-size 1 --gpu-memory-utilization 0.90
          --max-model-len 32768 --max-num-seqs 8)
    ;;
  stream)
    PORT=${JUDGE_PORT:-8911}
    SERVED=${JUDGE_SERVED_MODEL:-gptoss}
    ARGS=(--gpu-memory-utilization 0.85 --tensor-parallel-size 2 --max-model-len 8192)
    ;;
  *)
    echo "usage: $0 campaign|stream" >&2
    exit 2
    ;;
esac
test -s "${JUDGE_MODEL_PATH}/config.json" || { echo "FATAL grader weights not found: ${JUDGE_MODEL_PATH}" >&2; exit 2; }

export TIKTOKEN_RS_CACHE_DIR=${TIKTOKEN_RS_CACHE_DIR:-${OMNISTREAM_STORAGE}/tiktoken_cache}
export TIKTOKEN_ENCODINGS_BASE=${TIKTOKEN_ENCODINGS_BASE:-${OMNISTREAM_STORAGE}/tiktoken_encodings}
export HF_HOME=${HF_HOME:-${OMNISTREAM_STORAGE}/hf_cache}
export HF_HUB_OFFLINE=1
if [[ ! -s "${TIKTOKEN_ENCODINGS_BASE}/o200k_base.tiktoken" ]]; then
  echo "warning: ${TIKTOKEN_ENCODINGS_BASE}/o200k_base.tiktoken is missing; the server needs internet access to fetch it" >&2
fi

echo "$(date -Is) serving gpt-oss-20b (${PROFILE}) as '${SERVED}' on $(hostname):${PORT} (GPUs ${CUDA_VISIBLE_DEVICES:-all})"
exec "${PYTHON:-python3}" -m vllm.entrypoints.openai.api_server \
  --model "${JUDGE_MODEL_PATH}" \
  --served-model-name "${SERVED}" \
  --port "${PORT}" \
  "${ARGS[@]}"
