#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Nemotron-3-Nano-Omni vLLM serving helpers for the training, eval and RL scripts. Source this file.
#
#   nemotron_prepare_weights         sets NEMOTRON_SERVE_DIR: the base BF16 checkpoint, or (when
#                                    RUN_CHECKPOINT is a LoRA adapter) a merged copy under
#                                    ${WORK_ROOT}/merged/${RUN_ID}, built once by
#                                    sft/backbones/nemotron/merge_lora.py (repository root: REPO_ROOT, else
#                                    OMNISTREAM_REPO; it is put first on the merge's PYTHONPATH).
#   nemotron_start_servers DIR LOGS  one `vllm serve` per NEMOTRON_TP GPUs of this job (TP1 default),
#                                    waits until every /v1/models answers, exports NEMOTRON_VLLM_URLS
#                                    and NEMOTRON_SERVER_PIDS. Fails (returns 1) if any server dies.
#   nemotron_stop_servers            kills the servers and waits (frees the GPUs, e.g. for Grader A).
#
# Knobs: NEMOTRON_LIMIT_VIDEO (2; videos per prompt, raise for multi-turn interleaved eval), NEMOTRON_TP (1), NEMOTRON_MAX_MODEL_LEN (65536), NEMOTRON_MAX_NUM_SEQS (32),
# NEMOTRON_GPU_UTIL (0.92), NEMOTRON_READY_TIMEOUT_S (1800), NEMOTRON_PYTHON (python of the vLLM 0.24 env).
# Server flags follow the model card except: no EVS pruning (--video-pruning-rate 0, parity with Qwen,
# which sees every sampled frame), per-request frame counts from the client (the server default
# 2 fps / 64 frames only applies to requests that do not set one), string chat-content format (the
# Nemotron template renders list-valued system/assistant content as a Python repr), no reasoning
# parser (the client splits on </think> itself; --reasoning-config only enables per-request
# thinking_token_budget of the client's thinking mode), PyTorch top-k/top-p sampler (VLLM_USE_FLASHINFER_SAMPLER=0:
# the FlashInfer sampling op is JIT-cached under $HOME/.cache, and a stale build there for another CUDA
# version kills engine start-up).

: "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
NEMOTRON_BASE_DIR_DEFAULT=${OMNISTREAM_STORAGE}/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16

function nemotron_prepare_weights {
  local base=${NEMOTRON_OMNI_BASE_DIR:-${NEMOTRON_BASE_DIR_DEFAULT}}
  local py=${NEMOTRON_PYTHON:-${PYTHON:-python3}}
  if [[ -z "${RUN_CHECKPOINT:-}" ]]; then
    NEMOTRON_SERVE_DIR=${base}
  else
    local merged=${WORK_ROOT}/merged/${RUN_ID}
    local lock=${merged}.lockdir
    mkdir -p "${WORK_ROOT}/merged"
    # Several jobs of one run can start together; one merges (mkdir lock, atomic on a shared file
    # system), the rest wait.
    # A lock older than 3 h is a dead merge and is broken.
    until mkdir "${lock}" 2>/dev/null; do
      if [[ -n "$(find "${lock}" -maxdepth 0 -mmin +180 2>/dev/null)" ]]; then rmdir "${lock}" 2>/dev/null; continue; fi
      echo "$(date -Is) waiting for another job's merge (${lock})"
      sleep 60
    done
    if [[ ! -s "${merged}/MERGED_FROM" || "$(cat "${merged}/MERGED_FROM")" != "${RUN_CHECKPOINT}" ]]; then
      echo "$(date -Is) merging LoRA ${RUN_CHECKPOINT} into ${base} -> ${merged}"
      local repo=${REPO_ROOT:-${OMNISTREAM_REPO:?set OMNISTREAM_REPO (see configs/paths.example.env)}}
      if ! PYTHONPATH="${repo}${PYTHONPATH:+:${PYTHONPATH}}" "${py}" "${repo}/sft/backbones/nemotron/merge_lora.py" \
          --base "${base}" --adapter "${RUN_CHECKPOINT}" --out "${merged}"; then
        rmdir "${lock}"
        return 1
      fi
    fi
    rmdir "${lock}"
    NEMOTRON_SERVE_DIR=${merged}
  fi
  test -s "${NEMOTRON_SERVE_DIR}/config.json" || { echo "FATAL no config.json in ${NEMOTRON_SERVE_DIR}" >&2; return 1; }
  export NEMOTRON_SERVE_DIR
  echo "$(date -Is) nemotron weights: ${NEMOTRON_SERVE_DIR}"
}

function _nemotron_port_free {
  "${NEMOTRON_PYTHON:-${PYTHON:-python3}}" -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" "$1" 2>/dev/null
}

function nemotron_start_servers {
  local model_dir=$1 log_dir=$2
  local py=${NEMOTRON_PYTHON:-${PYTHON:-python3}}
  local tp=${NEMOTRON_TP:-1}
  local -a gpus pids urls
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "-1" ]]; then
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES}"
  else
    mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  fi
  local n=$(( ${#gpus[@]} / tp ))
  if (( n < 1 )); then echo "FATAL nemotron: ${#gpus[@]} GPU(s) visible, TP=${tp}" >&2; return 1; fi
  mkdir -p "${log_dir}"
  local port=$((40000 + ${SLURM_JOB_ID:-$$} % 2000 * 10))
  local i group cache
  for (( i = 0; i < n; i++ )); do
    while ! _nemotron_port_free "${port}"; do port=$((port + 1)); done
    group=$(IFS=,; echo "${gpus[*]:$((i * tp)):tp}")
    cache=/tmp/nemotron_${SLURM_JOB_ID:-$$}_${i}
    mkdir -p "${cache}"
    CUDA_VISIBLE_DEVICES=${group} XDG_CACHE_HOME=${cache}/xdg VLLM_CACHE_ROOT=${cache}/vllm \
      TRITON_CACHE_DIR=${cache}/triton TORCHINDUCTOR_CACHE_DIR=${cache}/inductor \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
      VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=${cache}/flashinfer VLLM_MAX_AUDIO_DECODE_DURATION_S=1800 \
      "${py}" -m vllm.entrypoints.openai.api_server \
        --model "${model_dir}" --served-model-name nemotron3_nano_omni --trust-remote-code \
        --host 127.0.0.1 --port "${port}" --tensor-parallel-size "${tp}" \
        --gpu-memory-utilization "${NEMOTRON_GPU_UTIL:-0.92}" \
        --max-model-len "${NEMOTRON_MAX_MODEL_LEN:-65536}" --max-num-seqs "${NEMOTRON_MAX_NUM_SEQS:-32}" \
        --allowed-local-media-path / \
        --media-io-kwargs '{"video": {"fps": 2, "num_frames": 64}}' --video-pruning-rate 0 \
        --limit-mm-per-prompt "{\"image\": 1, \"video\": ${NEMOTRON_LIMIT_VIDEO:-2}, \"audio\": 16}" \
        --chat-template-content-format string --disable-uvicorn-access-log \
        --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}' \
        > "${log_dir}/nemotron_server_${i}.log" 2>&1 &
    pids+=($!)
    urls+=("http://127.0.0.1:${port}/v1")
    echo "$(date -Is) nemotron server ${i}: gpus=${group} port=${port} pid=${pids[-1]} log=${log_dir}/nemotron_server_${i}.log"
    port=$((port + 1))
  done
  NEMOTRON_SERVER_PIDS="${pids[*]}"
  NEMOTRON_VLLM_URLS=$(IFS=,; echo "${urls[*]}")
  export NEMOTRON_SERVER_PIDS NEMOTRON_VLLM_URLS
  local deadline=$((SECONDS + ${NEMOTRON_READY_TIMEOUT_S:-1800}))
  for (( i = 0; i < n; i++ )); do
    until curl -sf --noproxy '*' --max-time 5 "${urls[$i]}/models" > /dev/null; do
      if ! kill -0 "${pids[$i]}" 2>/dev/null; then
        echo "FATAL nemotron server ${i} exited during start-up; tail of its log:" >&2
        tail -n 40 "${log_dir}/nemotron_server_${i}.log" >&2
        nemotron_stop_servers
        return 1
      fi
      if (( SECONDS > deadline )); then
        echo "FATAL nemotron server ${i} not ready after ${NEMOTRON_READY_TIMEOUT_S:-1800}s" >&2
        nemotron_stop_servers
        return 1
      fi
      sleep 10
    done
  done
  echo "$(date -Is) nemotron servers ready: ${NEMOTRON_VLLM_URLS}"
}

function nemotron_stop_servers {
  local pid i
  [[ -n "${NEMOTRON_SERVER_PIDS:-}" ]] || return 0
  for pid in ${NEMOTRON_SERVER_PIDS}; do
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill "${pid}" 2>/dev/null || true
  done
  for pid in ${NEMOTRON_SERVER_PIDS}; do
    wait "${pid}" 2>/dev/null || true
  done
  NEMOTRON_SERVER_PIDS=""
  # The engine-core children can outlive the API server by a few seconds; the Grader A server that
  # follows needs GPU 0 back, so wait (up to 2 min) until no compute process holds a GPU.
  for (( i = 0; i < 24; i++ )); do
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && break
    sleep 5
  done
  echo "$(date -Is) nemotron servers stopped"
}
