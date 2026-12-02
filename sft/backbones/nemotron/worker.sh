#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Per-node torchrun launcher for Nemotron-Omni LoRA SFT (started by sft/train.py through srun, one task
# per node). Shared vLLM env (torch 2.11 / transformers 5.12.1 / peft 0.19.1 / deepspeed 0.19.2) plus
# the overlay site dir (timm for the C-RADIOv4-H remote code, mamba_ssm Triton ops).
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}"
set -euo pipefail
ROOT=${OMNISTREAM_STORAGE}
H=${REPO_ROOT:-${OMNISTREAM_REPO}}
NODE_RANK=${SLURM_NODEID:-0}
CACHE=/tmp/nemo_train_${SLURM_JOB_ID:-local}_n${NODE_RANK}
mkdir -p "${CACHE}"
export HF_HOME=${ROOT}/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export HF_MODULES_CACHE=${CACHE}/hfmod XDG_CACHE_HOME=${CACHE}/xdg TRITON_CACHE_DIR=${CACHE}/triton TORCHINDUCTOR_CACHE_DIR=${CACHE}/inductor
export FPS=2 FPS_MAX_FRAMES=45 VIDEO_MAX_PIXELS=100352 USE_AUDIO_IN_VIDEO=true FORCE_QWENVL_VIDEO_READER=decord
export OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export PYTHONPATH=${H}:${OMNISTREAM_SWIFT_SITE}:${PYTHONPATH:-}  # repo root (eval/, sft/ imports), then the swift site: deepspeed 0.19.2 (same transformers/peft/accelerate versions as the swift trainer)
PY=${PYTHON:-python3}
echo "$(date -Is) node_rank=${NODE_RANK} host=$(hostname) master=${MASTER_ADDR}:${MASTER_PORT} nnodes=${NNODES}"
exec "${PY}" -m torch.distributed.run --nproc_per_node 8 --nnodes "${NNODES}" --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
  "${H}/sft/backbones/nemotron/train_lora.py" \
  --dataset "${DATASET}" --output_dir "${OUT_DIR}" --deepspeed "${H}/sft/backbones/nemotron/${ZERO_CONFIG:-zero3.json}" \
  --epochs "${EPOCHS}" --max_steps "${MAX_STEPS}" --grad_accum "${GRAD_ACCUM}" --learning_rate "${LR}" \
  --lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}" --save_steps "${SAVE_STEPS}" --max_length 16384 \
  --seed 1337 --targets "${TARGETS}" --workers 8
