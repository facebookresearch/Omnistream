#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Per-node ms-swift LoRA worker for Qwen3-Omni (started once per node by sft/train.py, through srun in a Slurm
# allocation). LoRA rank/alpha come from LORA_RANK / LORA_ALPHA, and TARGET_PARAMS adds LoRA on the fused MoE expert
# weights (`experts` = gate_up_proj and down_proj of all 48 thinker layers). Do NOT pass a --target_regex string: peft 0.19's transformers-v5 config
# conversion turns a regex string into a set of characters and matches unrelated modules (audio layers).
# lora_dropout must be 0: peft 0.19 lora.ParamWrapper (target_parameters on fused experts) rejects dropout != 0.
# INIT_ADAPTER (optional): a swift-layout LoRA dir whose tensors initialise the fresh LoRA, exported as
# SWIFT_INIT_LORA_STATE (read by the patched swift/pipelines/train/tuner.py, see
# patches/ms-swift-4.3.2-tuner.patch; swift --adapters crashes on target_parameters adapters);
# unset = fresh LoRA.

: "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}" "${OMNISTREAM_VENV:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -euo pipefail

export NODE_RANK=${SLURM_NODEID:-0}
export HOME=${OMNISTREAM_STORAGE}
export HF_HOME=${HOME}/hf_cache
export HF_HUB_CACHE=${HF_HOME}/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1

CACHE=${HF_HOME}/qwen3_lora_${SLURM_JOB_ID}_n${NODE_RANK}
export XDG_CACHE_HOME=${CACHE}
export TORCHINDUCTOR_CACHE_DIR=${CACHE}/inductor
export TRITON_CACHE_DIR=${CACHE}/triton
export FLASHINFER_WORKSPACE_DIR=${CACHE}/flashinfer
mkdir -p "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${FLASHINFER_WORKSPACE_DIR}"

export ENABLE_AUDIO_OUTPUT=false
export USE_AUDIO_IN_VIDEO=true
export FPS_MIN_FRAMES=4
export MAX_PIXELS=${VIDEO_MAX_PIXELS}
export FORCE_QWENVL_VIDEO_READER=decord
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

source ${OMNISTREAM_VENV}/bin/activate
ROOT=${OMNISTREAM_WORKSPACE}/swift
export PYTHONPATH=${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}:${PYTHONPATH:-}
mkdir -p "${ROOT}/bin" "${CACHE}/home/.cache"
export HOME=${CACHE}/home

FFMPEG=$(ls ${OMNISTREAM_VENV}/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-* 2>/dev/null | head -1)
if [[ -n "${FFMPEG}" ]]; then
  ln -sfn "${FFMPEG}" "${ROOT}/bin/ffmpeg"
fi
export PATH=${ROOT}/bin:${PATH}

if [[ -n "${INIT_ADAPTER:-}" ]]; then export SWIFT_INIT_LORA_STATE=${INIT_ADAPTER}; fi  # see header
if [[ "${TARGET_PARAMS}" == "experts" ]]; then
  TARGET_PARAMS=$(for i in $(seq 0 47); do printf 'thinker.model.layers.%d.mlp.experts.gate_up_proj thinker.model.layers.%d.mlp.experts.down_proj ' "$i" "$i"; done)
fi

python -m torch.distributed.run \
  --nproc_per_node 8 \
  --master_port "${MASTER_PORT}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" \
  ${OMNISTREAM_SWIFT_SITE}/swift/cli/sft.py \
  --model "${MODEL_PATH}" \
  --model_type "${MODEL_TYPE}" \
  --tuner_type lora \
  --deepspeed zero3 \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout 0 \
  --target_modules q_proj k_proj v_proj o_proj \
  --target_parameters ${TARGET_PARAMS} \
  --dataset "${DATASET}" \
  --freeze_vit true \
  --freeze_aligner true \
  --torch_dtype bfloat16 \
  --bf16 true \
  --attn_impl sdpa \
  --num_train_epochs "${EPOCHS}" \
  --max_length 16384 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate "${LR}" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --gradient_checkpointing true \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 4 \
  --logging_steps 5 \
  --split_dataset_ratio 0.002 \
  --eval_steps 400 \
  --dataloader_num_workers 8 \
  --seed 1337 \
  --output_dir "${OUT_DIR}"
