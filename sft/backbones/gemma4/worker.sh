#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Per-node ms-swift LoRA worker for Gemma-4-E4B, started once per node by sft/train.py (through srun in a Slurm
# allocation).
#
# Two settings beyond a plain swift sft call matter for mixture data:
#   * --loss_scale last_round -- mixture files interleave single-turn rows with multi-turn history
#     rows. Left on swift's `default`, a 4-turn row trains on all 4 assistant answers while a
#     single-turn row trains on 1, so the single-turn:history ratio would move the supervised-span
#     count as well as the row count. `last_round` is a no-op on single-turn rows, so it means the
#     same thing for every mixture ratio.
#   * --max_steps -- an optional fixed optimizer-step budget. Mixtures with slightly different row
#     counts have different natural step counts; pinning the budget makes a comparison between
#     them independent of schedule length. MAX_STEPS=-1 (default) trains the full --num_train_epochs.
#
# Env consumed (exported by sft/train.py from the config):
#   MASTER_ADDR MASTER_PORT NNODES   -- torchrun rendezvous
#   MODEL_PATH MODEL_TYPE            -- which model, which swift template
#   LORA_RANK LORA_ALPHA LORA_DROPOUT -- LoRA (TUNER_ARGS, if set, replaces the whole tuner block; it expands
#                                       UNQUOTED, so it must not contain | ( ))
#   TARGET_REGEX                     -- must be set (possibly empty); read under `set -u`
#   DATASET OUT_DIR                  -- data in, checkpoints out
#   EPOCHS GRAD_ACCUM LR SAVE_STEPS  -- optimiser schedule
#   FPS FPS_MAX_FRAMES VIDEO_MAX_PIXELS -- frame budget, applied via sitecustomize.py
#   LOSS_SCALE MAX_STEPS             -- loss masking and step budget (see above)
: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}" "${OMNISTREAM_VENV:?see configs/paths.example.env}" "${OMNISTREAM_WORKSPACE:?see configs/paths.example.env}"
set -uo pipefail
export NODE_RANK=${SLURM_NODEID:-0}

# `last_round` masks every assistant turn except the final one. Single-turn rows are
# unaffected, so this is safe to apply uniformly to single-turn data and to every mixture.
LOSS_SCALE=${LOSS_SCALE:-last_round}

# Optional optimizer-step budget (--max_steps). MAX_STEPS=-1 falls back to the natural
# --num_train_epochs count.
MAX_STEPS=${MAX_STEPS:--1}

# LoRA on the language model; the target modules are TARGET_REGEX (below), which replaces --target_modules here.
TUNER_ARGS=${TUNER_ARGS:-"--tuner_type lora --deepspeed zero3 --lora_rank ${LORA_RANK} --lora_alpha ${LORA_ALPHA} --lora_dropout ${LORA_DROPOUT} --target_modules q_proj k_proj v_proj o_proj"}

EXTRA_SFT_ARGS=()
if [ "$MAX_STEPS" != "-1" ]; then
  EXTRA_SFT_ARGS+=(--max_steps "$MAX_STEPS")
fi

export HOME=${OMNISTREAM_STORAGE}
export HF_HOME=$HOME/hf_cache HF_HUB_CACHE=$HOME/hf_cache/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
CACHE=$HF_HOME/gemma4_lora_${SLURM_JOB_ID:-0}_n${NODE_RANK}
export XDG_CACHE_HOME=$CACHE TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export TRITON_CACHE_DIR=$CACHE/triton FLASHINFER_WORKSPACE_DIR=$CACHE/flashinfer
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_DIR"
export ENABLE_AUDIO_OUTPUT=false USE_AUDIO_IN_VIDEO=true
export FPS_MIN_FRAMES=4 MAX_PIXELS=$VIDEO_MAX_PIXELS
export FORCE_QWENVL_VIDEO_READER=decord OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ${OMNISTREAM_VENV}/bin/activate
ROOT=${OMNISTREAM_WORKSPACE}/swift
# sitecustomize.py lives in $ROOT/pth and is auto-imported by every torchrun worker. It
# applies the qwen fps/frame patch AND the two Gemma-4 video patches (decord backend,
# frame clamp) without which the gemma4 data loader raises on every row.
export PYTHONPATH=${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}:${PYTHONPATH:-}
mkdir -p $ROOT/bin
ln -sf "$(ls ${OMNISTREAM_VENV}/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-* 2>/dev/null|head -1)" $ROOT/bin/ffmpeg 2>/dev/null||true
export PATH=$ROOT/bin:$PATH
export HOME=$CACHE/home; mkdir -p "$HOME/.cache"

# A target_modules regex cannot ride in $TUNER_ARGS: that expands unquoted, so the shell would
# eat the | ( ) characters. Carry it in its own variable and pass it as a quoted array.
TARGET_REGEX_ARG=()
[ -n "$TARGET_REGEX" ] && TARGET_REGEX_ARG=(--target_modules "$TARGET_REGEX")

if [ "$NODE_RANK" = "0" ]; then
  echo "$(date -Is) worker model_type=$MODEL_TYPE loss_scale=$LOSS_SCALE max_steps=$MAX_STEPS grad_accum=$GRAD_ACCUM dataset=$DATASET"
fi

python -m torch.distributed.run --nproc_per_node 8 --master_port $MASTER_PORT \
  --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR \
  ${OMNISTREAM_SWIFT_SITE}/swift/cli/sft.py \
  --model "$MODEL_PATH" --model_type "$MODEL_TYPE" \
  $TUNER_ARGS "${TARGET_REGEX_ARG[@]}" \
  --dataset "$DATASET" \
  --loss_scale "$LOSS_SCALE" \
  --freeze_vit true --freeze_aligner true \
  --torch_dtype bfloat16 --bf16 true --attn_impl sdpa \
  --num_train_epochs $EPOCHS --max_length 16384 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps $GRAD_ACCUM \
  --learning_rate $LR --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --weight_decay 0.0 --max_grad_norm 1.0 --gradient_checkpointing true \
  --save_steps $SAVE_STEPS --save_total_limit 4 --logging_steps 5 \
  --split_dataset_ratio 0.002 --eval_steps 400 \
  --dataloader_num_workers 8 --seed 1337 \
  --output_dir "$OUT_DIR" \
  ${EXTRA_SFT_ARGS[@]+"${EXTRA_SFT_ARGS[@]}"}
