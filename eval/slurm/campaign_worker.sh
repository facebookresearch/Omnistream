#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# One campaign generation shard (srun task of campaign_generate.sbatch): node-local caches, a GPU check, an
# ffmpeg on PATH, then `python -m eval.run "$@" --shard_index ${SLURM_PROCID}`.
#
# Env: PYTHON, GPUS_PER_TASK (visible GPUs this task must see, default 2), SLURM_PROCID / SLURM_LOCALID / SLURM_JOB_ID.
: "${OMNISTREAM_REPO:?see configs/paths.example.env}"
set -euo pipefail
export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

PY=${PYTHON:-python3}
SHARD_INDEX=${SLURM_PROCID:-0}
NODE_CACHE_ROOT=/tmp/omnistream_eval_${SLURM_JOB_ID:-local}_p${SLURM_LOCALID:-0}
mkdir -p "${NODE_CACHE_ROOT}/bin" "${NODE_CACHE_ROOT}/xdg" "${NODE_CACHE_ROOT}/torch_extensions" "${NODE_CACHE_ROOT}/triton"
export XDG_CACHE_HOME=${NODE_CACHE_ROOT}/xdg
export TORCH_EXTENSIONS_DIR=${NODE_CACHE_ROOT}/torch_extensions
export TRITON_CACHE_DIR=${NODE_CACHE_ROOT}/triton
export PATH=${NODE_CACHE_ROOT}/bin:${PATH}

"${PY}" - "${GPUS_PER_TASK:-2}" <<'PY'
import sys
import torch

expected = int(sys.argv[1])
visible = torch.cuda.device_count()
if visible != expected:
    raise SystemExit(f"expected {expected} visible GPUs, found {visible}")
for index in range(visible):
    gib = torch.cuda.get_device_properties(index).total_memory / 2**30
    if gib < 75:
        raise SystemExit(f"GPU {index} has only {gib:.1f} GiB; expected an 80GB-class GPU")
print(f"validated {visible} x 80GB-class GPUs")
PY

if ! command -v ffmpeg >/dev/null 2>&1; then
  FFMPEG=$("${PY}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
  ln -sfn "${FFMPEG}" "${NODE_CACHE_ROOT}/bin/ffmpeg"
fi

echo "$(date -Is) shard=${SHARD_INDEX} host=$(hostname) devices=${CUDA_VISIBLE_DEVICES:-unset}"
exec "${PY}" -m eval.run "$@" --shard_index "${SHARD_INDEX}"
