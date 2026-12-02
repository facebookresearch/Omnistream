#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

: "${OMNISTREAM_REPO:?see configs/paths.example.env}" "${OMNISTREAM_STORAGE:?see configs/paths.example.env}" "${OMNISTREAM_SWIFT_SITE:?see configs/paths.example.env}"
set -euo pipefail

GRPO_PYTHON=${GRPO_PYTHON:-${PYTHON:-python3}}

test -d ${OMNISTREAM_STORAGE}
test -d "${GRPO_CODE_DIR}/rl"

# GRPO_CODE_DIR is the repository root (`import rl`, `import eval`, ...); patches/pth holds the sitecustomize.py
# that every Python process on this PYTHONPATH auto-imports; OMNISTREAM_SWIFT_SITE = patched ms-swift / deepspeed.
export PYTHONPATH="${GRPO_CODE_DIR}:${OMNISTREAM_REPO}/patches/pth:${OMNISTREAM_SWIFT_SITE}${PYTHONPATH:+:${PYTHONPATH}}"

GRPO_ARGS=(
  "${GRPO_CODE_DIR}/rl/submit.py"
  prepare
  --config "${GRPO_CONFIG}"
)
if [[ "${GRPO_REBUILD_PROMPTS:-0}" == 1 ]]; then
  GRPO_ARGS+=(--rebuild-prompts)
fi

"${GRPO_PYTHON}" "${GRPO_ARGS[@]}"
