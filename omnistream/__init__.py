# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared library for the OmniStream data pipeline (`data_gen`), training (`sft`, `rl`) and evaluation (`eval`).

config: YAML configs with `inherit:` / `include:` and `${VAR}` expansion. io: JSONL, atomic writes, sharding.
llm: OpenAI-compatible chat client. paths: repository, storage and workspace locations. schema: record types.
media: ffmpeg helpers (probe, cut, mix). leakindex: decontamination against the evaluation benchmarks.
"""
