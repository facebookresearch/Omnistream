# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark adapters (manifest builders), causal media and prediction merging for the evaluation benchmarks.

`python -m eval.benchmarks.prepare` normalizes official annotations into manifests: QIVD into the harness
conversation format, EgoConv (Wearable-AI), OmniMMI and AudioMC into the causal `omni_streaming_v1` schema
(`eval.benchmarks.common`).
"""

from eval.benchmarks.audiomc import (
    adapt_audiomc,
    AUDIOMC_MAX_TURNS,
    AUDIOMC_SYSTEM_PROMPT,
    iter_audiomc_rows,
    validate_audiomc_sample,
)
from eval.benchmarks.common import iter_jsonl, load_json_rows, STREAM_SCHEMA, validate_stream_sample
from eval.benchmarks.omnimmi import (
    adapt_omnimmi,
    canonical_omnimmi_task,
    OMNIMMI_FILES,
    OMNIMMI_SYSTEM_PROMPT,
    parse_timestamp_range,
)
from eval.benchmarks.qivd import adapt_qivd, QIVD_REPEAT_SYSTEM
from eval.benchmarks.egoconv import adapt_wearable_convqa, WEARABLE_SYSTEM_PROMPT

__all__ = [
    "AUDIOMC_MAX_TURNS",
    "AUDIOMC_SYSTEM_PROMPT",
    "OMNIMMI_FILES",
    "OMNIMMI_SYSTEM_PROMPT",
    "QIVD_REPEAT_SYSTEM",
    "STREAM_SCHEMA",
    "WEARABLE_SYSTEM_PROMPT",
    "adapt_audiomc",
    "adapt_omnimmi",
    "adapt_qivd",
    "adapt_wearable_convqa",
    "canonical_omnimmi_task",
    "iter_audiomc_rows",
    "iter_jsonl",
    "load_json_rows",
    "parse_timestamp_range",
    "validate_stream_sample",
    "validate_audiomc_sample",
]
