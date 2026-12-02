# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Student-family dispatch for the cross-tokenizer OPD stages.

`teacher/score_xtok.py` (and through `xtok_teacher_identity` the update stages) needs two
student-specific helpers: which completion tokens are answer text (`answer_mask_and_text_tokens`)
and a fingerprint of the student tokenizer (`student_tokenizer_fingerprint`). `model.family` in the
OPD config selects the module that provides them:

* `gemma4`        -> `gemma4/student.py` (Gemma-4-E4B-it)
* `nemotron_omni` -> `nemotron/student.py` (Nemotron-3-Nano-Omni-30B-A3B instruct)

Both modules import torch / transformers lazily, so the teacher process stays light.

Example:
    helpers = student_module(config)
    mask, text_index, stopped = helpers.answer_mask_and_text_tokens(ids, tokenizer, stop_ids)
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Mapping

FAMILY_MODULES = {"gemma4": "rl.gemma4.student", "nemotron_omni": "rl.nemotron.student"}


def student_module(config: Mapping[str, Any]) -> ModuleType:
    """Return the student helper module for `config["model"]["family"]`."""

    family = str(config["model"]["family"])
    if family not in FAMILY_MODULES:
        raise ValueError(f"no cross-tokenizer student helpers for model.family {family!r}")
    return importlib.import_module(FAMILY_MODULES[family])
