# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Resolve the three locations every OmniStream script uses (see configs/paths.example.env).

OMNISTREAM_REPO       this repository (defaults to the package's parent directory)
OMNISTREAM_STORAGE    inputs: models/, raw datasets, benchmark downloads, caches
OMNISTREAM_WORKSPACE  outputs: generated data, checkpoints, evaluation results, logs
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def repo() -> Path:
    return Path(os.environ.get("OMNISTREAM_REPO") or Path(__file__).resolve().parents[1])


def _required(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"set {name} (see configs/paths.example.env)")
    return Path(value)


def storage() -> Path:
    return _required("OMNISTREAM_STORAGE")


def workspace() -> Path:
    return _required("OMNISTREAM_WORKSPACE")


def data_dir(step: str) -> Path:
    """Directory for one pipeline step's outputs, e.g. data_dir("step2_qa")."""
    path = workspace() / "data" / step
    path.mkdir(parents=True, exist_ok=True)
    return path


def setting(name: str) -> str:
    """Return one path setting from the environment (see configs/paths.example.env).

    OMNISTREAM_REPO defaults to this repository and PYTHON to the running interpreter; every other setting is
    required.
    """
    if name == "OMNISTREAM_REPO":
        return str(repo())
    if name == "PYTHON":
        return os.environ.get("PYTHON") or sys.executable
    return str(_required(name))
