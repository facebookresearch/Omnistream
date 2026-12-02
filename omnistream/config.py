# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""YAML configs: `inherit:` (one parent) and `include:` (list of fragments) are deep-merged, then ${VAR} is expanded."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load(path: str | Path) -> dict[str, Any]:
    # ${OMNISTREAM_REPO} in configs defaults to this checkout, so only storage/workspace must be set by the user.
    os.environ.setdefault("OMNISTREAM_REPO", str(Path(__file__).resolve().parents[1]))
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text()) or {}
    base: dict[str, Any] = {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = merge(base, load(path.parent / parent))
    for part in cfg.pop("include", []) or []:  # config fragments, merged in order
        base = merge(base, load(path.parent / part))
    return expand(merge(base, cfg))


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        out = os.path.expandvars(value)
        if "${" in out:
            raise RuntimeError(f"unset environment variable in config value {value!r} (see configs/paths.example.env)")
        return out
    return value
