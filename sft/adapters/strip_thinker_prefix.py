#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize a swift-produced Qwen3-Omni LoRA adapter so the eval registry can load it.

`swift` trains against the full `Qwen3OmniMoeForConditionalGeneration`, so every LoRA tensor it
writes is named `base_model.model.thinker.<module>...`. The evaluation registry in
`eval/harness.py` loads `Qwen3OmniMoeThinkerForConditionalGeneration`
directly, whose injected LoRA modules sit one level shallower at `base_model.model.<module>...`.

That mismatch does NOT raise. PEFT injects the LoRA modules from `adapter_config.json` regardless
of what the state dict contains, and `_load_peft_adapter`'s only guard counts *injected* tensors,
not *loaded* ones. A raw swift checkpoint therefore loads as an all-zero adapter and the run
silently reports base-model numbers. This script strips the extra `thinker.` level from the tensor
names (and from `target_parameters` in `adapter_config.json`); tensor values are unchanged.

Usage:
    python -m sft.adapters.strip_thinker_prefix --adapter <swift_checkpoint_dir> --out <normalized_dir>

`--out` always ends up directly loadable: keys are rewritten when they carry the extra `thinker.`
level, and the source files are symlinked when they do not. Re-running with an unchanged source is
a no-op.
"""

from __future__ import annotations

import argparse
import os
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

CONFIG_NAME = "adapter_config.json"
WEIGHTS_NAME = "adapter_model.safetensors"
EXTRA_NAMES = ("additional_config.json",)
MARKER_NAME = "thinkerfix.json"

# PEFT names every tensor `base_model.model.<module_path>.lora_{A,B}.weight`. swift's extra level
# is the `thinker.` submodule of the full omni wrapper.
PLAIN_PREFIX = "base_model.model."
THINKER_PREFIX = "base_model.model.thinker."


def _source_identity(adapter: Path) -> dict[str, object]:
    """Describe the source adapter well enough to detect a changed checkpoint."""
    weights = adapter / WEIGHTS_NAME
    stat = weights.stat()
    return {"source": str(adapter), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _link(source: Path, target: Path) -> None:
    # Atomic replace: concurrent evals of the same run race on this link.
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(source)
    os.replace(tmp, target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="swift LoRA checkpoint directory")
    parser.add_argument("--out", required=True, help="directory to write the loadable adapter into")
    parser.add_argument("--force", action="store_true", help="rebuild even when the marker matches")
    args = parser.parse_args()

    adapter = Path(args.adapter)
    out = Path(args.out)
    config = adapter / CONFIG_NAME
    weights = adapter / WEIGHTS_NAME
    for path in (config, weights):
        if not path.is_file():
            raise SystemExit(f"{adapter} is not a PEFT adapter directory: missing {path.name}")

    """
    Step 1: classify the key layout. A mixed file means the checkpoint is not what either the
    trainer or the eval registry produces, so guessing would be worse than stopping.
    """
    with safe_open(str(weights), framework="pt") as handle:
        keys = list(handle.keys())
    if not keys:
        raise SystemExit(f"{weights} holds no tensors")
    thinker_keys = [key for key in keys if key.startswith(THINKER_PREFIX)]
    if thinker_keys and len(thinker_keys) != len(keys):
        raise SystemExit(
            f"{weights} mixes {len(thinker_keys)} `thinker.`-prefixed keys with "
            f"{len(keys) - len(thinker_keys)} plain keys; refusing to guess"
        )
    off_prefix = [key for key in keys if not key.startswith(PLAIN_PREFIX)]
    if off_prefix:
        raise SystemExit(f"unexpected LoRA key prefix, e.g. {off_prefix[0]!r}")

    identity = {**_source_identity(adapter), "tensors": len(keys), "remapped": bool(thinker_keys)}
    # Expert LoRA (`target_parameters`, e.g. qwen3_omni/train.sbatch) names full-model parameters
    # `thinker.model.layers.N.mlp.experts.*`. On the thinker alone PEFT only warns that they match
    # nothing and loads the adapter without its expert tensors (in a load test 192 of 768 were dropped).
    adapter_config = json.loads(config.read_text())
    target_parameters = adapter_config.get("target_parameters") or []
    if thinker_keys and target_parameters:
        adapter_config["target_parameters"] = sorted(
            name[len("thinker.") :] if name.startswith("thinker.") else name for name in target_parameters
        )
        identity["target_parameters_stripped"] = True

    """
    Step 2: skip when a previous run already normalized this exact checkpoint.
    """
    marker = out / MARKER_NAME
    produced = [out / CONFIG_NAME, out / WEIGHTS_NAME]
    if not args.force and marker.is_file() and all(path.exists() for path in produced):
        try:
            previous = json.loads(marker.read_text())
        except json.JSONDecodeError:
            previous = {}
        if previous == identity:
            print(f"thinkerfix: reusing {out} (source unchanged, remapped={identity['remapped']})")
            print(out)
            return 0

    out.mkdir(parents=True, exist_ok=True)

    """
    Step 3: produce the loadable adapter.
    """
    if not thinker_keys:
        # Already thinker-shaped. Link rather than copy ~69 MB per run.
        _link(weights, out / WEIGHTS_NAME)
        _link(config, out / CONFIG_NAME)
        for name in EXTRA_NAMES:
            if (adapter / name).is_file():
                _link(adapter / name, out / name)
        print(f"thinkerfix: {adapter} already matches the thinker; linked {len(keys)} tensors")
    else:
        with safe_open(str(weights), framework="pt") as handle:
            metadata = handle.metadata()
            tensors = {}
            for key in keys:
                tensors[PLAIN_PREFIX + key[len(THINKER_PREFIX) :]] = handle.get_tensor(key)
        if len(tensors) != len(keys):
            raise SystemExit("key collision while stripping the `thinker.` level")
        temporary = out / (WEIGHTS_NAME + ".tmp")
        save_file(tensors, str(temporary), metadata=metadata or None)
        temporary.replace(out / WEIGHTS_NAME)
        if identity.get("target_parameters_stripped"):
            (out / CONFIG_NAME).write_text(json.dumps(adapter_config, indent=2) + "\n")
        else:
            shutil.copyfile(config, out / CONFIG_NAME)
        for name in EXTRA_NAMES:
            if (adapter / name).is_file():
                shutil.copyfile(adapter / name, out / name)
        print(f"thinkerfix: rewrote {len(tensors)} tensors from {adapter} into {out}")

    marker.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
