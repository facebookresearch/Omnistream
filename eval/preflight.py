#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fail an evaluation *before* generation if its model wiring cannot produce a real score.

Two failure modes would otherwise go unnoticed:

1. *Wrong model directory.* `eval/harness.py` resolves each registry entry's `model_path` from a
   per-backbone environment variable (`QWEN3_OMNI_DIR`, `GEMMA4_IT_DIR`, `NEMOTRON_OMNI_DIR`). If it is not
   exported, the entry falls back to its default; when that directory does not exist, `transformers` treats
   it as a Hub repo id and fails inside a worker whose stderr nobody reads.

2. *Silently un-applied adapter.* PEFT injects LoRA modules from `adapter_config.json` regardless of what
   the state dict holds, and `_load_peft_adapter`'s only guard counts *injected* tensors. An adapter whose
   keys do not line up with the loaded module tree therefore loads as all-zero, the job exits 0, and the
   fine-tuned run reports the pretrained model's number.

Both are checked cheaply on the CPU (safetensors headers plus the base checkpoint's weight index).

Usage (called by `python -m eval.run` in the `prepare` stage):
    python -m eval.preflight --model qwen3_omni_30b_sft \
        --model-dir ${OMNISTREAM_STORAGE}/models/Qwen3-Omni-30B-A3B-Instruct \
        --adapter ${OMNISTREAM_WORKSPACE}/adapters/<run_id>/<group>

`--adapter` may be empty, which asserts the chosen registry entry carries no adapter. The backbone's
model-dir environment variable must already be exported: the point is to observe what the evaluation
workers will resolve.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.harness import build_model_registry

# PEFT names every adapter tensor `base_model.model.<module_path>.lora_{A,B}.weight`.
PLAIN_PREFIX = "base_model.model."
THINKER_PREFIX = "base_model.model.thinker."

# Qwen3-Omni ships a full omni checkpoint whose thinker subtree is rooted at `thinker.`, while the
# registry loads the thinker class alone. Probe the bare name first so an already-thinker-only
# checkpoint directory (and the Gemma-4 checkpoint) also validates.
SUBTREE_PREFIXES = ("", "thinker.")


def _fail(message: str) -> None:
    print(f"PREFLIGHT FAIL {message}", file=sys.stderr)
    raise SystemExit(3)


def _base_weight_names(model_dir: Path) -> set[str]:
    """Return every parameter name in the base checkpoint, from the shard index or the lone file."""
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        return set(json.loads(index.read_text(encoding="utf-8"))["weight_map"])
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as handle:
            return set(handle.keys())
    _fail(f"{model_dir} has neither model.safetensors.index.json nor model.safetensors")
    raise AssertionError("unreachable")


def check_registry(model: str, model_dir: Path, adapter: str) -> None:
    """Assert the registry entry the worker will pick resolves to the backbone's dir and adapter."""
    registry = build_model_registry(adapter_dir=adapter or None)
    if model not in registry:
        _fail(f"registry has no entry {model!r}; known: {sorted(registry)[:12]}...")
    spec = registry[model]

    resolved = Path(spec.model_path).resolve()
    expected = model_dir.resolve()
    if resolved != expected:
        _fail(
            f"{model} resolves model_path={resolved} but the backbone's weights are {expected}. "
            f"The backbone's model-dir environment variable is not exported into the eval process."
        )
    if not (expected / "config.json").is_file():
        _fail(f"{expected}/config.json is missing")

    got = spec.adapter_dir or ""
    if got != adapter:
        _fail(f"{model} carries adapter_dir={got!r} but the job supplies {adapter!r}")
    print(f"PREFLIGHT ok registry {model} -> {resolved} adapter={adapter or '<base>'}")


def check_adapter(model_dir: Path, adapter: Path) -> None:
    """Assert the adapter's keys land on real base parameters and hold trained (non-zero) deltas."""
    from safetensors import safe_open

    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        _fail(f"{weights} is missing")

    """
    Step 1: key layout. `thinker.`-prefixed keys mean strip_thinker_prefix.py did not run, which is
    the all-zero-adapter trap -- the registry loads the thinker class, one level shallower.
    """
    with safe_open(str(weights), framework="pt") as handle:
        keys = list(handle.keys())
        stale = [key for key in keys if key.startswith(THINKER_PREFIX)]
        if stale:
            _fail(
                f"{weights} still carries {len(stale)} `thinker.`-prefixed keys, e.g. {stale[0]!r}"
            )
        off_prefix = [key for key in keys if not key.startswith(PLAIN_PREFIX)]
        if off_prefix:
            _fail(f"unexpected LoRA key prefix, e.g. {off_prefix[0]!r}")

        """
        Step 2: trained deltas. A freshly injected, never-loaded LoRA has lora_B == 0, so an
        all-zero lora_B is indistinguishable from "the adapter was never applied".
        """
        dead = [
            key
            for key in keys
            if ".lora_B." in key and handle.get_tensor(key).abs().sum().item() == 0.0
        ]
        if dead:
            _fail(
                f"{len(dead)} lora_B tensors are all-zero, e.g. {dead[0]!r}; this scores the pretrained model"
            )
        lora_b_count = sum(1 for key in keys if ".lora_B." in key)

    """
    Step 3: key alignment. Every targeted module must exist in the base checkpoint, otherwise PEFT
    injects modules the state dict never fills.
    """
    base_names = _base_weight_names(model_dir)
    # Expert LoRA (`target_parameters`) is a stack of PEFT ParamWrappers named
    # `<...>.experts[.base_layer]*.lora_{A,B}.weight`, while the base checkpoint stores experts
    # unfused (`<...>.experts.<i>.gate_proj.weight`). Such keys align when the `experts` module exists
    # and the adapter holds exactly one lora_A/lora_B pair per configured target parameter.
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    target_parameters = config.get("target_parameters") or []

    def _param_module(key: str) -> str | None:
        module = key[len(PLAIN_PREFIX) :].rsplit(".lora_", 1)[0]
        while module.endswith(".base_layer"):
            module = module[: -len(".base_layer")]
        return module if module.endswith(".experts") else None

    param_keys = [key for key in keys if _param_module(key)]
    if param_keys and len(param_keys) != 2 * len(target_parameters):
        _fail(
            f"{len(param_keys)} expert LoRA tensors but adapter_config lists {len(target_parameters)} "
            f"target_parameters (expected 2 each); strip_thinker_prefix.py or training dropped some"
        )
    for prefix in SUBTREE_PREFIXES:
        base_modules = {
            ".".join(parts[:i])
            for parts in (name.split(".") for name in base_names if name.startswith(prefix))
            for i in range(1, len(parts))
        }
        missing = [
            key
            for key in keys
            if (
                prefix + _param_module(key) not in base_modules
                if _param_module(key)
                else prefix + key[len(PLAIN_PREFIX) :].rsplit(".lora_", 1)[0] + ".weight"
                not in base_names
            )
        ]
        missing += [
            name
            for name in target_parameters
            if prefix + name.rsplit(".", 1)[0] not in base_modules
        ]
        if not missing:
            print(
                f"PREFLIGHT ok adapter {adapter} {len(keys)} tensors "
                f"({lora_b_count} non-zero lora_B) align with {model_dir} under {prefix or '<root>'!r}"
            )
            return
    _fail(
        f"{len(missing)} adapter keys have no matching base parameter in {model_dir} "
        f"under any of {SUBTREE_PREFIXES}, e.g. {missing[0]!r}; PEFT would load an all-zero adapter"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="model registry name the worker will load"
    )
    parser.add_argument(
        "--model-dir", required=True, help="base weights dir the registry entry must resolve to"
    )
    parser.add_argument(
        "--adapter",
        default="",
        help="normalized adapter dir, or empty for the base model",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    adapter = args.adapter.strip()

    check_registry(args.model, model_dir, adapter)
    if adapter:
        check_adapter(model_dir, Path(adapter))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
