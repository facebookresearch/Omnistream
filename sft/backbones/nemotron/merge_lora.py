#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Merge a Nemotron-Omni PEFT LoRA adapter into a full BF16 checkpoint that vLLM can serve.

The evaluation serves weights through vLLM (no PEFT in the client), so an SFT run is evaluated from a
merged copy. Works shard by shard on CPU (one ~4 GB shard in memory at a time): every adapter pair
`base_model.model.<module>.lora_{A,B}.weight` updates checkpoint tensor `<module>.weight` as
`W + (lora_alpha / r) * B @ A` (fp32 math, stored back in the base dtype). Every adapter module must
match a checkpoint tensor (else exit 3: the adapter would be silently dropped). Non-weight files
(config, tokenizer, remote code, chat template) are copied. `MERGED_FROM` (adapter path) is written last
and marks the copy complete.

Usage:
    python -m sft.backbones.nemotron.merge_lora --base /path/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
        --adapter /path/checkpoint-172 --out /path/merged/<run>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "base_model.model."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    t0 = time.time()

    config = json.load(open(os.path.join(args.adapter, "adapter_config.json")))
    scale = float(config["lora_alpha"]) / float(config["r"])
    pairs: dict[str, dict[str, str]] = {}
    with safe_open(os.path.join(args.adapter, "adapter_model.safetensors"), framework="pt") as reader:
        for key in reader.keys():
            if not key.startswith(PREFIX) or ".lora_" not in key:
                print(f"unexpected adapter key {key}", file=sys.stderr)
                return 3
            module, rest = key[len(PREFIX):].rsplit(".lora_", 1)
            pairs.setdefault(module, {})["A" if rest.startswith("A") else "B"] = key
    index = json.load(open(os.path.join(args.base, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    missing = [m for m in pairs if f"{m}.weight" not in weight_map]
    if missing or any(len(v) != 2 for v in pairs.values()):
        print(f"{len(missing)} adapter modules have no checkpoint tensor, e.g. {missing[:3]}", file=sys.stderr)
        return 3
    by_shard: dict[str, list[str]] = {}
    for module in pairs:
        by_shard.setdefault(weight_map[f"{module}.weight"], []).append(module)

    tmp = args.out + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name in os.listdir(args.base):
        src = os.path.join(args.base, name)
        if name.endswith(".safetensors") or name.startswith("."):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(tmp, name))
        else:
            shutil.copy2(src, os.path.join(tmp, name))
    adapter = safe_open(os.path.join(args.adapter, "adapter_model.safetensors"), framework="pt")
    merged, max_rel = 0, 0.0
    for shard in sorted(set(weight_map.values())):
        src = os.path.join(args.base, shard)
        if shard not in by_shard:
            shutil.copy2(src, os.path.join(tmp, shard))
            continue
        tensors = {}
        with safe_open(src, framework="pt") as reader:
            metadata = reader.metadata()
            for key in reader.keys():
                tensors[key] = reader.get_tensor(key)
        for module in by_shard[shard]:
            key = f"{module}.weight"
            a = adapter.get_tensor(pairs[module]["A"]).float()
            b = adapter.get_tensor(pairs[module]["B"]).float()
            w = tensors[key]
            delta = scale * (b @ a)
            if tuple(delta.shape) != tuple(w.shape):
                print(f"{key}: delta {tuple(delta.shape)} != weight {tuple(w.shape)}", file=sys.stderr)
                return 3
            new = (w.float() + delta).to(w.dtype)
            max_rel = max(max_rel, float(delta.norm() / (w.float().norm() + 1e-12)))
            tensors[key] = new.contiguous()
            merged += 1
        save_file(tensors, os.path.join(tmp, shard), metadata=metadata or {"format": "pt"})
        print(f"{time.strftime('%H:%M:%S')} {shard}: merged {len(by_shard[shard])} modules", flush=True)
    if merged != len(pairs):
        print(f"merged {merged} != adapter modules {len(pairs)}", file=sys.stderr)
        return 3
    json.dump({"adapter": args.adapter, "modules": merged, "scale": scale, "max_rel_delta_norm": max_rel,
               "base": args.base, "seconds": round(time.time() - t0)},
              open(os.path.join(tmp, "merge_report.json"), "w"), indent=2)
    shutil.rmtree(args.out, ignore_errors=True)
    os.replace(tmp, args.out)
    with open(os.path.join(args.out, "MERGED_FROM"), "w") as handle:
        handle.write(args.adapter)
    print(f"merged {merged} LoRA modules (scale {scale}, max rel |dW|/|W| {max_rel:.4f}) -> {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
