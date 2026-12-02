#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch one OmniStream training run from a YAML config.

A config names a backbone (Qwen3-Omni, Gemma-4 or Nemotron), a prepared training file and the optimisation
settings. Backbone defaults live in `configs/backbones/<name>.yaml`; recipe configs under `configs/sft/` inherit
from them and add the data and schedule (see `sft/README.md`). Training data is prepared beforehand with
the same config: `sft/targets.py` builds the targets (reference answers for SFT, verified own answers for VSFT)
and `sft/mixture.py` writes the training file (`data.train_file`, default
${OMNISTREAM_WORKSPACE}/training/<recipe>/<backbone>/train.jsonl).

This script only resolves the config and starts the backbone worker
(`sft/backbones/<backbone>/worker.sh`), which runs torchrun on each node:

    python -m sft.train --config configs/sft/vsft_qwen3_omni.yaml            # inside a Slurm allocation
    python -m sft.train --config configs/sft/vsft_qwen3_omni.yaml --dry_run  # print the environment
    python -m sft.train --config configs/sft/vsft_qwen3_omni.yaml --limit 2  # smoke test: 2 optimizer steps

Inside a Slurm allocation the worker is started once per node with `srun`; otherwise it runs on the local node.
"""

from __future__ import annotations

import argparse
import os
import random
import shlex
import subprocess
import sys
from pathlib import Path

from omnistream import config as config_lib
from omnistream import paths
from sft import mixture  # the training file the recipe's mixture step writes


def worker_env(cfg: dict, run_name: str) -> dict[str, str]:
    """Translate the config into the environment variables the backbone worker reads."""
    lora, optim, video = cfg.get("lora", {}), cfg.get("optim", {}), cfg.get("video", {})
    out_root = Path(cfg.get("output_root", os.path.join(os.environ.get("OMNISTREAM_WORKSPACE", "."), "checkpoints")))
    env = {
        "MODEL_PATH": cfg["model"],
        "MODEL_TYPE": cfg.get("model_type", ""),
        "DATASET": str(mixture.train_file(cfg)),
        "OUT_DIR": str(out_root / run_name),
        "EPOCHS": str(cfg.get("epochs", 1)),
        "MAX_STEPS": str(cfg.get("max_steps", -1)),
        "LR": str(optim.get("lr", 2e-4)),
        "GRAD_ACCUM": str(optim.get("grad_accum", 8)),
        "SAVE_STEPS": str(cfg.get("save_steps", 54)),
        "LORA_RANK": str(lora.get("rank", 16)),
        "LORA_ALPHA": str(lora.get("alpha", 32)),
        "LORA_DROPOUT": str(lora.get("dropout", 0.0)),
        "TARGET_MODULES": " ".join(lora.get("target_modules", [])),
        "TARGET_REGEX": lora.get("target_regex", ""),
        "TARGET_PARAMS": " ".join(lora.get("target_parameters", [])),
        "TARGETS": ",".join(lora.get("targets", [])),
        "LOSS_SCALE": cfg.get("loss_scale", "default"),
        "MAX_LENGTH": str(cfg.get("max_length", 16384)),
        "ZERO_CONFIG": cfg.get("zero_config", ""),
        "FPS": str(video.get("fps", 2)),
        "FPS_MAX_FRAMES": str(video.get("max_frames", 45)),
        "FPS_MIN_FRAMES": str(video.get("min_frames", 4)),
        "VIDEO_MAX_PIXELS": str(video.get("max_pixels", 100352)),
        "USE_AUDIO_IN_VIDEO": str(video.get("use_audio_in_video", True)).lower(),
        "GPUS_PER_NODE": str(cfg.get("resources", {}).get("gpus_per_node", 8)),
    }
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run_name", default=None, help="output subdirectory (default: config file stem + backbone)")
    parser.add_argument("--dry_run", action="store_true", help="print the worker environment and exit")
    parser.add_argument("--limit", type=int, default=0, help="stop after N optimizer steps (smoke test)")
    args = parser.parse_args()

    cfg = config_lib.load(args.config.resolve())
    if args.limit:
        cfg["max_steps"] = args.limit
    backbone = cfg["backbone"]
    worker = paths.repo() / "sft" / "backbones" / backbone / "worker.sh"
    if not worker.exists():
        raise SystemExit(f"no worker for backbone {backbone!r}: {worker}")
    run_name = args.run_name or f"{cfg.get('recipe', args.config.stem)}_{backbone}"
    env = worker_env(cfg, run_name)

    in_slurm = "SLURM_JOB_ID" in os.environ
    nodes = int(os.environ.get("SLURM_NNODES", "1")) if in_slurm else 1
    env["NNODES"] = str(nodes)
    env["MASTER_PORT"] = str(20000 + random.randrange(20000))
    if in_slurm:
        hosts = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                               check=True, capture_output=True, text=True).stdout.split()
        env["MASTER_ADDR"] = hosts[0]
    else:
        env["MASTER_ADDR"] = "127.0.0.1"
    want = int(cfg.get("resources", {}).get("nodes", 1))
    if nodes != want:
        print(f"[train] note: config asks for {want} node(s), running on {nodes}", file=sys.stderr)

    if args.dry_run:
        for key, value in sorted(env.items()):
            print(f"{key}={shlex.quote(value)}")
        print(f"# worker: {worker}")
        return
    if not Path(env["DATASET"]).is_file():
        raise SystemExit(f"training file not found: {env['DATASET']} (build it first: sft/targets.py, then "
                         "sft/mixture.py with the same config; see sft/README.md)")
    Path(env["OUT_DIR"]).mkdir(parents=True, exist_ok=True)
    cmd = ["srun", "--export=ALL", "--ntasks-per-node=1", "bash", str(worker)] if in_slurm else ["bash", str(worker)]
    print(f"[train] {backbone}: {env['DATASET']} -> {env['OUT_DIR']}", file=sys.stderr)
    subprocess.run(cmd, check=True, env={**os.environ, **env})


if __name__ == "__main__":
    main()
