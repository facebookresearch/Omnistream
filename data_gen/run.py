#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""One driver for the OmniStream-Instruct data pipeline (the paper's six steps, then the export).

    python -m data_gen.run --config configs/data/omnistream_instruct.yaml --step all|1|2|3|4|5|6|export
                          [--limit N] [--dry_run] [--shard i --num_shards n]

Each step is a module of this package (`step1_annotation.py` ... `step6_verification.py`, `export.py`) exposing
`main(argv)` (and `run(cfg, args)` for programmatic use). The driver checks the config's top-level sections once
(every step checks its own section), then calls the selected steps in order through `main` with the common flags, so
each step parses its own options with their defaults; a step that exits non-zero stops the pipeline. With
--num_shards > 1 every step processes only its shard; steps that publish a merged output (e.g. step 6 and the
export) then need one more run without --num_shards.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from types import ModuleType

from omnistream import config

PACKAGE = "data_gen"  # the package holding the step modules
STEPS = (("1", "step1_annotation"), ("2", "step2_qa"), ("3", "step3_conversation"), ("4", "step4_spoken_rewrite"),
         ("5", "step5_speech_mixing"), ("6", "step6_verification"), ("export", "export"))
SECTIONS = {"llm", "tts", "sources", "tasks", "step1", "step2", "step3", "step4", "step5", "step6", "export",
            "release"}


def check_config(cfg: dict) -> None:
    """Unknown top-level sections are an error (catch typos); each step validates its own section."""
    unknown = sorted(set(cfg) - SECTIONS)
    if unknown:
        raise KeyError(f"unknown config sections {unknown} (allowed: {sorted(SECTIONS)})")


def load_step(module: str) -> ModuleType:
    name = f"{PACKAGE}.{module}"
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise FileNotFoundError(f"pipeline step {name} is missing") from error
    if not callable(getattr(mod, "main", None)):
        raise AttributeError(f"{name} must define main(argv)")
    return mod


def step_argv(args: argparse.Namespace) -> list[str]:
    """The common flags every step accepts."""
    argv = ["--config", args.config]
    if args.limit:
        argv += ["--limit", str(args.limit)]
    if args.dry_run:
        argv.append("--dry_run")
    if args.num_shards > 1:
        argv += ["--shard", str(args.shard), "--num_shards", str(args.num_shards)]
    return argv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", default="all", choices=["all"] + [s for s, _ in STEPS])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items per step")
    ap.add_argument("--dry_run", action="store_true", help="plan only: no model calls, no outputs")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args(argv)
    if not 0 <= args.shard < max(1, args.num_shards):
        ap.error("--shard must be in [0, --num_shards)")
    check_config(config.load(args.config))
    selected = [m for s, m in STEPS if args.step in ("all", s)]
    for module in selected:
        print(f"=== {module} ===", flush=True)
        try:
            load_step(module).main(step_argv(args))
        except SystemExit as stop:
            if stop.code not in (None, 0):
                print(f"{module} stopped the pipeline (exit {stop.code})", file=sys.stderr)
                return stop.code if isinstance(stop.code, int) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
