#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Submit one RL cycle (GRPO or OPD) for any backbone: the single entry point of `rl/`.

    python -m rl.run --config configs/rl/<grpo|opd>_<qwen3_omni|gemma4|nemotron>.yaml --cycle N [--dry_run]

The config picks the algorithm (an `opd.teacher` section means OPD, otherwise GRPO; the cross-tokenizer GRPO configs
carry an `opd:` section only for the reused OPD update trainer) and the backbone (`model.family`), and
this script calls the existing launcher with the cycle's arguments; it does not change what the launchers do:

* `grpo_qwen3_omni`: `python -m rl.submit submit --mode full --cycles N` (prepares the prompt partitions, then
  chains cycles 1..N).
* `opd_*`: `rl/slurm/submit_opd.sh CONFIG PROMPTS CYCLE_DIR POLICY` (rollouts -> teacher scores -> update, 3 jobs).
* `grpo_gemma4`, `grpo_nemotron`: `sbatch rl/slurm/grpo_xtok_cycle_1node.sbatch` (rollouts -> judge rewards ->
  update, 1 job).

Defaults (each can be overridden):

* CYCLE_DIR = `<data.output_root, else ${OMNISTREAM_WORKSPACE}/rl/<name>>/cycle_<N>`.
* POLICY = `__INITIAL__` (the config's `model.sft_checkpoint`) for cycle 1, else `<cycle N-1 dir>/update/adapter`.
* PROMPTS = the prompt files of the Qwen3-Omni runs, shared by all backbones: GRPO
  `<output_root of grpo_qwen3_omni.yaml>/prompts/train_cycle_<N>.jsonl` (written by its prepare stage), OPD
  `<output_root of opd_qwen3_omni.yaml>/prompts/opd_cycle_<N>.jsonl`.

The Qwen3-Omni GRPO pipeline always starts at cycle 1 (`--cycle N` submits cycles 1..N as one job chain) and takes
`--mode smoke|pilot|full`. The other launchers read their smoke-test knobs from the environment (`OPD_LIMIT`,
`OPD_MAX_STEPS`, `GRPO_LIMIT`, `GRPO_MAX_STEPS`, ...; see the headers of the scripts in rl/slurm/). `--dry_run`
prints the command, its environment and the resolved paths as JSON and submits nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from omnistream.paths import setting
from rl.runtime import load_yaml

FAMILIES = ("qwen3_omni", "gemma4", "nemotron_omni")
# `FAMILY` / `--family` values of the cross-tokenizer GRPO stages (rl/slurm/run_grpo_cycle_in_alloc.sh).
XTOK_FAMILY = {"gemma4": "gemma", "nemotron_omni": "nemotron"}


def algorithm_of(config: dict[str, Any]) -> str:
    """Return "opd" when the config names an OPD teacher (`opd.teacher`), else "grpo"."""

    return "opd" if "teacher" in (config.get("opd") or {}) else "grpo"


def output_root(config: dict[str, Any]) -> Path:
    """Return `data.output_root`, else `${OMNISTREAM_WORKSPACE}/rl/<name>` (the configs without an output root)."""

    root = (config.get("data") or {}).get("output_root")
    if root:
        return Path(root)
    return Path(os.environ.get("OMNISTREAM_WORKSPACE", "${OMNISTREAM_WORKSPACE}")) / "rl" / str(config["name"])


def cycle_dir(config: dict[str, Any], cycle: int) -> Path:
    return output_root(config) / f"cycle_{cycle}"


def default_policy(config: dict[str, Any], cycle: int) -> str:
    """Cycle 1 starts from the SFT adapter (`__INITIAL__`), cycle n from cycle n-1's update."""

    return "__INITIAL__" if cycle == 1 else str(cycle_dir(config, cycle - 1) / "update" / "adapter")


def default_prompts(config_path: Path, algorithm: str, cycle: int) -> Path:
    """Prompt file of cycle `cycle`: the Qwen3-Omni run's partition, shared by every backbone."""

    qwen_path = config_path.parent / f"{algorithm}_qwen3_omni.yaml"
    if not qwen_path.is_file():
        raise SystemExit(f"{qwen_path} not found (it defines the shared prompt files); pass --prompts")
    qwen_config = load_yaml(qwen_path)
    name = f"train_cycle_{cycle}.jsonl" if algorithm == "grpo" else f"opd_cycle_{cycle}.jsonl"
    return output_root(qwen_config) / "prompts" / name


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the launcher command, its environment and the cycle's paths (no side effects)."""

    config_path = args.config.resolve()
    config = load_yaml(config_path)
    family = str(config["model"]["family"])
    if family not in FAMILIES:
        raise SystemExit(f"model.family {family!r} is not one of {FAMILIES}")
    algorithm = algorithm_of(config)
    repo = Path(setting("OMNISTREAM_REPO"))
    env = {"OMNISTREAM_REPO": str(repo)}
    plan: dict[str, Any] = {"config": str(config_path), "algorithm": algorithm, "family": family, "cycle": args.cycle}

    if algorithm == "grpo" and family == "qwen3_omni":
        if args.policy or args.prompts or args.cycle_dir:
            raise SystemExit("the Qwen3-Omni GRPO pipeline derives policy, prompts and cycle dirs itself "
                             "(cycles 1..N under data.output_root); drop --policy / --prompts / --cycle_dir")
        plan["launcher"] = "rl/submit.py"
        plan["command"] = [args.python, "-m", "rl.submit", "submit", "--config", str(config_path),
                           "--mode", args.mode, "--cycles", str(args.cycle), "--python", args.python]
        plan["cycle_dirs"] = [str(cycle_dir(config, c)) for c in range(1, args.cycle + 1)]
        plan["note"] = f"submits cycles 1..{args.cycle} as one job chain (the pipeline always starts at cycle 1)"
        plan["env"] = env
        return plan

    if args.mode != "full":
        raise SystemExit("--mode applies to the Qwen3-Omni GRPO pipeline only; the other launchers read OPD_LIMIT / "
                         "GRPO_LIMIT / ... from the environment for smoke tests")
    out = Path(args.cycle_dir) if args.cycle_dir else cycle_dir(config, args.cycle)
    policy = args.policy or default_policy(config, args.cycle)
    prompts = Path(args.prompts) if args.prompts else default_prompts(config_path, algorithm, args.cycle)
    plan.update({"cycle_dir": str(out), "policy": policy, "prompts": str(prompts)})
    if algorithm == "opd":
        plan["launcher"] = "rl/slurm/submit_opd.sh"
        plan["command"] = ["bash", str(repo / "rl" / "slurm" / "submit_opd.sh"), str(config_path), str(prompts),
                           str(out), policy]
    else:
        sbatch = ["sbatch"]
        if os.environ.get("SLURM_ACCOUNT"):
            sbatch += ["-A", os.environ["SLURM_ACCOUNT"]]
        if os.environ.get("SLURM_QOS"):
            sbatch += ["-q", os.environ["SLURM_QOS"]]
        exports = (f"ALL,FAMILY={XTOK_FAMILY[family]},CONFIG={config_path},PROMPTS={prompts},CYCLE_DIR={out},"
                   f"POLICY={policy}")
        plan["launcher"] = "rl/slurm/grpo_xtok_cycle_1node.sbatch"
        plan["command"] = sbatch + ["--output", str(out / "logs" / "grpo-xtok-%j.log"), "--export", exports,
                                    str(repo / "rl" / "slurm" / "grpo_xtok_cycle_1node.sbatch")]
    plan["env"] = env
    return plan


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="configs/rl/<grpo|opd>_<backbone>.yaml")
    parser.add_argument("--cycle", type=int, required=True, help="cycle number (1-based)")
    parser.add_argument("--policy", help="policy adapter to start from (default: see the module docstring)")
    parser.add_argument("--prompts", help="prompt file of this cycle (default: see the module docstring)")
    parser.add_argument("--cycle_dir", help="output directory of this cycle (default: <output root>/cycle_<N>)")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="full",
                        help="Qwen3-Omni GRPO pipeline mode (rl/submit.py)")
    parser.add_argument("--python", default=setting("PYTHON"), help="interpreter for the Qwen3-Omni GRPO stages")
    parser.add_argument("--dry_run", action="store_true", help="print the plan as JSON and submit nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cycle < 1:
        raise SystemExit("--cycle starts at 1")
    plan = build_plan(args)
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0
    if "prompts" in plan and not Path(plan["prompts"]).is_file():
        raise SystemExit(f"prompt file not found: {plan['prompts']} (pass --prompts)")
    if "cycle_dir" in plan:
        Path(plan["cycle_dir"], "logs").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **plan["env"]}
    env["PYTHONPATH"] = str(Path(setting("OMNISTREAM_REPO"))) + (
        f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else "")
    return subprocess.call(plan["command"], env=env)


if __name__ == "__main__":
    sys.exit(main())
