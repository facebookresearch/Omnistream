#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Launch and monitor the deterministic shards of the streaming runner (`eval.generate.streaming`).

One worker per `--gpu_groups` entry (semicolon-separated `CUDA_VISIBLE_DEVICES` values, e.g. `0,1;2,3` for
Qwen3-Omni, `0;1;...;7` for Gemma-4, `cpu;cpu;...` for the CPU-only Nemotron clients); worker i writes
`predictions_shard_{i:03d}.jsonl` and `shard_{i:03d}.log` under `--out_dir`. Every worker runs with
`--history_mode predicted --use_audio_in_video --resume`, so a rerun only generates missing conversations.
Workers run `python -m eval.generate.streaming` with the repository root on `PYTHONPATH`.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from omnistream.paths import repo

logger: logging.Logger = logging.getLogger(__name__)


@dataclass
class Worker:
    """Track one inference shard process and its log handle."""

    index: int
    process: subprocess.Popen[bytes]
    log: IO[bytes]
    log_path: Path


def _parse_gpu_groups(raw: str) -> list[str]:
    """Parse semicolon-separated `CUDA_VISIBLE_DEVICES` groups."""
    return [group.strip() for group in raw.split(";") if group.strip()]


def _parse_env(values: list[str]) -> dict[str, str]:
    """Parse repeated `KEY=VALUE` environment overrides."""
    parsed: dict[str, str] = {}
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key:
            raise ValueError(f"invalid --env {value!r}; expected KEY=VALUE")
        parsed[key] = item
    return parsed


def _base_command(args: argparse.Namespace) -> list[str]:
    """Build the backend-specific executable and common generation arguments."""
    command = [str(args.python), "-m", args.runner_module, "--backend", "qwen"]
    command.extend(["--model", args.model])
    if args.adapter:
        command.extend(["--adapter", str(args.adapter)])
    if args.model_alias:
        command.extend(["--model_alias", args.model_alias])
    command.extend(
        [
            "--eval_jsonl",
            str(args.eval_jsonl),
            "--media_cache",
            str(args.media_cache),
            "--history_mode",
            "predicted",
            "--use_audio_in_video",
            "--resume",
        ]
    )
    return command


def _shard_layout(args: argparse.Namespace) -> tuple[int, list[str]]:
    """Validate and return the shard count and local GPU groups."""
    gpu_groups = _parse_gpu_groups(args.gpu_groups)
    if not gpu_groups:
        raise ValueError("local inference requires --gpu_groups")
    return len(gpu_groups), gpu_groups


def _launch_workers(
    args: argparse.Namespace,
    shards: int,
    gpu_groups: list[str],
) -> list[Worker]:
    """Start every requested generation shard."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_command = _base_command(args)
    common_env = {**os.environ, **_parse_env(args.env)}
    # The workers import the `eval` package: keep the repository root on their PYTHONPATH.
    root = str(repo())
    if root not in common_env.get("PYTHONPATH", "").split(":"):
        common_env["PYTHONPATH"] = ":".join(part for part in (root, common_env.get("PYTHONPATH", "")) if part)
    workers: list[Worker] = []
    for index in range(shards):
        output = args.out_dir / f"predictions_shard_{index:03d}.jsonl"
        log_path = args.out_dir / f"shard_{index:03d}.log"
        command = [
            *base_command,
            "--out_jsonl",
            str(output),
            "--num_shards",
            str(shards),
            "--shard_index",
            str(index),
        ]
        env = dict(common_env)
        if args.backend == "local":
            env["CUDA_VISIBLE_DEVICES"] = gpu_groups[index]
        log = log_path.open("ab")
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env
        )
        workers.append(Worker(index=index, process=process, log=log, log_path=log_path))
        logger.info(
            "started shard %d/%d pid=%d log=%s", index, shards, process.pid, log_path
        )
    return workers


def _wait_workers(workers: list[Worker], shards: int) -> list[str]:
    """Wait for workers and return failure descriptions."""
    failures: list[str] = []
    try:
        for worker in workers:
            return_code = worker.process.wait()
            worker.log.close()
            if return_code:
                failures.append(
                    f"shard {worker.index} exited {return_code}; log={worker.log_path}"
                )
            else:
                logger.info("completed shard %d/%d", worker.index, shards)
    except BaseException:
        for worker in workers:
            if worker.process.poll() is None:
                worker.process.terminate()
            if not worker.log.closed:
                worker.log.close()
        raise
    return failures


def run_shards(args: argparse.Namespace) -> None:
    """Launch all shards, wait for completion, and reject any failed worker."""
    shards, gpu_groups = _shard_layout(args)
    failures = _wait_workers(
        _launch_workers(args, shards, gpu_groups),
        shards,
    )
    if failures:
        raise RuntimeError("; ".join(failures))


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["local"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model_alias", default="")
    parser.add_argument("--eval_jsonl", type=Path, required=True)
    parser.add_argument("--media_cache", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--runner_module", default="eval.generate.streaming")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--gpu_groups", default="")
    parser.add_argument("--env", action="append", default=[])
    return parser


def main() -> None:
    """Run sharded generation."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run_shards(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
