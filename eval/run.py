#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Evaluate one model on the OmniStream benchmarks: one entry point for every benchmark and backbone.

    python -m eval.run --benchmark {qivd,omnistream_st,omnistream_mt,audiomc,egoconv,omnimmi} \\
        --backbone {qwen3_omni,gemma4,nemotron} [--checkpoint DIR] [--run_id ID] [--dry_run]

Run from the repository root (or with it on PYTHONPATH). Every step runs a module of this package
(`python -m eval....`) or a shell script under eval/ with the repository root first on PYTHONPATH.

`--checkpoint` is a LoRA checkpoint trained from the backbone (omit it for the pretrained model). The run reads
`configs/eval/<benchmark>.yaml` (manifest, protocol, grader, metric, per-backbone limits; shared settings in
`configs/eval/defaults.yaml`) and runs the benchmark's protocol code:

* campaign protocol (qivd, omnistream_st, omnistream_mt, audiomc): `eval.generate.campaign generate` on
  local GPU groups (or the job's vLLM servers for Nemotron), `eval.generate.campaign merge`, then
  `eval.scoring.campaign` against a gpt-oss-20b grader server started on GPU 0
  (`eval/serve_grader.sh campaign`). Several campaign benchmarks can share one model load:
  `--benchmark qivd,omnistream_st`.
* streaming protocol (egoconv, omnimmi): `eval.generate.streaming_shards`, `eval.benchmarks.merge_predictions`,
  native metrics (`eval.scoring.streaming metrics`), then Grader B (`eval.scoring.streaming summary`) against a
  gpt-oss-20b grader server on two GPUs (`eval/serve_grader.sh stream`).

Stages (`--stage`, default all): prepare (adapter, inputs, preflight, campaign table / manifest audit),
generate, merge, score, publish (campaign). `--grader_url` scores against a running grader server instead of
starting one. `--limit N` is a smoke test on the first N rows: generation and merge only, no score.
`--shard_index I --num_shards N` runs one campaign generation shard in the current environment (for external
launchers such as `eval/slurm/campaign_generate.sbatch`).

Outputs under `--work_root` (default `${OMNISTREAM_WORKSPACE}`):
    results/<run_id>/<benchmark>/score_summary.json   score_percent, metric namespace, scored / expected
    results/<run_id>/<benchmark>/metrics.json         full metrics of the benchmark's scorer
    campaigns/<run_id>/<group>/                       campaign shards, predictions, grader caches
    results/<run_id>/<egoconv|omnimmi>/                streaming manifest copy, shards, predictions, grader cache
    adapters/<run_id>/<group>/, merged/<run_id>/      normalized LoRA adapter / merged Nemotron weights

`--dry_run` prints the resolved plan (config, environment, every command) as JSON and runs nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from omnistream import config as omni_config
from omnistream.paths import repo

REPO = repo()
EVAL_DIR = REPO / "eval"

BENCHMARKS = ("qivd", "omnistream_st", "omnistream_mt", "audiomc", "egoconv", "omnimmi")
BACKBONES = ("qwen3_omni", "gemma4", "nemotron")
STAGES = {
    "campaign": ("prepare", "generate", "merge", "score", "publish"),
    "streaming": ("prepare", "generate", "merge", "score"),
}
CONFIG_DIR = REPO / "configs" / "eval"
DECODING = {"do_sample": False, "max_new_tokens": 256}  # eval/harness.py, greedy
JUDGE_READY_ATTEMPTS = 180  # x 5 s
DEFAULT_JUDGE_PORTS = {"campaign": 18000, "stream": 8911}


def log(message: str) -> None:
    """Print one timestamped progress line to stderr."""
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", file=sys.stderr, flush=True)


# =========================================================================================
# Plan
# =========================================================================================


@dataclass
class Step:
    """One unit of work: a subprocess, a group of parallel shards, a graded scoring call or a Python action.

    `command` runs as a subprocess with the plan environment plus `env`. `parallel` holds one
    `(command, env, log_stem)` per shard (run together, first failure stops the rest). `judge` wraps the
    command in a grader server lifecycle. `action` is an in-process function (file writing / auditing).
    """

    stage: str
    name: str
    command: Optional[List[str]] = None
    env: Dict[str, str] = field(default_factory=dict)
    parallel: List[Dict[str, Any]] = field(default_factory=list)
    judge: Optional[Dict[str, Any]] = None
    action: Optional[Callable[[], None]] = None
    description: str = ""
    stdout: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"stage": self.stage, "name": self.name}
        if self.description:
            out["description"] = self.description
        if self.command is not None:
            out["command"] = list(self.command)
        if self.env:
            out["env"] = dict(self.env)
        if self.parallel:
            out["parallel"] = [
                {"command": list(item["command"]), "env": dict(item["env"]), "log": item["log"]}
                for item in self.parallel
            ]
        if self.judge is not None:
            out["grader"] = {k: v for k, v in self.judge.items() if k != "env"}
            out["grader"]["env"] = dict(self.judge.get("env") or {})
        if self.stdout:
            out["stdout"] = self.stdout
        return out


@dataclass
class Plan:
    """Everything one evaluation run needs: resolved settings, environment and ordered steps."""

    protocol: str
    benchmarks: List[str]
    backbone: str
    run_id: str
    settings: Dict[str, Any]
    env: Dict[str, str]
    steps: List[Step]

    def to_json(self) -> Dict[str, Any]:
        return {
            "protocol": self.protocol,
            "benchmarks": self.benchmarks,
            "backbone": self.backbone,
            "run_id": self.run_id,
            "settings": self.settings,
            "env": self.env,
            "steps": [step.to_json() for step in self.steps],
        }


def load_benchmark_config(benchmark: str, config_dir: Path = CONFIG_DIR) -> Dict[str, Any]:
    """Load `configs/eval/<benchmark>.yaml` (inheriting defaults.yaml) and validate the fixed decoding."""
    path = config_dir / f"{benchmark}.yaml"
    if not path.is_file():
        raise SystemExit(f"no config {path}")
    cfg = omni_config.load(path)
    if cfg.get("benchmark") != benchmark:
        raise SystemExit(f"{path}: benchmark key {cfg.get('benchmark')!r} != {benchmark!r}")
    if cfg.get("protocol") not in STAGES:
        raise SystemExit(f"{path}: protocol must be one of {sorted(STAGES)}")
    decoding = cfg.get("decoding") or {}
    for key, value in DECODING.items():
        if decoding.get(key) != value:
            raise SystemExit(
                f"{path}: decoding.{key}={decoding.get(key)!r}, but the harness decodes with {key}={value!r} "
                "for every backbone (eval/harness.py); the setting is not configurable"
            )
    return cfg


def default_run_id(backbone: str, checkpoint: Optional[str]) -> str:
    """Return `<backbone>_pretrained` or `<backbone>_<checkpoint parent>_<checkpoint name>`."""
    if not checkpoint:
        return f"{backbone}_pretrained"
    path = Path(checkpoint.rstrip("/"))
    return f"{backbone}_{path.parent.name}_{path.name}" if path.parent.name else f"{backbone}_{path.name}"


def _pythonpath(extra: List[str], base: Optional[str]) -> str:
    """PYTHONPATH of every step: the repository root first, then `paths.extra_pythonpath`, then the caller's."""
    parts = [str(REPO)] + [str(p) for p in extra]
    if base:
        parts.append(base)
    return ":".join(parts)


def _gpu_groups(raw: str) -> List[str]:
    return [group.strip() for group in raw.split(";") if group.strip()]


def build_plan(args: argparse.Namespace) -> Plan:
    """Resolve configs and arguments into a `Plan` (pure: no file system writes, no subprocesses)."""
    benchmarks = [name.strip() for name in args.benchmark.split(",") if name.strip()]
    unknown = [name for name in benchmarks if name not in BENCHMARKS]
    if unknown or not benchmarks:
        raise SystemExit(f"unknown benchmark(s) {unknown}; choose from {', '.join(BENCHMARKS)}")
    if len(set(benchmarks)) != len(benchmarks):
        raise SystemExit("duplicate benchmark names")
    configs = [load_benchmark_config(name, Path(args.config_dir)) for name in benchmarks]
    protocols = {cfg["protocol"] for cfg in configs}
    if len(protocols) != 1:
        raise SystemExit("benchmarks run together must share one protocol")
    protocol = protocols.pop()
    if protocol == "streaming" and len(benchmarks) > 1:
        raise SystemExit("streaming benchmarks run one at a time")
    if args.manifest and len(benchmarks) > 1:
        raise SystemExit("--manifest applies to a single benchmark")
    base_cfg = configs[0]
    backbone_cfg = (base_cfg.get("backbones") or {}).get(args.backbone)
    if backbone_cfg is None:
        raise SystemExit(f"unknown backbone {args.backbone!r}; choose from {', '.join(BACKBONES)}")
    if args.stage != "all" and args.stage not in STAGES[protocol]:
        raise SystemExit(f"stage {args.stage!r} is not part of the {protocol} protocol {STAGES[protocol]}")
    if args.shard_index is not None and (protocol != "campaign" or args.stage != "generate"):
        raise SystemExit("--shard_index runs one campaign generation shard: use it with --stage generate")
    if args.shard_index is not None and args.backbone == "nemotron":
        raise SystemExit("Nemotron generation runs as vLLM clients inside one job; --shard_index is not supported")
    if args.shard_index is not None and not args.num_shards:
        raise SystemExit("--shard_index needs --num_shards")

    paths = base_cfg["paths"]
    work_root = Path(args.work_root or paths["work_root"])
    run_id = args.run_id or default_run_id(args.backbone, args.checkpoint)
    group = "-".join(benchmarks)
    python = args.python or os.environ.get("PYTHON") or sys.executable
    checkpoint = args.checkpoint.rstrip("/") if args.checkpoint else ""
    model_dir = str(backbone_cfg["model_dir"])
    adapter_mode = backbone_cfg["adapter"]
    registry = backbone_cfg["registry"]

    """
    Step 1: model, adapter and served weights.
    """
    adapter = ""
    serve_dir = model_dir
    if checkpoint and adapter_mode == "strip_thinker_prefix":
        adapter = str(work_root / "adapters" / run_id / group)
    elif checkpoint and adapter_mode == "merge":
        serve_dir = str(work_root / "merged" / run_id)
    elif adapter_mode not in ("strip_thinker_prefix", "merge"):
        raise SystemExit(f"backbone {args.backbone}: unknown adapter mode {adapter_mode!r}")
    model = registry["finetuned"] if checkpoint else registry["pretrained"]
    is_nemotron = adapter_mode == "merge"

    """
    Step 2: environment shared by every step.
    """
    protocol_cfg = base_cfg["protocols"][protocol]
    env: Dict[str, str] = {str(k): str(v) for k, v in (protocol_cfg.get("env") or {}).items()}
    for cfg in configs:
        for key, value in ((cfg.get("backbone_env") or {}).get(args.backbone) or {}).items():
            env[str(key)] = str(value)
    env.update(
        {
            "OMNISTREAM_REPO": str(REPO),
            "REPO_ROOT": str(REPO),
            "PYTHON": python,
            "HF_HOME": str(paths["hf_home"]),
            "PYTHONPATH": _pythonpath(list(paths.get("extra_pythonpath") or []), os.environ.get("PYTHONPATH")),
            str(backbone_cfg["model_dir_env"]): serve_dir,
        }
    )
    extra_path = [str(p) for p in (paths.get("extra_path") or [])]
    if extra_path:
        env["PATH"] = ":".join(extra_path + [os.environ.get("PATH", "")])

    settings: Dict[str, Any] = {
        "benchmarks": {cfg["benchmark"]: _benchmark_summary(cfg) for cfg in configs},
        "backbone": {"name": args.backbone, **{k: v for k, v in backbone_cfg.items()}},
        "model_registry_name": model,
        "model_dir": model_dir,
        "serve_dir": serve_dir,
        "checkpoint": checkpoint,
        "adapter": adapter,
        "work_root": str(work_root),
        "python": python,
        "decoding": dict(DECODING),
        "grader": dict(base_cfg["judges"][base_cfg["judge"]]),
        "grader_url": args.grader_url or "",
        "limit": args.limit,
        "min_gpu_memory_gib": float(base_cfg["protocols"]["campaign"].get("min_gpu_memory_gib", 75)),
    }
    context = _Context(
        args=args,
        configs=configs,
        protocol=protocol,
        benchmarks=benchmarks,
        group=group,
        run_id=run_id,
        work_root=work_root,
        python=python,
        checkpoint=checkpoint,
        model=model,
        model_dir=model_dir,
        serve_dir=serve_dir,
        adapter=adapter,
        backbone=args.backbone,
        backbone_cfg=backbone_cfg,
        is_nemotron=is_nemotron,
        env=env,
        paths=paths,
        protocol_cfg=protocol_cfg,
        judge_cfg=dict(base_cfg["judges"][base_cfg["judge"]]),
    )
    steps = _campaign_steps(context) if protocol == "campaign" else _streaming_steps(context)
    if args.stage != "all":
        steps = [step for step in steps if step.stage == args.stage]
    settings.update(context.extra_settings)
    return Plan(protocol, benchmarks, args.backbone, run_id, settings, env, steps)


def _benchmark_summary(cfg: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("protocol", "manifest", "campaign_dataset", "expected", "media_cache", "judge", "metric", "backbone_env")
    return {key: cfg[key] for key in keys if key in cfg}


@dataclass
class _Context:
    args: argparse.Namespace
    configs: List[Dict[str, Any]]
    protocol: str
    benchmarks: List[str]
    group: str
    run_id: str
    work_root: Path
    python: str
    checkpoint: str
    model: str
    model_dir: str
    serve_dir: str
    adapter: str
    backbone: str
    backbone_cfg: Dict[str, Any]
    is_nemotron: bool
    env: Dict[str, str]
    paths: Dict[str, Any]
    protocol_cfg: Dict[str, Any]
    judge_cfg: Dict[str, Any]
    extra_settings: Dict[str, Any] = field(default_factory=dict)

    def manifest(self, cfg: Dict[str, Any]) -> str:
        return str(self.args.manifest or cfg["manifest"])


# =========================================================================================
# Shared steps: adapter, preflight, grader server
# =========================================================================================


def _adapter_steps(ctx: _Context) -> List[Step]:
    """Normalize a LoRA checkpoint (Qwen3-Omni / Gemma-4) or merge it into served weights (Nemotron)."""
    if not ctx.checkpoint:
        return []
    if ctx.is_nemotron:
        script = EVAL_DIR / "models" / "serve_nemotron.sh"
        return [
            Step(
                "prepare",
                "merge LoRA into served weights",
                command=["bash", "-c", f"source {shlex.quote(str(script))} && nemotron_prepare_weights"],
                env={
                    "RUN_CHECKPOINT": ctx.checkpoint,
                    "RUN_ID": ctx.run_id,
                    "WORK_ROOT": str(ctx.work_root),
                    "NEMOTRON_OMNI_BASE_DIR": ctx.model_dir,
                },
                description=f"merged checkpoint -> {ctx.serve_dir} (built once; reused while MERGED_FROM matches)",
            )
        ]
    checkpoint = Path(ctx.checkpoint)

    def check_checkpoint() -> None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
                raise SystemExit(f"{checkpoint} is not a LoRA checkpoint: missing {name}")

    return [
        Step("prepare", "check LoRA checkpoint", action=check_checkpoint, description=str(checkpoint)),
        Step(
            "prepare",
            "normalize adapter keys",
            command=[
                ctx.python,
                "-m",
                "sft.adapters.strip_thinker_prefix",
                "--adapter",
                ctx.checkpoint,
                "--out",
                ctx.adapter,
            ],
        ),
    ]


def _input_check_step(ctx: _Context, manifests: List[str]) -> Step:
    def check() -> None:
        missing = [path for path in manifests if not Path(path).is_file() or Path(path).stat().st_size == 0]
        if missing:
            raise SystemExit(f"missing benchmark manifest(s): {missing} (see eval/README.md)")
        if not (Path(ctx.serve_dir) / "config.json").is_file():
            raise SystemExit(f"{ctx.serve_dir}/config.json is missing (model weights not found)")

    return Step(
        "prepare", "check inputs", action=check, description=f"manifests {manifests}; weights {ctx.serve_dir}"
    )


def _preflight_step(ctx: _Context) -> Step:
    return Step(
        "prepare",
        "preflight registry and adapter",
        command=[
            ctx.python,
            "-m",
            "eval.preflight",
            "--model",
            ctx.model,
            "--model-dir",
            ctx.serve_dir,
            "--adapter",
            ctx.adapter,
        ],
    )


def _judge_spec(ctx: _Context, log_path: Path) -> Dict[str, Any]:
    """Describe the grader server (started by the score stage) or the external endpoint (`--grader_url`)."""
    judge = ctx.judge_cfg
    served_model = ctx.args.grader_model or judge["served_model"]
    if ctx.args.grader_url:
        return {"external": True, "url": ctx.args.grader_url.rstrip("/"), "served_model": served_model}
    port = ctx.args.grader_port or DEFAULT_JUDGE_PORTS[judge["profile"]]
    storage = os.environ.get("OMNISTREAM_STORAGE", "")
    return {
        "external": False,
        "profile": judge["profile"],
        "served_model": served_model,
        "port": port,
        "url": f"http://127.0.0.1:{port}/v1",
        "command": ["bash", str(EVAL_DIR / "serve_grader.sh"), judge["profile"]],
        "env": {
            "CUDA_VISIBLE_DEVICES": str(ctx.args.grader_gpus or judge["gpus"]),
            "JUDGE_PORT": str(port),
            "JUDGE_MODEL_PATH": str(ctx.paths["judge_model"]),
            "JUDGE_SERVED_MODEL": served_model,
            "OMNISTREAM_STORAGE": storage,
        },
        "log": str(log_path),
    }


def _judge_env(url: str, served_model: str, max_tokens: Optional[int]) -> Dict[str, str]:
    env = {
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "GPTOSS_URL": f"{url}/chat/completions",
        "GPTOSS_MODEL": served_model,
        "HF_HUB_OFFLINE": "1",
    }
    if max_tokens:
        env["GPTOSS_MAX_TOKENS"] = str(max_tokens)
    storage = os.environ.get("OMNISTREAM_STORAGE")
    if storage:
        env["TIKTOKEN_ENCODINGS_BASE"] = os.environ.get("TIKTOKEN_ENCODINGS_BASE", f"{storage}/tiktoken_encodings")
    return env


# =========================================================================================
# Campaign protocol (QIVD, OmniStream-Bench ST/MT, AudioMC)
# =========================================================================================


def campaign_table(datasets: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the `multimodal_model_campaign/v1` table read by `eval.generate.campaign`."""
    return {"schema": "multimodal_model_campaign/v1", "datasets": datasets}


def _campaign_steps(ctx: _Context) -> List[Step]:
    args = ctx.args
    campaign_dir = ctx.work_root / "campaigns" / ctx.run_id
    result_root = campaign_dir / ctx.group
    campaign_config = campaign_dir / f"{ctx.group}_campaign.json"
    alias = ctx.run_id
    datasets = []
    for cfg in ctx.configs:
        entry = dict(cfg["campaign_dataset"])
        datasets.append(
            {
                "name": entry["name"],
                "kind": entry["kind"],
                "path": ctx.manifest(cfg),
                "expected_rows": int(entry["expected_rows"]),
                "include_video_audio": bool(entry["include_video_audio"]),
                **({"history_mode": entry["history_mode"]} if "history_mode" in entry else {}),
            }
        )
    table = campaign_table(datasets)
    campaign_module = ["-m", "eval.generate.campaign"]
    limit_args = ["--limit", str(args.limit)] if args.limit else []
    map_args = ["--media_path_map", args.media_path_map] if args.media_path_map else []
    wav_cache = str(Path(tempfile.gettempdir()) / f"wav_cache_explicit_{ctx.run_id}_{ctx.group}")
    ctx.env["EXPLICIT_AUDIO_WAV_CACHE"] = wav_cache
    worker_env = {str(k): str(v) for k, v in (ctx.protocol_cfg.get("worker_env") or {}).items()}

    if ctx.is_nemotron:
        shards = int(args.num_shards or ctx.backbone_cfg["vllm_clients"])
        groups: List[str] = []
    elif args.shard_index is not None:
        shards = int(args.num_shards)
        groups = []
    else:
        groups = _gpu_groups(args.gpu_groups or ctx.backbone_cfg["campaign_gpu_groups"])
        shards = int(args.num_shards or len(groups))
        if args.stage in ("all", "generate") and shards != len(groups):
            raise SystemExit(
                f"--num_shards {shards} != {len(groups)} local GPU groups; use --num_shards with --stage merge "
                "(after an external multi-node generation) or with --shard_index"
            )
    ctx.extra_settings.update(
        {
            "campaign_config": str(campaign_config),
            "campaign_table": table,
            "result_root": str(result_root),
            "alias": alias,
            "num_shards": shards,
            "gpu_groups": groups,
        }
    )

    def generate_command(num_shards: int, shard_index: Any, resume: bool) -> List[str]:
        command = [
            ctx.python,
            *campaign_module,
            "generate",
            "--campaign",
            str(campaign_config),
            "--out_root",
            str(result_root),
            "--num_shards",
            str(num_shards),
            "--shard_index",
            str(shard_index),
            "--backend",
            "local",
            "--model",
            ctx.model,
            "--model_alias",
            alias,
            "--use_audio_in_video",
        ]
        if resume:
            command += ["--resume", "--retry_failures"]
            if ctx.adapter:
                command += ["--adapter", ctx.adapter]
        return command + map_args + limit_args

    def write_table() -> None:
        campaign_dir.mkdir(parents=True, exist_ok=True)
        result_root.mkdir(parents=True, exist_ok=True)
        campaign_config.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    steps: List[Step] = []
    steps += _adapter_steps(ctx)
    steps.append(_input_check_step(ctx, [entry["path"] for entry in datasets]))
    steps.append(Step("prepare", "write campaign table", action=write_table, description=str(campaign_config)))
    steps.append(_preflight_step(ctx))
    steps.append(
        Step(
            "prepare",
            "validate campaign (dry run)",
            command=generate_command(1, 0, resume=False) + ["--dry_run"],
        )
    )

    """
    Generation: one model load per shard, deterministic round-robin rows.
    """
    if ctx.is_nemotron:
        steps.append(
            Step(
                "generate",
                f"generate ({shards} vLLM client shards)",
                command=[
                    "bash",
                    str(EVAL_DIR / "models" / "nemotron_servers.sh"),
                    str(result_root),
                    str(shards),
                    "--",
                ]
                + generate_command(shards, "{shard}", resume=True),
                env={**worker_env, "NEMOTRON_SERVE_DIR": ctx.serve_dir},
            )
        )
    elif args.shard_index is not None:
        steps.append(
            Step(
                "generate",
                f"generate shard {args.shard_index}/{shards}",
                command=generate_command(shards, args.shard_index, resume=True),
                env=dict(worker_env),
            )
        )
    else:
        node_cache = Path(tempfile.gettempdir())
        parallel = []
        for index, group in enumerate(groups):
            cache = node_cache / f"omnistream_eval_{ctx.run_id}_{ctx.group}_p{index}"
            parallel.append(
                {
                    "command": generate_command(shards, index, resume=True),
                    "env": {
                        **worker_env,
                        "CUDA_VISIBLE_DEVICES": group,
                        "XDG_CACHE_HOME": str(cache / "xdg"),
                        "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
                        "TRITON_CACHE_DIR": str(cache / "triton"),
                    },
                    "log": str(result_root / f"shard_{index}"),
                    "gpus": len(group.split(",")),
                }
            )
        steps.append(Step("generate", f"generate ({shards} GPU shards)", parallel=parallel))

    merge = [
        ctx.python,
        *campaign_module,
        "merge",
        "--campaign",
        str(campaign_config),
        "--out_root",
        str(result_root),
        "--model_alias",
        alias,
        "--model_registry_name",
        ctx.model,
        "--base_model",
        ctx.serve_dir,
        "--adapter",
        ctx.adapter,
        "--num_shards",
        str(shards),
    ] + limit_args
    steps.append(Step("merge", "merge shards", command=merge))
    if args.limit:
        return steps  # smoke test: generation + merge only

    judge = _judge_spec(ctx, result_root / "grader_server.log")
    endpoint = json.dumps({"model": judge["served_model"], "base_url": judge["url"]}, separators=(",", ":"))
    score = [
        ctx.python,
        "-m",
        "eval.scoring.campaign",
        "--campaign",
        str(campaign_config),
        "--result_root",
        str(result_root),
        "--judge_a_endpoint",
        endpoint,
        "--judge_b_base_url",
        judge["url"],
        "--judge_model",
        judge["served_model"],
        "--workers",
        str(ctx.judge_cfg["workers"]),
    ]
    steps.append(
        Step(
            "score",
            "score with gpt-oss-20b",
            command=score,
            env=_judge_env(judge["url"], judge["served_model"], ctx.judge_cfg.get("max_output_tokens")),
            judge=judge,
        )
    )
    for cfg in ctx.configs:
        steps.append(
            Step(
                "publish",
                f"publish {cfg['benchmark']}",
                action=_publish_campaign_action(
                    result_root,
                    ctx.work_root / "results" / ctx.run_id,
                    cfg["campaign_dataset"]["name"],
                    cfg["benchmark"],
                ),
                description=str(ctx.work_root / "results" / ctx.run_id / cfg["benchmark"] / "score_summary.json"),
            )
        )
    return steps


def publish_campaign_result(result_root: Path, results: Path, campaign_name: str, benchmark: str) -> Path:
    """Copy one campaign dataset's metrics and write its `score_summary.json` (0-100 `score_percent`).

    Refuses a partial score (scored != expected) and an implausible one (<= 1 %, i.e. a broken run).
    """
    summary = json.loads((result_root / "score_summary.json").read_text(encoding="utf-8"))
    generation = json.loads((result_root / "generation_summary.json").read_text(encoding="utf-8"))
    record = summary["benchmarks"][campaign_name]
    expected, scored = int(record["expected"]), int(record["scored"])
    if scored != expected:
        raise SystemExit(f"{campaign_name} judged {scored}/{expected}; refusing to publish a partial score")
    percent = 100.0 * float(record["score"])
    # A genuine sub-1% accuracy means the run is broken (e.g. empty generations), so stop rather
    # than write a number that reads like a result.
    if percent <= 1.0:
        raise SystemExit(f"{campaign_name} scored {percent:.4f}% -- implausible, refusing to publish")
    directory = results / benchmark
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(result_root / campaign_name / "metrics.json", directory / "metrics.json")
    target = directory / "score_summary.json"
    target.write_text(
        json.dumps(
            {
                "schema": "omnistream_bench_score/v1",
                "benchmark": benchmark,
                "campaign_dataset": campaign_name,
                "score_percent": round(percent, 4),
                "score_fraction": float(record["score"]),
                "metric_namespace": record["metric_namespace"],
                "expected": expected,
                "scored": scored,
                "model": summary["model"],
                "model_registry_name": generation.get("model_registry_name", ""),
                "adapter": generation.get("adapter", ""),
                "campaign_result_root": str(result_root),
                "campaign_score_summary": str(result_root / "score_summary.json"),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"published {benchmark}={percent:.2f} ({scored}/{expected}) -> {directory}")
    return target


def _publish_campaign_action(
    result_root: Path, results: Path, campaign_name: str, benchmark: str
) -> Callable[[], None]:
    def action() -> None:
        publish_campaign_result(result_root, results, campaign_name, benchmark)

    return action


# =========================================================================================
# Streaming protocol (EgoConv, OmniMMI)
# =========================================================================================


def audit_streaming_manifest(
    source: Path,
    output: Path,
    expected: tuple,
    row_limit: int,
    coverage_path: Path,
    out_dir: Path,
    benchmark: str = "",
) -> Dict[str, int]:
    """Audit a streaming manifest and write the run-local copy the runner reads.

    1. Full-coverage audit of the WHOLE manifest (a row limit never weakens it): the expected
       conversation / turn counts, and every turn's clip (`prepared_video`, else the turn's or row's
       `video_path`) must exist -- a missing clip would otherwise become a `gen_error` row while the runner
       exits 0.
    2. Optional head (`row_limit`) for a smoke run; writes `manifest.jsonl` and `manifest.coverage.json`.
    3. Quarantines generation failures of earlier attempts: the runner resumes by conversation key, so
       `gen_error` rows are moved to `failed_<timestamp>/` and dropped from their shard (torn last lines from
       a killed job are dropped too); a stale merged `predictions.jsonl` is moved aside.
    """
    rows = []
    turns = 0
    missing = []
    resolved_turn_media = 0
    with source.open(encoding="utf-8") as reader:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            for turn in row.get("turns") or []:
                turns += 1
                prepared = turn.get("prepared_video")
                if prepared and Path(prepared).is_file():
                    resolved_turn_media += 1
                    continue
                fallback = turn.get("video_path") or row.get("video_path")
                if fallback and Path(fallback).is_file():
                    resolved_turn_media += 1
                else:
                    missing.append(
                        {
                            "conversation_id": row.get("conversation_id"),
                            "turn_id": turn.get("turn_id"),
                            "prepared_video": prepared,
                            "fallback_video": fallback,
                        }
                    )
            rows.append(row)

    wanted_rows, wanted_turns = expected
    if (len(rows), turns) != (wanted_rows, wanted_turns):
        raise SystemExit(f"manifest coverage mismatch: {(len(rows), turns)} != {(wanted_rows, wanted_turns)}")
    if missing:
        raise SystemExit(f"missing {len(missing)} manifest media files; first={missing[0]}")
    if resolved_turn_media != turns:
        raise SystemExit(f"resolved turn media mismatch: {resolved_turn_media} != {turns}")

    if row_limit > 0:
        rows = rows[:row_limit]
    effective_turns = sum(len(row.get("turns") or []) for row in rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as writer:
        for row in rows:
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, output)
    coverage_path.write_text(
        json.dumps(
            {
                "benchmark": benchmark,
                "full_rows": wanted_rows,
                "full_turns": wanted_turns,
                "row_limit": row_limit,
                "effective_rows": len(rows),
                "effective_turns": effective_turns,
                "source_manifest": str(source),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    stale = []
    for shard in sorted(out_dir.glob("predictions_shard_*.jsonl")):
        failed = 0
        good, torn = [], 0
        with shard.open(encoding="utf-8") as reader:
            for line in reader:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    torn += 1
                    continue
                good.append(line if line.endswith("\n") else line + "\n")
                if row.get("gen_error"):
                    failed += 1
        if torn:
            shard.write_text("".join(good), encoding="utf-8")
            log(f"dropped {torn} torn line(s) from {shard.name}")
        if failed:
            stale.append((shard, failed))
    if stale:
        attic = out_dir / f"failed_{time.strftime('%Y%m%dT%H%M%S')}"
        attic.mkdir(parents=True, exist_ok=True)
        for shard, failed in stale:
            shutil.copy2(str(shard), str(attic / shard.name))
            # Keeping the good rows means a rerun only regenerates the failed conversations.
            kept = [
                line
                for line in shard.read_text(encoding="utf-8").splitlines(keepends=True)
                if line.strip() and not json.loads(line).get("gen_error")
            ]
            shard.write_text("".join(kept), encoding="utf-8")
            log(f"dropped {failed} gen_error rows from {shard.name} (kept {len(kept)}; original -> {attic})")
        merged = out_dir / "predictions.jsonl"
        if merged.is_file():
            shutil.move(str(merged), str(attic / merged.name))
    log(
        f"manifest ready: full_rows={wanted_rows} full_turns={wanted_turns} "
        f"effective_rows={len(rows)} effective_turns={effective_turns}"
    )
    return {"rows": len(rows), "turns": effective_turns}


def validate_streaming_predictions(
    predictions: Path,
    coverage_path: Path,
    alias: str,
    model: str,
    adapter: str,
    backbone: str,
    gpu_groups: str,
) -> Dict[str, Any]:
    """Refuse to hand a broken run to the grader, then write `generation_summary.json`.

    Checks coverage (rows / turns of the run-local manifest), the model label, generation errors, empty
    answers (> 5 % of turns means the grader would score a near-zero run) and leaked `<think>` tags.
    """
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    expected = (int(coverage["effective_rows"]), int(coverage["effective_turns"]))
    with predictions.open(encoding="utf-8") as reader:
        rows = [json.loads(line) for line in reader if line.strip()]
    turns = sum(len(row.get("turn_predictions") or []) for row in rows)
    models = {row.get("model") for row in rows}
    generation_errors = sum(bool(row.get("gen_error")) for row in rows)
    empty_answers = sum(
        not str(turn.get("answer") or "").strip() for row in rows for turn in row.get("turn_predictions") or []
    )
    if (len(rows), turns) != expected:
        raise SystemExit(f"prediction coverage mismatch: {(len(rows), turns)} != {expected}")
    if models != {alias}:
        raise SystemExit(f"prediction model labels mismatch: {models} != {{{alias!r}}}")
    if generation_errors:
        raise SystemExit(f"prediction generation failures: {generation_errors}/{len(rows)} conversations")
    if empty_answers > 0.05 * turns:
        raise SystemExit(
            f"{empty_answers}/{turns} answers are empty -- refusing to publish a run the judge would score as near-zero"
        )
    think_leaks = sum(
        "<think>" in str(turn.get("answer") or "") or "</think>" in str(turn.get("answer") or "")
        for row in rows
        for turn in row.get("turn_predictions") or []
    )
    if think_leaks:
        raise SystemExit(f"{think_leaks}/{turns} answers contain <think> tags")
    summary = {
        "schema": "omnistream_stream_generation/v1",
        "alias": alias,
        "model_registry_name": model,
        "adapter": adapter,
        "backbone": backbone,
        "gpu_groups": gpu_groups,
        "code_tree": "eval",
        "rows": len(rows),
        "turns": turns,
        "empty_answers": empty_answers,
        "generation_errors": generation_errors,
        "coverage": coverage,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (predictions.parent / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log(f"predictions validated: rows={len(rows)} turns={turns} model={alias} empty_answers={empty_answers}")
    return summary


def adapter_fingerprint_command(python: str, alias: str, adapter: str) -> List[str]:
    """Command that proves the adapter holds non-zero tensors and logs its sha256."""
    code = (
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "from safetensors import safe_open\n"
        "alias, adapter = sys.argv[1], Path(sys.argv[2]).resolve()\n"
        "config = json.loads((adapter / 'adapter_config.json').read_text())\n"
        "weights = adapter / 'adapter_model.safetensors'\n"
        "digest = hashlib.sha256()\n"
        "with weights.open('rb') as reader:\n"
        "    for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b''):\n"
        "        digest.update(chunk)\n"
        "with safe_open(str(weights), framework='pt', device='cpu') as handle:\n"
        "    keys = list(handle.keys())\n"
        "    nonzero = sum(int(handle.get_tensor(key).count_nonzero()) for key in keys)\n"
        "if not keys or nonzero == 0:\n"
        "    raise SystemExit(f'{alias}: adapter contains no nonzero tensors: {adapter}')\n"
        "print(f'ADAPTER_SOURCE alias={alias} path={adapter} tensors={len(keys)} nonzero={nonzero} '\n"
        "      f'sha256={digest.hexdigest()} base={config.get(\"base_model_name_or_path\")}')\n"
    )
    return [python, "-c", code, alias, adapter]


def _streaming_steps(ctx: _Context) -> List[Step]:
    args = ctx.args
    cfg = ctx.configs[0]
    benchmark = cfg["benchmark"]
    tag = f"_limit{args.limit}" if args.limit else ""
    out = ctx.work_root / "results" / ctx.run_id / f"{benchmark}{tag}"
    manifest_copy = out / "manifest.jsonl"
    coverage = out / "manifest.coverage.json"
    media_cache = str(cfg["media_cache"])
    alias = ctx.run_id
    expected = (int(cfg["expected"]["conversations"]), int(cfg["expected"]["turns"]))
    ctx.env["EXPLICIT_AUDIO_WAV_CACHE"] = str(out / "wav_cache_explicit")
    ctx.env["XDG_CACHE_HOME"] = str(ctx.paths["cache_home"])
    if ctx.is_nemotron:
        groups_raw = ";".join(["cpu"] * int(ctx.backbone_cfg["vllm_clients"]))
    else:
        groups_raw = args.gpu_groups or ctx.backbone_cfg["streaming_gpu_groups"]
    ctx.extra_settings.update(
        {
            "out_dir": str(out),
            "media_cache": media_cache,
            "alias": alias,
            "gpu_groups": groups_raw,
            "expected": list(expected),
        }
    )

    steps: List[Step] = []
    steps += _adapter_steps(ctx)
    steps.append(_input_check_step(ctx, [ctx.manifest(cfg)]))
    if ctx.adapter:
        steps.append(
            Step("prepare", "adapter fingerprint", command=adapter_fingerprint_command(ctx.python, alias, ctx.adapter))
        )
    steps.append(_preflight_step(ctx))

    def audit() -> None:
        audit_streaming_manifest(
            Path(ctx.manifest(cfg)), manifest_copy, expected, int(args.limit or 0), coverage, out, benchmark
        )
        Path(media_cache).mkdir(parents=True, exist_ok=True)
        Path(ctx.env["EXPLICIT_AUDIO_WAV_CACHE"]).mkdir(parents=True, exist_ok=True)

    steps.append(
        Step(
            "prepare",
            "audit manifest",
            action=audit,
            description=(
                f"{ctx.manifest(cfg)} -> {manifest_copy} "
                f"(expected {expected[0]} conversations / {expected[1]} turns)"
            ),
        )
    )

    shards_command = [
        ctx.python,
        "-m",
        "eval.generate.streaming_shards",
        "--backend",
        "local",
        "--model",
        ctx.model,
        "--model_alias",
        alias,
        "--eval_jsonl",
        str(manifest_copy),
        "--media_cache",
        media_cache,
        "--out_dir",
        str(out),
        "--python",
        ctx.python,
        "--gpu_groups",
        groups_raw,
        "--env",
        f"PYTHONPATH={ctx.env['PYTHONPATH']}",
        "--env",
        "HF_HUB_OFFLINE=1",
    ]
    for backbone_cfg in (ctx.configs[0].get("backbones") or {}).values():
        name = str(backbone_cfg["model_dir_env"])
        value = ctx.env.get(name) or str(backbone_cfg["model_dir"])
        shards_command += ["--env", f"{name}={value}"]
    if ctx.adapter:
        shards_command += ["--adapter", ctx.adapter]
    if args.media_path_map:
        raise SystemExit("--media_path_map is not supported by the streaming runner launcher; rewrite the manifest")
    if ctx.is_nemotron:
        steps.append(
            Step(
                "generate",
                "generate (vLLM servers + CPU client shards)",
                command=["bash", str(EVAL_DIR / "models" / "nemotron_servers.sh"), str(out), "1", "--"]
                + shards_command,
                env={
                    "NEMOTRON_SERVE_DIR": ctx.serve_dir,
                    "NEMOTRON_WAV_CACHE": str(out / "wav_cache_explicit" / "nemotron16k"),
                },
            )
        )
    else:
        steps.append(Step("generate", f"generate ({len(_gpu_groups(groups_raw))} shards)", command=shards_command))

    def merge_and_validate() -> None:
        shards = sorted(out.glob("predictions_shard_*.jsonl"))
        if not shards:
            raise SystemExit(f"no prediction shards under {out}")
        predictions = out / "predictions.jsonl"
        command = [
            ctx.python,
            "-m",
            "eval.benchmarks.merge_predictions",
            "--manifest",
            str(manifest_copy),
            "--output",
            str(predictions),
        ]
        for shard in shards:
            command += ["--input", str(shard)]
        env = {**os.environ, **ctx.env}
        _run(command, env)
        _run(
            [
                ctx.python,
                "-m",
                "eval.scoring.streaming",
                "metrics",
                "--predictions",
                str(predictions),
                "--out_json",
                str(out / "metrics.json"),
            ],
            env,
        )
        validate_streaming_predictions(
            predictions, coverage, alias, ctx.model, ctx.adapter, ctx.backbone, groups_raw
        )

    steps.append(
        Step(
            "merge",
            "merge shards, native metrics, validate",
            action=merge_and_validate,
            description=(
                f"python -m eval.benchmarks.merge_predictions --manifest {manifest_copy} "
                f"--output {out / 'predictions.jsonl'} --input <shards>; "
                f"python -m eval.scoring.streaming metrics --predictions {out / 'predictions.jsonl'} "
                f"--out_json {out / 'metrics.json'}; "
                "validate coverage / labels / errors / empty answers -> generation_summary.json"
            ),
        )
    )
    if args.limit:
        return steps

    judge = _judge_spec(ctx, out / "grader_server.log")
    publish = [
        ctx.python,
        "-m",
        "eval.scoring.streaming",
        "summary",
        "--run_id",
        ctx.run_id,
        "--benchmarks",
        benchmark,
        "--results_root",
        str(ctx.work_root / "results"),
        "--judge_b_url",
        judge["url"],
        "--judge_b_model",
        judge["served_model"],
        "--workers",
        str(ctx.judge_cfg["workers"]),
    ]
    steps.append(
        Step(
            "score",
            "Grader B score + score_summary.json",
            command=publish,
            env=_judge_env(judge["url"], judge["served_model"], None),
            judge=judge,
        )
    )
    return steps


# =========================================================================================
# Execution
# =========================================================================================


def _run(command: List[str], env: Dict[str, str], stdout: Any = None, stderr: Any = None) -> None:
    log("$ " + " ".join(shlex.quote(part) for part in command))
    completed = subprocess.run(command, env=env, stdout=stdout, stderr=stderr, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"command failed with exit code {completed.returncode}: {command[:3]}...")


GPU_CHECK = (
    "import sys, torch\n"
    "expected, min_gib = int(sys.argv[1]), float(sys.argv[2])\n"
    "visible = torch.cuda.device_count()\n"
    "if visible != expected:\n"
    "    raise SystemExit(f'expected {expected} visible GPUs, found {visible}')\n"
    "for index in range(visible):\n"
    "    gib = torch.cuda.get_device_properties(index).total_memory / 2**30\n"
    "    if gib < min_gib:\n"
    "        raise SystemExit(f'GPU {index} has only {gib:.1f} GiB; expected an 80GB-class GPU')\n"
)


def _ensure_ffmpeg(python: str, env: Dict[str, str], cache_bin: Path) -> Dict[str, str]:
    """Put an ffmpeg on PATH (imageio-ffmpeg's binary when the system has none)."""
    if shutil.which("ffmpeg", path=env.get("PATH")):
        return env
    probe = subprocess.run(
        [python, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
        env=env, capture_output=True, text=True, check=False,
    )
    if probe.returncode != 0:
        raise SystemExit("ffmpeg is not on PATH and imageio-ffmpeg is unavailable; install ffmpeg")
    cache_bin.mkdir(parents=True, exist_ok=True)
    link = cache_bin / "ffmpeg"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(probe.stdout.strip())
    return {**env, "PATH": f"{cache_bin}:{env.get('PATH', '')}"}


def _run_parallel(step: Step, base_env: Dict[str, str], python: str, min_gib: float) -> None:
    """Run GPU shards side by side; the first failing shard stops the others (like srun --kill-on-bad-exit)."""
    processes = []
    try:
        for item in step.parallel:
            env = {**base_env, **item["env"]}
            cache_root = Path(item["env"].get("XDG_CACHE_HOME", tempfile.gettempdir())).parent
            env = _ensure_ffmpeg(python, env, cache_root / "bin")
            _run([python, "-c", GPU_CHECK, str(item["gpus"]), str(min_gib)], env)
            Path(item["log"]).parent.mkdir(parents=True, exist_ok=True)
            out = open(item["log"] + ".log", "ab")
            err = open(item["log"] + ".err", "ab")
            devices = item["env"].get("CUDA_VISIBLE_DEVICES")
            log("$ " + " ".join(shlex.quote(part) for part in item["command"]) + f"  [CUDA_VISIBLE_DEVICES={devices}]")
            processes.append((subprocess.Popen(item["command"], env=env, stdout=out, stderr=err), out, err, item))
        failed = None
        while processes and failed is None:
            for process, out, err, item in processes:
                code = process.poll()
                if code is not None and code != 0:
                    failed = item
                    break
            if all(process.poll() is not None for process, *_ in processes):
                break
            time.sleep(5)
        if failed is not None:
            for process, *_ in processes:
                if process.poll() is None:
                    process.terminate()
            tail = Path(failed["log"] + ".err")
            if tail.is_file():
                print("\n".join(tail.read_text(errors="replace").splitlines()[-60:]), file=sys.stderr)
            raise SystemExit(f"generation shard failed; see {failed['log']}.err")
    finally:
        for process, out, err, _item in processes:
            process.wait()
            out.close()
            err.close()


def _wait_for_judge(
    url: str, process: Optional[subprocess.Popen], log_path: str, attempts: int = JUDGE_READY_ATTEMPTS
) -> None:
    for _attempt in range(attempts):
        try:
            with urllib.request.urlopen(f"{url}/models", timeout=2):
                return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if process is not None and process.poll() is not None:
            raise SystemExit(f"grader server exited; inspect {log_path}")
        time.sleep(5)
    raise SystemExit(f"grader server did not become ready; inspect {log_path}")


def _free_port(start: int) -> int:
    for port in range(start, start + 500):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise SystemExit(f"no free port in [{start}, {start + 500})")


def _run_judged(step: Step, env: Dict[str, str]) -> None:
    judge = dict(step.judge or {})
    if judge.get("external"):
        _wait_for_judge(judge["url"], None, "the external grader server", attempts=3)
        _run(step.command or [], {**env, **step.env})
        return
    port = _free_port(int(judge["port"]))
    if port != int(judge["port"]):
        url = f"http://127.0.0.1:{port}/v1"
        command = [part.replace(judge["url"], url) for part in step.command or []]
        step_env = {key: value.replace(judge["url"], url) for key, value in step.env.items()}
        judge.update({"port": port, "url": url})
        judge["env"] = {**judge["env"], "JUDGE_PORT": str(port)}
    else:
        command, step_env = list(step.command or []), dict(step.env)
    model_dir = Path(judge["env"]["JUDGE_MODEL_PATH"])
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"grader weights not found: {model_dir}/config.json")
    Path(judge["log"]).parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(judge["log"], "ab")
    log(f"starting grader server ({judge['profile']}) on {judge['url']}, log {judge['log']}")
    server = subprocess.Popen(
        judge["command"],
        env={**env, **judge["env"]},
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_judge(judge["url"], server, judge["log"])
        _run(command, {**env, **step_env})
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
        log_handle.close()


def execute(plan: Plan, min_gib: float) -> None:
    """Run the plan's steps in order."""
    env = {**os.environ, **plan.env}
    python = plan.settings["python"]
    for step in plan.steps:
        log(f"[{step.stage}] {step.name}")
        if step.action is not None:
            step.action()
        elif step.parallel:
            _run_parallel(step, env, python, min_gib)
        elif step.judge is not None:
            _run_judged(step, env)
        elif step.command is not None:
            _run(step.command, {**env, **step.env})
    log(f"done: {plan.protocol} {','.join(plan.benchmarks)} backbone={plan.backbone} run_id={plan.run_id}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--benchmark", required=True, help=f"one of {', '.join(BENCHMARKS)} (campaign benchmarks may be comma-joined)"
    )
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--checkpoint", default="", help="LoRA checkpoint directory; omit for the pretrained model")
    parser.add_argument(
        "--run_id", default="", help="run name (default: <backbone>_pretrained or <backbone>_<ckpt parent>_<ckpt>)"
    )
    parser.add_argument("--dry_run", action="store_true", help="print the resolved plan as JSON and run nothing")
    parser.add_argument("--stage", default="all", choices=("all", "prepare", "generate", "merge", "score", "publish"))
    parser.add_argument("--limit", type=int, default=0, help="smoke test: first N rows, generation and merge only")
    parser.add_argument("--manifest", default="", help="override the configured manifest (single benchmark)")
    parser.add_argument("--work_root", default="", help="output root (default: configs paths.work_root)")
    parser.add_argument("--config_dir", default=str(CONFIG_DIR))
    parser.add_argument("--python", default="", help="interpreter of the evaluation environment (default: $PYTHON)")
    parser.add_argument("--gpu_groups", default="", help="override the backbone's GPU groups, e.g. '0,1;2,3'")
    parser.add_argument("--grader_url", default="", help="score against a running gpt-oss-20b grader endpoint (…/v1)")
    parser.add_argument("--grader_model", default="", help="served model name of --grader_url (default: config)")
    parser.add_argument(
        "--grader_port", type=int, default=0, help="port of the grader server started by the score stage"
    )
    parser.add_argument(
        "--grader_gpus", default="", help="CUDA_VISIBLE_DEVICES of that grader server (default: config)"
    )
    parser.add_argument(
        "--media_path_map", default="", help="campaign only: FROM=TO prefix rewrite for relocated media"
    )
    parser.add_argument("--shard_index", type=int, default=None, help="campaign generate: run only this shard")
    parser.add_argument(
        "--num_shards", type=int, default=0,
        help="campaign shard count of an external generation (with --shard_index, or with --stage merge)",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan.to_json(), indent=2, sort_keys=True))
        return 0
    execute(plan, float(plan.settings["min_gpu_memory_gib"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
