#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Prepare, submit, resume and promotion-check the Qwen3-Omni GRPO pipeline (one Slurm job chain per cycle).

Stages per cycle (scripts in rl/slurm/): `run_prepare.sbatch` (prompt partitions, once), `run_rollout_judge.sbatch`
(rollouts on one node, gpt-oss-20b judge replicas on the other), `run_policy_update.sbatch` (GRPO update).
Usually started through `python -m rl.run --config configs/rl/grpo_qwen3_omni.yaml --cycle N`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from omnistream.paths import setting
from rl.prompts.build_manifests import build_manifests
from rl.rewards.judge import judge_identity
from rl.runtime import atomic_write_json, load_yaml, policy_identity, reference_mode, sha256_file

logger = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = Path(setting("OMNISTREAM_REPO"))  # repository root, exported to the Slurm stages as GRPO_CODE_DIR


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prepare_prompts(config: Mapping[str, Any], *, rebuild: bool = False) -> dict[str, Any]:
    data = config["data"]
    input_jsonl = Path(data["input_jsonl"])
    prompt_dir = Path(data["output_root"]) / "prompts"
    manifest_path = prompt_dir / "manifest.json"
    if manifest_path.exists() and not rebuild:
        manifest = json.loads(manifest_path.read_text())
        expected_hash = sha256_file(input_jsonl)
        expected = (
            manifest.get("input_sha256") == expected_hash
            and int(manifest.get("cycles", -1)) == int(data.get("cycles", 3))
            and float(manifest.get("validation_fraction_requested", -1))
            == float(data.get("validation_fraction", 0.05))
            and bool(manifest.get("require_nonempty_question", False))
            == bool(data.get("require_nonempty_question", False))
            and (prompt_dir / "validation.jsonl").is_file()
            and all(
                (prompt_dir / f"train_cycle_{cycle}.jsonl").is_file()
                for cycle in range(1, int(data.get("cycles", 3)) + 1)
            )
        )
        if not expected:
            raise ValueError(
                f"existing prompt manifest does not match current input/config: {manifest_path}; "
                "pass --rebuild-prompts to replace it"
            )
        logger.info("reusing validated prompt manifest %s", manifest_path)
        return manifest
    return build_manifests(
        input_jsonl,
        prompt_dir,
        validation_fraction=float(data.get("validation_fraction", 0.05)),
        cycles=int(data.get("cycles", 3)),
        seed=int(config.get("seed", 1337)),
        media_root=Path(data.get("media_root") or input_jsonl.parent),
        require_media_exists=bool(data.get("require_media_exists", True)),
        default_sample_type=data.get("default_sample_type"),
        infer_missing_video_uid=bool(data.get("infer_missing_video_uid", False)),
        require_nonempty_question=bool(data.get("require_nonempty_question", False)),
    )


def _require_path(path: str | Path, label: str, *, directory: bool) -> Path:
    resolved = Path(path).resolve()
    exists = resolved.is_dir() if directory else resolved.is_file()
    if not exists:
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"{label} {kind} is unavailable inside this Slurm job: {resolved}")
    return resolved


def _validate_prerequisite(config: Mapping[str, Any]) -> dict[str, Any] | None:
    prerequisite = (config.get("prerequisites") or {}).get(
        "promoted_checkpoint_record"
    )
    if not prerequisite:
        return None
    prerequisite_path = _require_path(
        prerequisite, "earlier-model promotion record", directory=False
    )
    prerequisite_record = json.loads(prerequisite_path.read_text())
    if not prerequisite_record.get("promoted"):
        raise ValueError(
            f"required earlier-model promotion has not passed: {prerequisite_path}"
        )
    promoted_checkpoint_value = str(
        prerequisite_record.get("selected_checkpoint") or ""
    )
    if not promoted_checkpoint_value or not Path(promoted_checkpoint_value).exists():
        raise FileNotFoundError(
            f"promoted earlier-model checkpoint is missing: {promoted_checkpoint_value}"
        )
    return prerequisite_record


def prepare_runtime(
    config: Mapping[str, Any], *, rebuild: bool = False
) -> dict[str, Any]:
    """Run the input checks and prompt construction on a compute node (shared storage must be visible)."""

    data = config["data"]
    model = config["model"]
    _require_path(data["input_jsonl"], "training dataset", directory=False)
    _require_path(model["base_path"], "base model", directory=True)
    if reference_mode(config) == "adapter":
        _require_path(model["sft_checkpoint"], "SFT checkpoint", directory=True)
    output_root = Path(data["output_root"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    judge_path = Path(config["judge"]["model_path"])
    if not judge_path.is_dir():
        raise FileNotFoundError(f"judge model directory is unavailable: {judge_path}")
    prerequisite = _validate_prerequisite(config)
    prompt_manifest = prepare_prompts(config, rebuild=rebuild)
    result = {
        "schema": "batch_grpo_runtime_preflight_v1",
        "created_at": _utc_now(),
        "code_dir": str(REPO_DIR),
        "prompt_manifest": prompt_manifest,
        "initial_policy_identity": policy_identity(config, "__INITIAL__"),
        "judge_identity": judge_identity(config),
        "prerequisite": prerequisite,
    }
    atomic_write_json(output_root / "preflight.json", result)
    return result


def _export_arg(values: Mapping[str, Any]) -> str:
    for key, value in values.items():
        if "," in str(value):
            raise ValueError(f"Slurm export value for {key} contains a comma")
    return "ALL," + ",".join(f"{key}={value}" for key, value in values.items())


def _submit(command: Sequence[str], dry_run: bool) -> str:
    logger.info("%s", " ".join(command))
    if dry_run:
        return f"DRYRUN-{abs(hash(tuple(command))) % 100000}"
    output = subprocess.check_output(command, text=True).strip()
    return output.split(";", 1)[0]


def _sbatch_base(
    config: Mapping[str, Any],
    *,
    name: str,
    nodes: int,
    time_limit: str,
    gpus_per_node: int | None = 8,
) -> list[str]:
    slurm = config["slurm"]
    command = [
        "sbatch",
        "--parsable",
        "--job-name",
        name,
        "--nodes",
        str(nodes),
        "--time",
        time_limit,
    ]
    # Account / partition / QOS: the config's slurm block when set, else SLURM_ACCOUNT / SLURM_PARTITION / SLURM_QOS
    # from the environment; unset means the cluster default.
    for flag, key in (("--account", "account"), ("--partition", "partition"), ("--qos", "qos")):
        value = slurm.get(key) or os.environ.get(f"SLURM_{key.upper()}")
        if value:
            command += [flag, str(value)]
    if gpus_per_node is not None:
        command += ["--gpus-per-node", str(gpus_per_node)]
    if slurm.get("no_requeue"):
        command += ["--no-requeue"]
    return command


def submit_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config.resolve()
    config = load_yaml(config_path)
    data = config["data"]
    distributed = config["distributed"]
    slurm = config["slurm"]
    output_root = Path(data["output_root"])
    run_root = output_root if args.mode == "full" else output_root / args.mode
    local_state_root = PACKAGE_DIR / "state" / str(config["name"])
    local_log_root = PACKAGE_DIR / "slurm_logs" / str(config["name"])
    local_state_root.mkdir(parents=True, exist_ok=True)
    local_log_root.mkdir(parents=True, exist_ok=True)

    rollout_cfg = config["rollout"]
    if args.mode == "smoke":
        cycle_count, max_steps = 1, 1
        limit = int(rollout_cfg.get("smoke_prompts", 8))
        candidates = int(rollout_cfg.get("smoke_candidates", 2))
        verify_preupdate = verify_reload = 1
    elif args.mode == "pilot":
        cycle_count, max_steps = 1, 0
        limit = int(rollout_cfg.get("pilot_prompts", 256))
        candidates = int(rollout_cfg.get("pilot_candidates", 4))
        verify_preupdate = verify_reload = 1
    else:
        cycle_count = args.cycles or int(data.get("cycles", 3))
        limit, candidates, max_steps = 0, int(config["rollout"]["candidates"]), 0
        verify_preupdate = verify_reload = 0
    if cycle_count > int(data.get("cycles", 3)):
        raise ValueError("requested cycles exceed the prepared prompt partitions")

    submission = {
        "schema": "batch_grpo_submission_v1",
        "created_at": _utc_now(),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "mode": args.mode,
        "output_root": str(output_root),
        "prompt_manifest": "created_and_validated_inside_prepare_job",
        "prepare_job_id": None,
        "judge_identity": "resolved_at_runtime",
        "cycles": [],
    }
    # All model/data identity checks deliberately happen inside the prepare srun because shared storage
    # may not be mounted on the submission host.
    state_path = local_state_root / "pipeline_state.json"
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        history = list(previous.get("submission_history") or [])
    else:
        history = []
    history.append(submission)
    state = {"schema": "batch_grpo_pipeline_state_v1", "submission_history": history}
    atomic_write_json(state_path, state)

    prepare_exports = {
        "GRPO_CODE_DIR": str(REPO_DIR),
        "GRPO_CONFIG": str(config_path),
        "GRPO_PYTHON": args.python,
        "GRPO_REBUILD_PROMPTS": int(args.rebuild_prompts),
    }
    prepare_command = _sbatch_base(
        config,
        name=f"grpo-{config['name']}-{args.mode}-prep",
        nodes=1,
        time_limit=str(slurm.get("prepare_time", "01:00:00")),
        gpus_per_node=int(slurm.get("prepare_gpus_per_node", 2)),
    ) + [
        "--output",
        str(local_log_root / f"{args.mode}-prepare-%j.log"),
        "--export",
        _export_arg(prepare_exports),
        str(PACKAGE_DIR / "slurm" / "run_prepare.sbatch"),
    ]
    prepare_job = _submit(prepare_command, args.dry_run)
    submission["prepare_job_id"] = prepare_job
    atomic_write_json(state_path, state)

    previous_update_job: str | None = prepare_job
    initial_policy = "__INITIAL__"
    for cycle in range(1, cycle_count + 1):
        cycle_dir = run_root / f"cycle_{cycle}"
        prompt_file = output_root / "prompts" / f"train_cycle_{cycle}.jsonl"
        policy_checkpoint = (
            initial_policy
            if cycle == 1
            else str(run_root / f"cycle_{cycle - 1}" / "update" / "adapter")
        )
        identity: dict[str, Any] | str = "resolved_and_recorded_inside_rollout_job"
        cycle_record = {
            "cycle": cycle,
            "cycle_dir": str(cycle_dir),
            "prompt_file": str(prompt_file),
            "policy_checkpoint": policy_checkpoint,
            "policy_identity": identity,
            "rollout_dependency": previous_update_job,
            "rollout_judge_job_id": None,
            "update_dependency": None,
            "update_job_id": None,
            "evaluation_dependency": None,
            "evaluation_job_id": None,
        }
        submission["cycles"].append(cycle_record)
        atomic_write_json(state_path, state)
        common_exports = {
            "GRPO_CODE_DIR": str(REPO_DIR),
            "GRPO_CONFIG": str(config_path),
            "GRPO_PROMPTS": str(prompt_file),
            "GRPO_CYCLE_DIR": str(cycle_dir),
            "GRPO_POLICY_CHECKPOINT": policy_checkpoint,
            "GRPO_ROLLOUT_WORKERS": int(distributed["rollout_workers"]),
            "GRPO_ROLLOUT_GPUS": int(distributed["rollout_gpus_per_worker"]),
            "GRPO_JUDGE_REPLICAS": int(distributed["judge_replicas"]),
            "GRPO_CANDIDATES": candidates,
            "GRPO_LIMIT": limit,
            "GRPO_PYTHON": args.python,
        }
        rollout_command = _sbatch_base(
            config,
            name=f"grpo-{config['name']}-c{cycle}-rj",
            nodes=2,
            time_limit=str(slurm["rollout_time"]),
        )
        rollout_command += [
            "--output",
            str(local_log_root / f"{args.mode}-cycle-{cycle}-rollout-judge-%j.log"),
        ]
        if previous_update_job:
            rollout_command += ["--dependency", f"afterok:{previous_update_job}"]
        rollout_command += [
            "--export",
            _export_arg(common_exports),
            str(PACKAGE_DIR / "slurm" / "run_rollout_judge.sbatch"),
        ]
        rollout_job = _submit(rollout_command, args.dry_run)
        cycle_record["rollout_judge_job_id"] = rollout_job
        cycle_record["update_dependency"] = rollout_job
        atomic_write_json(state_path, state)

        update_exports = {
            **common_exports,
            "GRPO_UPDATE_NODES": int(distributed["update_nodes"]),
            "GRPO_GPUS_PER_NODE": int(distributed["gpus_per_node"]),
            "GRPO_MAX_STEPS": max_steps,
            "GRPO_VERIFY_PREUPDATE": verify_preupdate,
            "GRPO_VERIFY_RELOAD": verify_reload,
        }
        update_command = _sbatch_base(
            config,
            name=f"grpo-{config['name']}-c{cycle}-up",
            nodes=int(distributed["update_nodes"]),
            time_limit=str(slurm["update_time"]),
        ) + [
            "--output",
            str(local_log_root / f"{args.mode}-cycle-{cycle}-update-%j.log"),
            "--dependency",
            f"afterok:{rollout_job}",
            "--export",
            _export_arg(update_exports),
            str(PACKAGE_DIR / "slurm" / "run_policy_update.sbatch"),
        ]
        update_job = _submit(update_command, args.dry_run)
        cycle_record["update_job_id"] = update_job
        cycle_record["evaluation_dependency"] = update_job
        atomic_write_json(state_path, state)

        evaluation_job: str | None = None
        evaluation_script = (config.get("evaluation") or {}).get("sbatch_script")
        if evaluation_script:
            evaluation_exports = {
                **common_exports,
                "GRPO_ADAPTER": str(cycle_dir / "update" / "adapter"),
                "GRPO_EVAL_OUTPUT": str(cycle_dir / "eval"),
            }
            evaluation_command = _sbatch_base(
                config,
                name=f"grpo-{config['name']}-c{cycle}-eval",
                nodes=int((config.get("evaluation") or {}).get("nodes", 1)),
                time_limit=str((config.get("evaluation") or {}).get("time", "08:00:00")),
            ) + [
                "--output",
                str(local_log_root / f"{args.mode}-cycle-{cycle}-evaluation-%j.log"),
                "--dependency",
                f"afterok:{update_job}",
                "--export",
                _export_arg(evaluation_exports),
                str(evaluation_script),
            ]
            evaluation_job = _submit(evaluation_command, args.dry_run)
            cycle_record["evaluation_job_id"] = evaluation_job
            atomic_write_json(state_path, state)
        previous_update_job = update_job
    return submission


def _accuracy(value: Any) -> float:
    number = float(value)
    return number / 100.0 if number > 1.0 else number


def evaluate_promotion(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    """Evaluate all checkpoint-promotion gates with identical provenance required."""

    required = {
        "qivd_accuracy",
        "convqa_accuracy",
        "omniinteract_streaming_score",
        "false_positive_count",
        "false_negative_count",
        "provenance",
    }
    missing = required - baseline.keys() | (required - candidate.keys())
    if missing:
        raise ValueError(f"promotion metrics missing fields: {sorted(missing)}")
    provenance_match = candidate["provenance"] == baseline["provenance"]
    base_qivd = _accuracy(baseline["qivd_accuracy"])
    base_convqa = _accuracy(baseline["convqa_accuracy"])
    cand_qivd = _accuracy(candidate["qivd_accuracy"])
    cand_convqa = _accuracy(candidate["convqa_accuracy"])
    base_mean = (base_qivd + base_convqa) / 2
    candidate_mean = (cand_qivd + cand_convqa) / 2
    tolerance = 1e-12
    checks = {
        "identical_provenance": provenance_match,
        "mean_qa_improves_1pp": candidate_mean - base_mean >= 0.01 - tolerance,
        "qivd_regression_within_0_5pp": cand_qivd >= base_qivd - 0.005 - tolerance,
        "convqa_regression_within_0_5pp": cand_convqa >= base_convqa - 0.005 - tolerance,
        "omniinteract_retains_99pct": float(candidate["omniinteract_streaming_score"])
        >= 0.99 * float(baseline["omniinteract_streaming_score"]),
        "false_positives_within_5pct": float(candidate["false_positive_count"])
        <= 1.05 * float(baseline["false_positive_count"]),
        "false_negatives_within_5pct": float(candidate["false_negative_count"])
        <= 1.05 * float(baseline["false_negative_count"]),
    }
    return {
        "passes": all(checks.values()),
        "checks": checks,
        "baseline_mean_qa": base_mean,
        "candidate_mean_qa": candidate_mean,
        "mean_qa_delta": candidate_mean - base_mean,
    }


def promote(args: argparse.Namespace) -> dict[str, Any]:
    config = load_yaml(args.config)
    baseline_path = args.baseline_metrics
    if baseline_path is None:
        configured = (config.get("promotion") or {}).get("baseline_metrics")
        if not configured:
            raise ValueError("provide --baseline-metrics or set promotion.baseline_metrics")
        baseline_path = Path(configured)
    baseline = json.loads(baseline_path.read_text())
    output_root = Path(config["data"]["output_root"])
    candidate_paths = args.candidate_metrics or sorted(
        output_root.glob("cycle_*/eval/metrics.json")
    )
    if not candidate_paths:
        raise ValueError("no candidate metrics found")
    reports = []
    for path in candidate_paths:
        metrics = json.loads(path.read_text())
        report = evaluate_promotion(baseline, metrics)
        cycle_dir = path.parent.parent
        checkpoint = Path(metrics.get("checkpoint") or cycle_dir / "update" / "adapter")
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        reports.append(
            {
                "metrics_path": str(path.resolve()),
                "checkpoint": str(checkpoint.resolve()),
                **report,
            }
        )
    passing = [report for report in reports if report["passes"]]
    if not passing:
        result = {
            "schema": "batch_grpo_promotion_v1",
            "promoted": False,
            "baseline_metrics": str(baseline_path.resolve()),
            "candidates": reports,
        }
        atomic_write_json(output_root / "promotion.json", result)
        raise RuntimeError("no GRPO cycle passes every promotion gate")
    best = max(
        passing,
        key=lambda report: (report["candidate_mean_qa"], report["mean_qa_delta"]),
    )
    result = {
        "schema": "batch_grpo_promotion_v1",
        "promoted": True,
        "selected_checkpoint": best["checkpoint"],
        "baseline_metrics": str(baseline_path.resolve()),
        "selected": best,
        "candidates": reports,
        "created_at": _utc_now(),
    }
    atomic_write_json(output_root / "promotion.json", result)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--config", type=Path, required=True)
    prepare_parser.add_argument("--rebuild-prompts", action="store_true")

    submit_parser = subparsers.add_parser("submit")
    submit_parser.add_argument("--config", type=Path, required=True)
    submit_parser.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    submit_parser.add_argument("--cycles", type=int)
    submit_parser.add_argument("--python", default=setting("PYTHON"))
    submit_parser.add_argument("--rebuild-prompts", action="store_true")
    submit_parser.add_argument("--dry-run", action="store_true")

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument("--config", type=Path, required=True)
    promote_parser.add_argument("--baseline-metrics", type=Path)
    promote_parser.add_argument("--candidate-metrics", type=Path, action="append")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    if args.command == "prepare":
        result = prepare_runtime(load_yaml(args.config), rebuild=args.rebuild_prompts)
    elif args.command == "submit":
        result = submit_pipeline(args)
    else:
        result = promote(args)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
