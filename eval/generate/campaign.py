#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline campaign runner: generate (and merge) one model's predictions for the campaign benchmarks.

A campaign table (`multimodal_model_campaign/v1` JSON, written by `python -m eval.run`) lists datasets by name,
kind, manifest path and expected row count:

* `audioq`: single-turn manifests in the harness conversation format (QIVD, OmniStream-Bench single-turn);
* `convqa`: multi-turn conversations generated turn by turn with predicted history (OmniStream-Bench
  multi-turn, `eval.generate.multi_turn`);
* `external`: `omni_streaming_v1` manifests (AudioMC, `eval.generate.external`).

`generate` loads the model once and writes this worker's deterministic round-robin shard of every dataset
(`--num_shards` / `--shard_index`, resumable); `merge` checks complete, error-free coverage with one
generation setting per dataset and writes `<dataset>/predictions.jsonl` plus `generation_summary.json`.
Scoring is `eval.scoring.campaign`. Run as `python -m eval.generate.campaign {generate,merge} ...`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from eval import harness as audioq
from eval.benchmarks.common import iter_jsonl
from eval.generate import external
from eval.generate import multi_turn as convqa
from eval.models import backends as core


logger = logging.getLogger(__name__)
CAMPAIGN_SCHEMA = "multimodal_model_campaign/v1"
PREDICTION_SCHEMA = "multimodal_model_campaign_prediction/v1"
SUPPORTED_KINDS = {"audioq", "convqa", "external"}


def load_campaign(path: Path) -> dict[str, Any]:
    """Load an environment-expanded campaign JSON and validate its dataset table."""

    text = os.path.expandvars(path.read_text(encoding="utf-8"))
    if "${" in text:
        unresolved = sorted(
            {part.split("}", 1)[0] for part in text.split("${")[1:]}
        )
        raise ValueError(f"unresolved campaign variables in {path}: {unresolved}")
    campaign = json.loads(text)
    if campaign.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(
            f"{path}: expected schema {CAMPAIGN_SCHEMA!r}, got {campaign.get('schema')!r}"
        )
    datasets = campaign.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"{path}: datasets must be a non-empty list")
    names: set[str] = set()
    for dataset in datasets:
        if not isinstance(dataset, dict):
            raise ValueError(f"{path}: every dataset entry must be an object")
        name = str(dataset.get("name") or "")
        kind = str(dataset.get("kind") or "")
        if not name or name in names:
            raise ValueError(f"{path}: dataset names must be non-empty and unique")
        if kind not in SUPPORTED_KINDS:
            raise ValueError(f"{path}: dataset {name!r} has unsupported kind {kind!r}")
        if not dataset.get("path"):
            raise ValueError(f"{path}: dataset {name!r} has no path")
        expected = int(dataset.get("expected_rows", 0))
        if expected <= 0:
            raise ValueError(f"{path}: dataset {name!r} expected_rows must be positive")
        names.add(name)
    return campaign


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_artifacts(base_model: str, adapter: str) -> dict[str, Any]:
    """Record compact hashes for the model configuration and PEFT adapter."""

    artifacts: dict[str, Any] = {}
    if base_model:
        config = Path(base_model) / "config.json"
        if config.is_file():
            artifacts["base_model_config"] = {
                "path": str(config),
                "bytes": config.stat().st_size,
                "sha256": _sha256(config),
            }
    if adapter:
        adapter_dir = Path(adapter)
        files = []
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            path = adapter_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"missing adapter artifact: {path}")
            files.append(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
        artifacts["adapter_files"] = files
    return artifacts


def _generation_config(backend: Any, include_video_audio: bool) -> dict[str, Any] | None:
    config = getattr(backend, "generation_config", None)
    if not isinstance(config, dict):
        return None
    return {**config, "include_video_audio": include_video_audio}


def _audioq_prediction(
    backend: Any, sample: dict[str, Any], include_video_audio: bool
) -> dict[str, Any]:
    conversation = audioq.build_inference_conversation(sample)
    prediction = backend.generate(conversation, include_video_audio)
    answer = audioq._extract_answer_for_judge(prediction)
    row: dict[str, Any] = {
        "family": audioq.get_family(sample),
        "question": (
            sample.get("question_text")
            or sample.get("qivd_question")
            or audioq.get_question_text(sample)
        ),
        "ref": audioq.get_reference_answer(sample),
        "pred": prediction,
        "answer": answer,
        "video_uid": sample.get("video_uid"),
        "t": sample.get("t"),
    }
    if generation := _generation_config(backend, include_video_audio):
        row["generation_config"] = generation
    return row


def _convqa_failure(backend: Any, sample: dict[str, Any]) -> dict[str, Any]:
    turns = convqa._assistant_turns(sample)
    return {
        "conversation_id": sample.get("conversation_id"),
        "video_uid": sample.get("video_uid"),
        "source": sample.get("source"),
        "required_modality": sample.get("required_modality"),
        "history_mode": "predicted",
        "model": backend.name,
        "questions": [convqa._question_text(sample, turn) for turn in range(turns)],
        "references": [
            str(sample["messages"][2 * turn + 2].get("content") or "").strip()
            for turn in range(turns)
        ],
        "answers": [""] * turns,
        "gen_error": True,
    }


def generate_row(
    backend: Any,
    dataset: dict[str, Any],
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Generate one native prediction row for a configured dataset kind."""

    kind = str(dataset["kind"])
    include_video_audio = bool(dataset.get("include_video_audio", True))
    if kind == "audioq":
        return _audioq_prediction(backend, sample, include_video_audio)
    if kind == "convqa":
        row = convqa.run_sample(
            backend,
            sample,
            str(dataset.get("history_mode", "predicted")),
            include_video_audio,
        )
        if generation := _generation_config(backend, include_video_audio):
            row["generation_config"] = generation
        return row
    media_cache_value = dataset.get("media_cache")
    media_cache = Path(str(media_cache_value)) if media_cache_value else None
    return external.run_sample(
        backend,
        sample,
        str(dataset.get("history_mode", "predicted")),
        include_video_audio,
        media_cache,
    )


def failure_row(
    backend: Any,
    dataset: dict[str, Any],
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Build a denominator-preserving failure row for one dataset kind."""

    kind = str(dataset["kind"])
    if kind == "audioq":
        return {
            "family": audioq.get_family(sample),
            "question": (
                sample.get("question_text")
                or sample.get("qivd_question")
                or audioq.get_question_text(sample)
            ),
            "ref": audioq.get_reference_answer(sample),
            "pred": "",
            "answer": "",
            "video_uid": sample.get("video_uid"),
            "t": sample.get("t"),
            "gen_error": True,
        }
    if kind == "convqa":
        return _convqa_failure(backend, sample)
    return external._failure_prediction(
        backend, sample, str(dataset.get("history_mode", "predicted"))
    )


def _load_completed(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    completed: dict[int, dict[str, Any]] = {}
    for line_number, row in enumerate(iter_jsonl(path), start=1):
        index = int(row.get("campaign_index", -1))
        if index < 0 or index in completed:
            raise ValueError(f"{path}:{line_number} has an invalid campaign_index")
        completed[index] = row
    return completed


def _drop_failures(path: Path, retry_failure_regex: str = "") -> int:
    """Remove retryable failure rows while retaining successful/reserved rows.

    An empty pattern retries every failure (`--retry_failures`). A pattern allows
    staged recovery, e.g. retrying only rows whose error matches an OOM message.
    """

    if not path.exists():
        return 0
    rows = list(iter_jsonl(path))
    retry_pattern = re.compile(retry_failure_regex) if retry_failure_regex else None
    kept = [
        row
        for row in rows
        if not row.get("gen_error")
        or (
            retry_pattern is not None
            and not retry_pattern.search(str(row.get("error") or ""))
        )
    ]
    removed = len(rows) - len(kept)
    if removed:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    return removed


def _selected_datasets(
    campaign: dict[str, Any], only: set[str]
) -> list[dict[str, Any]]:
    datasets = list(campaign["datasets"])
    if not only:
        return datasets
    selected = [dataset for dataset in datasets if dataset["name"] in only]
    missing = sorted(only - {str(dataset["name"]) for dataset in selected})
    if missing:
        raise ValueError(f"unknown campaign datasets: {missing}")
    return selected


def generate_campaign(args: argparse.Namespace) -> None:
    """Generate this worker's shard for every selected dataset."""

    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    campaign = load_campaign(args.campaign)
    datasets = _selected_datasets(campaign, set(args.only))
    media_maps = core.parse_media_path_maps(getattr(args, "media_path_map", []))
    work: list[tuple[dict[str, Any], list[dict[str, Any]], Path, set[int]]] = []
    for dataset in datasets:
        source = Path(str(dataset["path"]))
        rows = _read_rows(source)
        if media_maps:
            rows = [core.rewrite_sample_media(row, media_maps) for row in rows]
        if args.limit:
            rows = rows[: args.limit]
        elif len(rows) != int(dataset["expected_rows"]):
            raise ValueError(
                f"{dataset['name']} row count {len(rows)} != expected {dataset['expected_rows']}"
            )
        output = args.out_root / str(dataset["name"]) / f"predictions_shard_{args.shard_index:03d}.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.retry_failures:
            removed = _drop_failures(
                output, getattr(args, "retry_failure_regex", "")
            )
            if removed:
                logger.info("removed %d failed rows from %s", removed, output)
        completed = set(_load_completed(output)) if args.resume else set()
        pending = [
            (index, row)
            for index, row in enumerate(rows)
            if index % args.num_shards == args.shard_index and index not in completed
        ]
        work.append((dataset, pending, output, completed))

    if args.dry_run:
        for dataset, pending, output, completed in work:
            logger.info(
                "dry_run dataset=%s pending=%d complete=%d output=%s",
                dataset["name"],
                len(pending),
                len(completed),
                output,
            )
        return
    if not any(pending for _dataset, pending, _output, _completed in work):
        logger.info("all selected campaign shards are already complete")
        return

    backend = core.load_backend(args)
    try:
        for dataset, pending, output, _completed in work:
            failed = 0
            mode = "a" if args.resume and output.exists() else "w"
            writer = output.open(mode, encoding="utf-8")
            try:
                for completed_count, (index, sample) in enumerate(pending, start=1):
                    # The Nemotron client records per-turn traces (raw completion, token counts, frames);
                    # they are stored with the row and never read by the scorers.
                    pop_traces = getattr(backend, "pop_reasoning_traces", None)
                    if callable(pop_traces):
                        pop_traces()
                    try:
                        row = generate_row(backend, dataset, sample)
                    except Exception as error:
                        failed += 1
                        logger.exception(
                            "generation failed dataset=%s index=%d", dataset["name"], index
                        )
                        row = failure_row(backend, dataset, sample)
                        row["error"] = f"{type(error).__name__}: {error}"
                    if callable(pop_traces):
                        reasoning_traces = pop_traces()
                        if reasoning_traces:
                            row["reasoning_traces"] = reasoning_traces
                    row.update(
                        {
                            "campaign_schema": PREDICTION_SCHEMA,
                            "campaign_benchmark": dataset["name"],
                            "campaign_index": index,
                            "model": backend.name,
                        }
                    )
                    writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    writer.flush()
                    if completed_count % 10 == 0:
                        logger.info(
                            "dataset=%s generated=%d/%d failures=%d",
                            dataset["name"],
                            completed_count,
                            len(pending),
                            failed,
                        )
                    if completed_count >= 20 and failed / completed_count >= 0.5:
                        raise RuntimeError(
                            f"{dataset['name']} failed on {failed}/{completed_count} rows"
                        )
            finally:
                writer.close()
            logger.info(
                "completed dataset=%s rows=%d failures=%d",
                dataset["name"],
                len(pending),
                failed,
            )
    finally:
        core.free_backend(backend)


def _write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def merge_campaign(args: argparse.Namespace) -> None:
    """Merge all deterministic shards and require complete, error-free coverage."""

    campaign = load_campaign(args.campaign)
    summaries: dict[str, Any] = {}
    for dataset in _selected_datasets(campaign, set(args.only)):
        source = Path(str(dataset["path"]))
        source_rows = _read_rows(source)
        expected = min(len(source_rows), args.limit) if args.limit else int(dataset["expected_rows"])
        if not args.limit and len(source_rows) != expected:
            raise ValueError(
                f"{dataset['name']} row count {len(source_rows)} != expected {expected}"
            )
        predictions: dict[int, dict[str, Any]] = {}
        for shard_index in range(args.num_shards):
            shard = args.out_root / str(dataset["name"]) / f"predictions_shard_{shard_index:03d}.jsonl"
            if not shard.is_file():
                raise FileNotFoundError(f"missing campaign shard: {shard}")
            for row in iter_jsonl(shard):
                index = int(row.get("campaign_index", -1))
                if index in predictions:
                    raise ValueError(f"duplicate {dataset['name']} campaign_index={index}")
                predictions[index] = row
        missing = sorted(set(range(expected)) - set(predictions))
        unexpected = sorted(set(predictions) - set(range(expected)))
        failures = [index for index, row in predictions.items() if row.get("gen_error")]
        models = {row.get("model") for row in predictions.values()}
        if missing or unexpected or failures or models != {args.model_alias}:
            raise ValueError(
                f"invalid {dataset['name']} coverage: missing={missing[:5]} "
                f"unexpected={unexpected[:5]} failures={failures[:5]} models={models}"
            )
        ordered = [predictions[index] for index in range(expected)]
        generation_configs = {
            json.dumps(row["generation_config"], sort_keys=True)
            for row in ordered
            if isinstance(row.get("generation_config"), dict)
        }
        if len(generation_configs) > 1:
            raise ValueError(
                f"inconsistent generation settings in {dataset['name']}: "
                f"{sorted(generation_configs)}"
            )
        if getattr(args, "model_registry_name", "") and not generation_configs:
            raise ValueError(f"{dataset['name']} predictions have no generation_config")
        output = args.out_root / str(dataset["name"]) / "predictions.jsonl"
        _write_jsonl_atomic(output, ordered)
        summaries[str(dataset["name"])] = {
            "kind": dataset["kind"],
            "source": str(source),
            "source_sha256": _sha256(source),
            "expected_rows": expected,
            "prediction_rows": len(ordered),
            "predictions": str(output),
            "generation_config": (
                json.loads(next(iter(generation_configs))) if generation_configs else None
            ),
        }
    base_model = getattr(args, "base_model", "")
    adapter = getattr(args, "adapter", "")
    summary = {
        "schema": CAMPAIGN_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "canonical_complete": not bool(args.limit),
        "limit": args.limit,
        "model": args.model_alias,
        "model_registry_name": getattr(args, "model_registry_name", ""),
        "base_model": base_model,
        "adapter": adapter,
        "model_artifacts": _model_artifacts(base_model, adapter),
        "campaign_config": str(args.campaign),
        "campaign_config_sha256": _sha256(args.campaign),
        "num_shards": args.num_shards,
        "datasets": summaries,
    }
    (args.out_root / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logger.info("merged campaign for %s into %s", args.model_alias, args.out_root)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--campaign", type=Path, required=True)
    generate.add_argument("--out_root", type=Path, required=True)
    generate.add_argument("--num_shards", type=int, required=True)
    generate.add_argument("--shard_index", type=int, required=True)
    generate.add_argument("--only", action="append", default=[])
    generate.add_argument("--limit", type=int, default=0)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--retry_failures", action="store_true")
    generate.add_argument(
        "--retry_failure_regex",
        default="",
        help="retry only gen_error rows whose error text matches this regex",
    )
    generate.add_argument("--dry_run", action="store_true")
    core.add_backend_arguments(generate)

    merge = subparsers.add_parser("merge")
    merge.add_argument("--campaign", type=Path, required=True)
    merge.add_argument("--out_root", type=Path, required=True)
    merge.add_argument("--model_alias", required=True)
    merge.add_argument("--model_registry_name", default="")
    merge.add_argument("--base_model", default="")
    merge.add_argument("--adapter", default="")
    merge.add_argument("--num_shards", type=int, required=True)
    merge.add_argument("--only", action="append", default=[])
    merge.add_argument("--limit", type=int, default=0)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args()
    if args.command == "generate":
        generate_campaign(args)
    else:
        merge_campaign(args)


if __name__ == "__main__":
    main()
