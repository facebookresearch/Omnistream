#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Sample Nemotron-Omni student rollouts through vLLM (old-policy token log-probs) for cross-tokenizer OPD.

Counterpart of `rl/gemma4/rollouts.py` for a Nemotron-3-Nano-Omni student
(`model.family: nemotron_omni`): same CLI shape, shard/resume logic and record fields
(`completion_token_ids`, `old_token_logprobs`, `policy_fingerprint`, `rollout_fingerprint`, ...).
Differences: the policy is served by vLLM servers that are already running (one TP1 server per GPU,
`eval/models/serve_nemotron.sh`, URLs in `NEMOTRON_VLLM_URLS`) from a merged copy of the
policy adapter (`--served-weights`, whose `MERGED_FROM` must name the policy adapter), and requests are
the evaluation's instruct requests (`nemotron.student.build_eval_messages`) with pure sampling,
`n = candidates`, a per-prompt seed, `logprobs` and `return_token_ids`.

Each record's `student_media` keeps the frame count / audio mode the eval rule chose plus the length
and sha256 of vLLM's prompt token ids; `rl/nemotron/train.py` re-encodes the prompt with the HF
trainer path and checks both. Prompts longer than `student.max_sequence_length - max_new_tokens`
are excluded (terminal), like the SFT trainer's length filter.

Usage (inside a job whose vLLM servers are up):
    NEMOTRON_VLLM_URLS=http://127.0.0.1:40000/v1,... python rl/nemotron/rollouts.py --config CFG \
        --prompts P.jsonl --output CYCLE/rollouts/shard-00000.jsonl --done CYCLE/rollouts/shard-00000.done.json \
        --policy-checkpoint __INITIAL__ --served-weights MERGED_DIR --candidates 2 --shard-index 0 --num-shards 1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rl.nemotron.student import (
    FAMILY,
    build_eval_messages,
    import_trainer,
    prompt_ids_sha256,
    resolve_student_policy,
    sampling_body,
    student_context_identity,
    student_policy_identity,
)
from rl.rollouts import ROLLOUT_SCHEMA, _prompt_seed, _select_prompts, load_completed_candidates, load_excluded_prompts
from rl.runtime import (
    InvalidPromptError,
    append_jsonl,
    atomic_write_json,
    load_yaml,
    record_fingerprint,
    repair_incomplete_jsonl_tail,
    sha256_file,
)

logger = logging.getLogger(__name__)


class VLLMPool:
    """Round-robin chat-completions client over the job's vLLM servers with fail-over and retries.

    Example:
        pool = VLLMPool(["http://127.0.0.1:40000/v1"], model="nemotron3_nano_omni")
        response = pool.chat(body, key=7)
    """

    def __init__(self, urls: list[str], model: str, timeout: float = 3600.0, retries: int = 5) -> None:
        if not urls:
            raise ValueError("no vLLM URLs (NEMOTRON_VLLM_URLS)")
        self.urls = [u.rstrip("/") for u in urls]
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, body: dict[str, Any], key: int) -> dict[str, Any]:
        """POST /chat/completions; HTTP 400 is terminal (InvalidPromptError), 5xx / network retried."""

        attempt = 0
        while True:
            url = self.urls[(key + attempt) % len(self.urls)]
            request = urllib.request.Request(
                url + "/chat/completions", data=json.dumps({"model": self.model, **body}).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:1000]
                if error.code == 400:
                    raise InvalidPromptError(f"vLLM rejected the request: {detail}") from error
                if attempt >= self.retries:
                    raise RuntimeError(f"vLLM HTTP {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt >= self.retries:
                    raise
                logger.warning("vLLM request failed (%s); retrying", error)
            attempt += 1
            time.sleep(min(60, 5 * attempt))


def parse_choices(response: dict[str, Any], candidates: int, stop_ids: set[int]) -> list[dict[str, Any]]:
    """Per-candidate token ids, sampling log-probs, text and finish reason from a vLLM response."""

    choices = sorted(response["choices"], key=lambda c: int(c["index"]))
    if len(choices) != candidates:
        raise RuntimeError(f"expected {candidates} choices, got {len(choices)}")
    results = []
    for choice in choices:
        ids = [int(t) for t in (choice.get("token_ids") or [])]
        content = (choice.get("logprobs") or {}).get("content") or []
        log_probs = [float(entry["logprob"]) for entry in content]
        if not ids or len(ids) != len(log_probs):
            raise RuntimeError(f"token ids ({len(ids)}) and log-probs ({len(log_probs)}) do not align")
        if choice.get("finish_reason") == "stop" and ids[-1] not in stop_ids:
            raise RuntimeError(f"finish_reason=stop but last token {ids[-1]} is not a stop id")
        results.append(
            {
                "candidate_id": int(choice["index"]),
                "completion_text": str((choice.get("message") or {}).get("content") or ""),
                "completion_token_ids": ids,
                "old_token_logprobs": log_probs,
                "finish_reason": choice.get("finish_reason"),
            }
        )
    return results


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("bad shard index/count")
    config = load_yaml(args.config)
    candidate_count = args.candidates or int(config["rollout"]["candidates"])
    tnl = import_trainer(config)
    identity = student_policy_identity(config, args.policy_checkpoint)
    policy_fingerprint = str(identity["fingerprint"])
    policy_dir = resolve_student_policy(config, args.policy_checkpoint)
    served = Path(args.served_weights)
    merged_from = (served / "MERGED_FROM").read_text().strip()
    if Path(merged_from).resolve() != policy_dir.resolve():
        raise ValueError(f"served weights {served} were merged from {merged_from}, not the policy {policy_dir}")
    served_identity = {"path": str(served.resolve()), "merged_from": merged_from,
                       "merge_report_sha256": sha256_file(served / "merge_report.json")}
    context = student_context_identity(config, identity, tnl, served_identity)
    prompt_file_sha256 = sha256_file(args.prompts)
    rollout_cfg = config["rollout"]
    sampling = {
        "candidate_count": candidate_count,
        "temperature": float(rollout_cfg["temperature"]),
        "top_p": float(rollout_cfg["top_p"]),
        "top_k": int(rollout_cfg.get("top_k") or 0),
        "max_new_tokens": int(rollout_cfg["max_new_tokens"]),
        "seed": int(config.get("seed", 1337)),
        "prompt_limit": int(args.limit),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "engine": "vllm_n_candidates_seeded",
    }
    student = config.get("student", {})
    max_length = int(student.get("max_sequence_length", 16384))
    stop_ids = {int(i) for i in student.get("stop_token_ids", [2, 11])}
    wav_cache = os.environ.get("NEMOTRON_WAV_CACHE", f"/tmp/nemotron_opd_wav_{os.environ.get('SLURM_JOB_ID', 'x')}")
    prompts = _select_prompts(args.prompts, args.limit, args.shard_index, args.num_shards)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors_path = args.output.with_suffix(".errors.jsonl")
    repair_incomplete_jsonl_tail(args.output)
    repair_incomplete_jsonl_tail(errors_path)
    completed = load_completed_candidates(
        args.output,
        expected_policy_fingerprint=policy_fingerprint,
        expected_rollout_context_fingerprint=str(context["fingerprint"]),
        expected_sampling=sampling,
        expected_prompt_file_sha256=prompt_file_sha256,
    )
    excluded = load_excluded_prompts(errors_path, policy_fingerprint, str(context["fingerprint"]))
    urls = [u.strip() for u in os.environ.get("NEMOTRON_VLLM_URLS", "").split(",") if u.strip()]
    pool = VLLMPool(urls, model=os.environ.get("NEMOTRON_VLLM_MODEL", "nemotron3_nano_omni"))
    logger.info(
        "nemotron rollout shard=%d/%d prompts=%d completed=%d excluded=%d policy=%s servers=%d",
        args.shard_index, args.num_shards, len(prompts), len(completed), len(excluded), policy_fingerprint, len(urls),
    )

    def sample(index: int, prompt: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
        seed = _prompt_seed(int(config.get("seed", 1337)), prompt["prompt_id"])
        messages, info = build_eval_messages(tnl, prompt, wav_cache)
        body = sampling_body(config, messages, info, candidates=candidate_count, seed=seed)
        response = pool.chat(body, key=index)
        prompt_ids = [int(t) for t in (response.get("prompt_token_ids") or [])]
        if not prompt_ids:
            raise RuntimeError("vLLM returned no prompt_token_ids (return_token_ids unsupported?)")
        if len(prompt_ids) + int(rollout_cfg["max_new_tokens"]) > max_length:
            raise InvalidPromptError(f"prompt length {len(prompt_ids)} exceeds student max_sequence_length {max_length}")
        media = {
            "num_frames": body.get("media_io_kwargs", {}).get("video", {}).get("num_frames"),
            "aiv": info["aiv"],
            "audios": int(info["audios"]),
            "videos": [{k: v.get(k) for k in ("path", "frames", "src_frames", "src_fps", "audio", "compact")} for v in info["videos"]],
            "prompt_tokens": len(prompt_ids),
            "prompt_ids_sha256": prompt_ids_sha256(prompt_ids),
        }
        return parse_choices(response, candidate_count, stop_ids), media, seed

    todo = [
        (index, prompt) for index, prompt in enumerate(prompts)
        if prompt["prompt_id"] not in excluded and not all((prompt["prompt_id"], c) in completed for c in range(candidate_count))
    ]
    written = failed = tokens = 0
    started = time.time()
    lock = threading.Lock()
    with args.output.open("a", encoding="utf-8") as writer, errors_path.open("a", encoding="utf-8") as error_writer, \
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures = {executor.submit(sample, index, prompt): prompt for index, prompt in todo}
        for done_count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            prompt = futures[future]
            try:
                candidates, media, seed = future.result()
                with lock:
                    for candidate in candidates:
                        key = (prompt["prompt_id"], int(candidate["candidate_id"]))
                        if key in completed:
                            continue
                        record = {
                            "schema": ROLLOUT_SCHEMA,
                            "student_family": FAMILY,
                            "prompt_id": prompt["prompt_id"],
                            "candidate_id": int(candidate["candidate_id"]),
                            "sample_type": prompt.get("sample_type"),
                            "completion_text": candidate["completion_text"],
                            "completion_token_ids": candidate["completion_token_ids"],
                            "old_token_logprobs": candidate["old_token_logprobs"],
                            "finish_reason": candidate["finish_reason"],
                            "student_media": media,
                            "sampling": sampling,
                            "group_seed": seed,
                            "policy_fingerprint": policy_fingerprint,
                            "rollout_context_fingerprint": context["fingerprint"],
                            "prompt_file_sha256": prompt_file_sha256,
                            "source": prompt.get("source"),
                            "prompt": prompt,
                        }
                        record["rollout_fingerprint"] = record_fingerprint(record)
                        append_jsonl(writer, record)
                        completed.add(key)
                        written += 1
                        tokens += len(candidate["completion_token_ids"])
                    writer.flush()
            except InvalidPromptError as error:
                failed += 1
                excluded.add(str(prompt["prompt_id"]))
                logger.warning("excluding invalid prompt_id=%s: %s", prompt["prompt_id"], error)
                append_jsonl(error_writer, {
                    "prompt_id": prompt["prompt_id"], "error_type": type(error).__name__, "reason": str(error)[:2000],
                    "policy_fingerprint": policy_fingerprint, "rollout_context_fingerprint": context["fingerprint"],
                    "terminal": True,
                })
                error_writer.flush()
            except Exception as error:  # noqa: BLE001 - logged and retried on resume
                failed += 1
                logger.exception("nemotron rollout failed for prompt_id=%s", prompt["prompt_id"])
                append_jsonl(error_writer, {
                    "prompt_id": prompt["prompt_id"], "error_type": type(error).__name__, "reason": str(error)[:2000],
                    "policy_fingerprint": policy_fingerprint, "rollout_context_fingerprint": context["fingerprint"],
                    "terminal": False,
                })
                error_writer.flush()
            if done_count % 25 == 0 or done_count <= 2:
                logger.info(
                    "processed %d/%d prompts; wrote=%d failed=%d tokens=%d %.1fs",
                    done_count, len(todo), written, failed, tokens, time.time() - started,
                )
    active = {str(p["prompt_id"]) for p in prompts if p["prompt_id"] not in excluded}
    expected = len(active) * candidate_count
    shard_keys = {key for key in completed if key[0] in active}
    manifest = {
        "schema": "batch_grpo_rollout_shard_v1",
        "student_family": FAMILY,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "prompt_file": str(args.prompts.resolve()),
        "prompt_file_sha256": prompt_file_sha256,
        "prompts": len(prompts),
        "expected_candidates": expected,
        "completed_candidates": len(shard_keys),
        "failed_prompts_this_run": failed,
        "excluded_invalid_prompts": len({p for p in excluded if p in {str(q["prompt_id"]) for q in prompts}}),
        "policy_checkpoint": str(policy_dir),
        "policy_fingerprint": policy_fingerprint,
        "policy_identity": identity,
        "rollout_context_identity": context,
        "completion_tokens_this_run": tokens,
        "seconds": time.time() - started,
        "complete": len(shard_keys) == expected,
    }
    atomic_write_json(args.done, manifest)
    if not manifest["complete"]:
        raise RuntimeError(f"rollout shard incomplete: {len(shard_keys)}/{expected} candidates")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--done", type=Path, required=True)
    parser.add_argument("--policy-checkpoint")
    parser.add_argument("--served-weights", required=True, help="merged policy checkpoint the vLLM servers load")
    parser.add_argument("--candidates", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=48, help="requests in flight across all servers")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    manifest = run(build_arg_parser().parse_args())
    logger.info("nemotron rollout result: %s", json.dumps({k: v for k, v in manifest.items() if "identity" not in k}))


if __name__ == "__main__":
    main()
