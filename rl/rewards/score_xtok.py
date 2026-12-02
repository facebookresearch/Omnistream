#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score cross-tokenizer GRPO rollouts with the Qwen GRPO reward, judged by the gpt-oss-20b grader server.

The reward is the one `rl/rewards/judge.py` computes for the Qwen3-Omni Instruct GRPO run
(configs/rl/grpo_qwen3_omni.yaml): exact / option / speaker rows by rule, rubric rows (the pool's multi-turn
spoken instructions) as the fraction of requirements met (code checks + gpt-oss with the AudioMC rubric
prompt over the transcript), judge rows by the reference-anchored gpt-oss answer-quality prompt,
short-answer length guard on non-rubric rows.
`rewards.judge.score_one` is reused unchanged; only the judge backend differs: instead of 8 in-job vLLM
replicas of gpt-oss-20b, requests go to the grader server (gpt-oss-20b served as `gptoss` by
eval/slurm/serve_grader.sbatch) through its OpenAI chat API with the Qwen3-Omni GRPO judge settings
(`reasoning_effort` low, temperature 0, max_tokens 1024). The text handed to the parsers is the
reasoning channel followed by the final channel, i.e. what the in-job vLLM decode of the Qwen3-Omni GRPO judge contains.

Endpoint: resolved with eval/slurm/resolve_grader.sh (squeue + port probe; a requeued grader server comes
back on another node) and re-resolved after connection errors / 5xx, waiting up to an hour per outage.
HTTP 4xx (e.g. a prompt over the grader's 8192-token context) is an ordinary judge failure, retried by
`score_one` and finally recorded as `status: failed` (the update drops that candidate).

Output: REWARD_DIR/judge-00000.jsonl (rewards/judge.py record schema; resumable cache keyed by rollout and
judge fingerprints) and judge-00000.done.json (reward / group statistics). Exits non-zero when rollouts
are incomplete or more than `--max-failed-fraction` of the candidates could not be scored.

Usage:
    python -m rl.rewards.score_xtok --config CFG --rollout-dir CYCLE/rollouts \
        --reward-dir CYCLE/rewards --expected-shards 1 [--concurrency 24]
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import http.client
import json
import logging
import math
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from omnistream.paths import setting
from rl.rewards.judge import judge_identity, load_reward_cache, reward_cache_key, score_one
from rl.runtime import append_jsonl, atomic_write_json, iter_jsonl, load_yaml, repair_incomplete_jsonl_tail

logger = logging.getLogger(__name__)
RESOLVER = f"{setting('OMNISTREAM_REPO')}/eval/slurm/resolve_grader.sh"
TRANSIENT = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)


class JudgeBBackend:
    """`rewards.judge` judge backend (`generate` / `generate_many`) over the grader server's chat API.

    Example:
        backend = JudgeBBackend(config, max_inflight=24)
        text = backend.generate([{"role": "user", "content": "..."}])
    """

    def __init__(self, config: Mapping[str, Any], max_inflight: int, max_outage_s: float = 3 * 3600) -> None:
        judge = config["judge"]
        self.model = str(judge.get("served_model", "gptoss"))
        self.body = {
            "temperature": float(judge.get("temperature", 0.0)),
            "max_tokens": int(judge.get("max_tokens", 1024)),
            "reasoning_effort": str(judge.get("reasoning_effort", "low")),
        }
        self.timeout = float(judge.get("timeout_seconds", 600))
        self.max_outage_s = max_outage_s
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.slots = threading.BoundedSemaphore(max(1, max_inflight))
        self.lock = threading.Lock()
        self.url = ""
        self.resolved_at = 0.0
        self.requests = 0
        self.resolve(wait=3600)

    def resolve(self, wait: int) -> str:
        """Refresh the grader base URL (serialized; reuses a resolution younger than 60 s)."""

        with self.lock:
            if self.url and time.time() - self.resolved_at < 60:
                return self.url
            out = subprocess.run(["bash", RESOLVER, "--wait", str(wait)], capture_output=True, text=True)
            lines = out.stdout.strip().splitlines()
            url = lines[-1].strip() if lines else ""
            if not url.startswith("http"):
                raise RuntimeError(f"grader endpoint unavailable: {out.stderr[-300:]}")
            if url != self.url:
                logger.info("grader endpoint %s", url)
            self.url, self.resolved_at = url, time.time()
            return url

    def generate(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps({"model": self.model, "messages": messages, **self.body}).encode()
        outage_started = None
        attempt = 0
        while True:
            request = urllib.request.Request(
                self.url.rstrip("/") + "/chat/completions", data=payload, headers={"Content-Type": "application/json"}
            )
            try:
                with self.slots:
                    with self.opener.open(request, timeout=self.timeout) as response:
                        out = json.loads(response.read())
                self.requests += 1
                message = out["choices"][0]["message"]
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                return f"{reasoning}\n{message.get('content') or ''}".strip()
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:500]
                if error.code < 500:
                    raise RuntimeError(f"grader HTTP {error.code}: {detail}") from error
                failure = f"HTTP {error.code}: {detail[:200]}"
            except TRANSIENT as error:
                failure = f"{type(error).__name__}: {error}"
            attempt += 1
            outage_started = outage_started or time.time()
            if time.time() - outage_started > self.max_outage_s:
                raise RuntimeError(f"grader unreachable for {self.max_outage_s:.0f}s: {failure}")
            logger.warning("grader request failed (%s); attempt %d", failure, attempt)
            time.sleep(min(60, 5 * attempt))
            if attempt % 2 == 0:
                self.resolve(wait=3600)

    def generate_many(self, batch: list[list[dict[str, str]]]) -> list[str]:
        """One completion per conversation (rubric requirements), requests in parallel."""

        if len(batch) <= 1:
            return [self.generate(messages) for messages in batch]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as pool:
            return list(pool.map(self.generate, batch))


def load_rollouts(rollout_dir: Path, expected_shards: int) -> list[dict[str, Any]]:
    """All rollout records once every shard's done marker reports complete."""

    markers = sorted(rollout_dir.glob("shard-*.done.json"))
    manifests = [json.loads(p.read_text()) for p in markers]
    if len(markers) != expected_shards or not all(m.get("complete") for m in manifests):
        raise RuntimeError(f"rollouts incomplete: {sum(bool(m.get('complete')) for m in manifests)}/{expected_shards} shards")
    paths = sorted(p for p in rollout_dir.glob("shard-*.jsonl") if not p.name.endswith(".errors.jsonl"))
    rollouts = list(iter_jsonl(paths))
    expected = sum(int(m["completed_candidates"]) for m in manifests)
    if len(rollouts) != expected:
        raise RuntimeError(f"rollout files hold {len(rollouts)} records, manifests {expected}")
    if len({str(r["policy_fingerprint"]) for r in rollouts}) != 1:
        raise RuntimeError("rollouts mix policy fingerprints")
    return rollouts


def reward_statistics(rollouts: list[dict[str, Any]], records: Mapping[str, dict[str, Any]], identity: Mapping[str, Any]) -> dict[str, Any]:
    """Reward means per type plus the group structure GRPO sees (zero-variance groups are skipped)."""

    by_type: dict[str, list[float]] = collections.defaultdict(list)
    groups: dict[str, list[float]] = collections.defaultdict(list)
    failed = 0
    for rollout in rollouts:
        record = records[reward_cache_key(rollout, identity)]
        if record.get("status") != "ok" or not isinstance(record.get("reward"), (int, float)):
            failed += 1
            continue
        reward = float(record["reward"])
        by_type[str(record.get("reward_type"))].append(reward)
        groups[str(rollout["prompt_id"])].append(reward)
    stds = []
    zero = few = 0
    for values in groups.values():
        if len(values) < 2:
            few += 1
            continue
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        stds.append(std)
        zero += std ** 2 <= 1e-8
    every = [v for values in by_type.values() for v in values]
    return {
        "candidates": len(rollouts),
        "scored_ok": len(every),
        "failed": failed,
        "failed_fraction": failed / max(1, len(rollouts)),
        "reward_mean": sum(every) / max(1, len(every)),
        "distinct_reward_values": len({round(v, 6) for v in every}),
        "by_type": {k: {"n": len(v), "mean": sum(v) / len(v)} for k, v in sorted(by_type.items())},
        "prompt_groups": len(groups),
        "groups_zero_variance": zero,
        "groups_too_few": few,
        "groups_usable": len(groups) - zero - few,
        "group_std_mean": sum(stds) / max(1, len(stds)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_yaml(args.config)
    identity = judge_identity(config)
    rollouts = load_rollouts(args.rollout_dir, args.expected_shards)
    args.reward_dir.mkdir(parents=True, exist_ok=True)
    output = args.reward_dir / "judge-00000.jsonl"
    done = args.reward_dir / "judge-00000.done.json"
    repair_incomplete_jsonl_tail(output)
    cache = load_reward_cache(output, str(identity["fingerprint"]))
    todo = [r for r in rollouts if reward_cache_key(r, identity) not in cache]
    retries = int(config["judge"].get("retries", 3))
    logger.info("reward stage: %d rollouts, %d cached, %d to score, judge %s", len(rollouts), len(cache), len(todo), identity["fingerprint"])
    started = time.time()
    if todo:
        backend = JudgeBBackend(config, max_inflight=args.concurrency)
        with output.open("a", encoding="utf-8") as writer, concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(score_one, rollout, backend, identity, retries, config) for rollout in todo]
            for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                record = future.result()
                append_jsonl(writer, record)
                writer.flush()
                cache[str(record["cache_key"])] = record
                if count % 200 == 0 or count == len(todo):
                    logger.info("scored %d/%d (%d judge requests, %.0fs)", count, len(todo), backend.requests, time.time() - started)
    stats = reward_statistics(rollouts, cache, identity)
    manifest = {
        "schema": "grpo_xtok_reward_shard_v1",
        "judge_fingerprint": identity["fingerprint"],
        "judge_identity": identity,
        "policy_fingerprint": str(rollouts[0]["policy_fingerprint"]),
        "rollout_records": len(rollouts),
        "reward_records": sum(1 for r in rollouts if reward_cache_key(r, identity) in cache),
        "stats": stats,
        "seconds_this_run": time.time() - started,
        "complete": stats["failed_fraction"] <= args.max_failed_fraction,
    }
    atomic_write_json(done, manifest)
    logger.info("reward stats %s", json.dumps(stats))
    if not manifest["complete"]:
        raise RuntimeError(f"{stats['failed']} of {len(rollouts)} candidates failed to score (> {args.max_failed_fraction})")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--reward-dir", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("GRPO_JUDGE_CONCURRENCY", "24")))
    parser.add_argument("--max-failed-fraction", type=float, default=0.05)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
