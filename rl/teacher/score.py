#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score student rollout tokens with a frozen teacher for on-policy distillation.

Reads `rl/qwen3_omni/rollouts.py` shards (student completions plus unwarped old log-probs), re-encodes
each prompt with the TEACHER processor and chat template, appends the student's completion token
ids, and records the teacher's log-prob of every student token.

Teacher conditioning: the teacher is Qwen3-Omni Thinking. It is rendered with
`enable_thinking=False`, whose template appends an empty `<think>\n\n</think>\n\n` block after
`<|im_start|>assistant\n`; the student's answer tokens then follow, so the teacher scores the
answer in its own no-thinking answer context. Student and teacher tokenizers are asserted
identical (vocab, added and special tokens) before any token-level comparison.

Reasoning-conditioned teacher (opt-in, `opd.teacher.think_first: true`; default false keeps the
behaviour above bit-identical): for each prompt the teacher first generates its OWN reasoning once
(thinking template, forced `<think>\n` prefix, stop at `</think>`, at most `think_max_tokens`,
greedy when `think_temperature` is 0). Traces are batched (`think_batch_size` prompts per
generate call), cached per prompt id in `think_traces-*.jsonl` next to the teacher outputs
(resumable, keyed by a trace fingerprint), and a trace that hits the cap or ends without
`</think>` is truncated and closed (`trace_closed=false`). Each student candidate is then
teacher-forced as `prompt + <think>\n + trace + </think> + \n\n + student tokens` and only the
student positions are scored. In this mode rollouts are sharded by prompt (all candidates of a
prompt land on one worker) so each trace is generated once.

Usage:
    python rl/teacher/score.py --config cfg.yaml --rollout-dir CYCLE/rollouts \
        --output CYCLE/teacher/teacher-00000.jsonl --done CYCLE/teacher/teacher-00000.done.json \
        --shard-index 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from rl.losses import (
    completion_logits_only,
    selected_token_log_probs,
    THINK_END,
    answer_token_mask,
    assert_same_tokenizer,
    summarize_teacher_records,
)
from rl.runtime import (
    append_jsonl,
    atomic_write_json,
    fingerprint_checkpoint,
    iter_jsonl,
    load_yaml,
    record_fingerprint,
    repair_incomplete_jsonl_tail,
    sha256_json,
    structured_conversation,
)

logger = logging.getLogger(__name__)
TEACHER_SCHEMA = "opd_teacher_scores_v1"
TRACE_SCHEMA = "opd_teacher_think_trace_v1"
# Thinking-template generation prompt ends at `<|im_start|>assistant\n`; the trace is generated after a
# forced `<think>\n`, and the answer follows `</think>` + `\n\n` (same layout as the empty-think block).
THINK_OPEN_PREFIX = "<think>\n"
ANSWER_SEPARATOR = "\n\n"


def teacher_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Fingerprint the teacher weights and conditioning that determine teacher log-probs."""

    teacher = config["opd"]["teacher"]
    identity = {
        "schema": "opd_teacher_identity_v1",
        "base": fingerprint_checkpoint(Path(teacher["base_path"])),
        "enable_thinking": bool(teacher.get("enable_thinking", False)),
        "media": dict(config.get("media", {})),
    }
    if think_settings(config) is not None:
        # Only present when opted in, so the default fingerprint is unchanged.
        trace = trace_identity(config)
        identity["think_first"] = trace["settings"]
        identity["trace_fingerprint"] = trace["fingerprint"]
    identity["fingerprint"] = sha256_json(identity)
    return identity


def think_settings(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the reasoning-trace settings when `opd.teacher.think_first` is on, else None."""

    teacher = config["opd"]["teacher"]
    if not bool(teacher.get("think_first", False)):
        return None
    if bool(teacher.get("enable_thinking", False)):
        raise ValueError("think_first builds its own thinking context; leave enable_thinking false")
    return {
        "max_tokens": int(teacher.get("think_max_tokens", 1024)),
        "temperature": float(teacher.get("think_temperature", 0.0)),
        "top_p": float(teacher.get("think_top_p", 1.0)),
        "top_k": int(teacher.get("think_top_k", 0)),
        "seed": int(config.get("seed", 1337)),
        "prefix": THINK_OPEN_PREFIX,
        "separator": ANSWER_SEPARATOR,
    }


def trace_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Fingerprint everything that determines a cached teacher reasoning trace."""

    teacher = config["opd"]["teacher"]
    identity = {
        "schema": TRACE_SCHEMA,
        "base": fingerprint_checkpoint(Path(teacher["base_path"])),
        "media": dict(config.get("media", {})),
        "settings": think_settings(config),
    }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def think_prompt_parts(processor: Any, prompt: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Render the thinking-template prompt text (+ forced `<think>\n`) and its decoded media."""

    from qwen_omni_utils import process_mm_info

    conversation = structured_conversation(prompt, config)
    use_aiv = bool(config.get("media", {}).get("use_audio_in_video", True))
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False, enable_thinking=True)
    if text.rstrip().endswith("</think>"):
        raise AssertionError("thinking template unexpectedly emitted a closed think block")
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_aiv)
    return {"text": text + THINK_OPEN_PREFIX, "audios": audios, "images": images, "videos": videos, "use_aiv": use_aiv}


def encode_think_parts(processor: Any, parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Batch-encode prompts (left padded, media lists concatenated in prompt order)."""

    def flat(key: str) -> list[Any] | None:
        items = [item for part in parts for item in (part[key] or [])]
        return items or None

    use_aiv = {bool(part["use_aiv"]) for part in parts}
    if len(use_aiv) != 1:
        raise ValueError("mixed use_audio_in_video in one trace batch")
    tokenizer = processor.tokenizer
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = processor(
            text=[part["text"] for part in parts],
            audio=flat("audios"),
            images=flat("images"),
            videos=flat("videos"),
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_aiv.pop(),
        )
    finally:
        tokenizer.padding_side = previous_side
    return inputs


def _move_inputs(model: Any, encoded: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    moved: dict[str, Any] = {}
    for key, value in encoded.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif torch.is_floating_point(value):
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device)
    return moved


def generate_traces(
    model: Any,
    processor: Any,
    parts: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Generate one teacher reasoning trace per prompt (batched); close truncated traces."""

    import torch

    tokenizer = processor.tokenizer
    think_end_id = int(tokenizer.convert_tokens_to_ids(THINK_END))
    stop_ids = [think_end_id]
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id not in stop_ids:
            stop_ids.append(token_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[-1]
    encoded = encode_think_parts(processor, parts)
    encoded.pop("position_ids", None)
    encoded.pop("rope_deltas", None)
    use_aiv = bool(parts[0]["use_aiv"])
    moved = _move_inputs(model, encoded)
    prompt_length = int(moved["input_ids"].shape[1])
    kwargs: dict[str, Any] = {
        "max_new_tokens": int(settings["max_tokens"]),
        "eos_token_id": stop_ids,
        "pad_token_id": pad_id,
        "use_audio_in_video": use_aiv,
        "num_return_sequences": 1,
    }
    if float(settings["temperature"]) > 0.0:
        kwargs.update(do_sample=True, temperature=float(settings["temperature"]), top_p=float(settings["top_p"]))
        kwargs["top_k"] = int(settings["top_k"]) if int(settings["top_k"]) > 0 else None
    else:
        kwargs["do_sample"] = False
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        sequences = model.generate(**moved, **kwargs)
    if not torch.is_tensor(sequences):
        sequences = sequences.sequences
    close_ids = tokenizer.encode("\n" + THINK_END, add_special_tokens=False)
    if close_ids[-1] != think_end_id:
        raise AssertionError(f"unexpected close encoding {close_ids}")
    traces: list[dict[str, Any]] = []
    for row in range(len(parts)):
        new_ids = [int(token) for token in sequences[row, prompt_length:].tolist()]
        stop = "length"
        kept: list[int] = []
        for token in new_ids:
            if token in stop_ids:
                stop = "think_end" if token == think_end_id else "eos"
                if token == think_end_id:
                    kept.append(token)
                break
            kept.append(token)
        generated = len(kept)
        closed = stop == "think_end"
        if not closed:
            kept = kept + close_ids
        traces.append(
            {
                "trace_token_ids": kept,
                "generated_tokens": generated,
                "stop": stop,
                "trace_closed": closed,
                "trace_text": tokenizer.decode(kept, skip_special_tokens=False),
            }
        )
    return traces


def encode_teacher_prompt(processor: Any, prompt: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Encode a rollout prompt with the teacher template (no-thinking answer context)."""

    from qwen_omni_utils import process_mm_info

    conversation = structured_conversation(prompt, config)
    use_aiv = bool(config.get("media", {}).get("use_audio_in_video", True))
    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=bool(config["opd"]["teacher"].get("enable_thinking", False)),
    )
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_aiv)
    inputs = processor(
        text=[text],
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_aiv,
    )
    inputs["use_audio_in_video"] = use_aiv
    inputs["_template_tail"] = text[-60:]
    return inputs


def score_one_think(
    model: Any, processor: Any, rollout: Mapping[str, Any], parts: Mapping[str, Any], prefix_ids: Sequence[int]
) -> tuple[list[float], str]:
    """Teacher log-probs of the student tokens after `prompt + <think>\n + trace + </think>\n\n`."""

    import torch

    encoded = encode_think_parts(processor, [parts])
    encoded.pop("position_ids", None)
    encoded.pop("rope_deltas", None)
    use_aiv = bool(parts["use_aiv"])
    dtype = encoded["input_ids"].dtype
    prefix = torch.tensor([list(prefix_ids)], dtype=dtype)
    completion = torch.tensor([rollout["completion_token_ids"]], dtype=dtype)
    prompt_length = int(encoded["input_ids"].shape[1]) + int(prefix.shape[1])
    encoded["input_ids"] = torch.cat([encoded["input_ids"], prefix, completion], dim=1)
    encoded["attention_mask"] = torch.cat(
        [
            encoded["attention_mask"],
            torch.ones((1, prefix.shape[1] + completion.shape[1]), dtype=encoded["attention_mask"].dtype),
        ],
        dim=1,
    )
    moved = _move_inputs(model, encoded)
    with torch.no_grad(), completion_logits_only(model, prompt_length, completion.shape[1]):
        logits = model(**moved, use_audio_in_video=use_aiv).logits
    log_probs = selected_token_log_probs(logits, completion.to(logits.device))
    tail = processor.tokenizer.decode(list(prefix_ids)[-12:], skip_special_tokens=False)
    return [float(value) for value in log_probs[0].float().cpu().tolist()], tail


def score_one(model: Any, processor: Any, rollout: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[list[float], str]:
    """Return teacher log-probs of the student's completion tokens and the template tail."""

    import torch

    encoded = encode_teacher_prompt(processor, rollout["prompt"], config)
    tail = str(encoded.pop("_template_tail"))
    use_aiv = bool(encoded.pop("use_audio_in_video"))
    encoded.pop("position_ids", None)
    encoded.pop("rope_deltas", None)
    prompt_length = int(encoded["input_ids"].shape[1])
    completion = torch.tensor([rollout["completion_token_ids"]], dtype=encoded["input_ids"].dtype)
    encoded["input_ids"] = torch.cat([encoded["input_ids"], completion], dim=1)
    encoded["attention_mask"] = torch.cat(
        [encoded["attention_mask"], torch.ones((1, completion.shape[1]), dtype=encoded["attention_mask"].dtype)],
        dim=1,
    )
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    moved: dict[str, Any] = {}
    for key, value in encoded.items():
        if not torch.is_tensor(value):
            moved[key] = value
        elif torch.is_floating_point(value):
            moved[key] = value.to(device=device, dtype=dtype)
        else:
            moved[key] = value.to(device)
    with torch.no_grad(), completion_logits_only(model, prompt_length, completion.shape[1]):
        logits = model(**moved, use_audio_in_video=use_aiv).logits
    log_probs = selected_token_log_probs(logits, completion.to(logits.device))
    return [float(value) for value in log_probs[0].float().cpu().tolist()], tail


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

    config = load_yaml(args.config)
    teacher_cfg = config["opd"]["teacher"]
    student_processor = Qwen3OmniMoeProcessor.from_pretrained(config["model"]["base_path"])
    processor = Qwen3OmniMoeProcessor.from_pretrained(teacher_cfg["base_path"])
    tokenizer_check = assert_same_tokenizer(student_processor.tokenizer, processor.tokenizer)
    think_end_id = processor.tokenizer.convert_tokens_to_ids(THINK_END)
    identity = teacher_identity(config)

    rollout_paths = sorted(
        path for path in Path(args.rollout_dir).glob("shard-*.jsonl") if not path.name.endswith(".errors.jsonl")
    )
    rollouts = sorted(iter_jsonl(rollout_paths), key=lambda r: (str(r["prompt_id"]), int(r["candidate_id"])))
    if args.max_prompts > 0:
        kept_ids = set(sorted({str(record["prompt_id"]) for record in rollouts})[: args.max_prompts])
        rollouts = [record for record in rollouts if str(record["prompt_id"]) in kept_ids]
    settings = think_settings(config)
    if settings is None:
        mine = [record for index, record in enumerate(rollouts) if index % args.num_shards == args.shard_index]
    else:
        # Shard by prompt so every candidate of a prompt reuses one reasoning trace.
        all_ids = sorted({str(record["prompt_id"]) for record in rollouts})
        my_ids = {pid for index, pid in enumerate(all_ids) if index % args.num_shards == args.shard_index}
        mine = [record for record in rollouts if str(record["prompt_id"]) in my_ids]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    if output.exists():
        for record in iter_jsonl(output):
            if record.get("teacher_fingerprint") != identity["fingerprint"]:
                raise ValueError(f"stale teacher fingerprint in {output}")
            done_keys.add((str(record["prompt_id"]), int(record["candidate_id"])))

    # Same placement rule as `runtime.load_omni_runtime`: never split a decoder layer (its fused
    # MoE experts use grouped_mm, which needs all expert weights on one device) or an encoder.
    Qwen3OmniMoeThinkerForConditionalGeneration._no_split_modules = [
        "Qwen3OmniMoeThinkerTextDecoderLayer",
        "Qwen3OmniMoeAudioEncoderLayer",
        "Qwen3OmniMoeVisionBlock",
        "Qwen3OmniMoeAudioEncoder",
        "Qwen3OmniMoeVisionEncoder",
    ]
    model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
        teacher_cfg["base_path"],
        dtype=torch.bfloat16,
        attn_implementation=config["model"].get("attn_implementation", "sdpa"),
        low_cpu_mem_usage=True,
        device_map=teacher_cfg.get("device_map", "auto"),
    )
    model.eval()
    logger.info("teacher loaded; tokenizer check %s; %d rollouts in shard", tokenizer_check, len(mine))

    written: list[dict[str, Any]] = []
    started = time.time()
    think_summary: dict[str, Any] | None = None
    if settings is not None:
        written, think_summary = run_think_first(
            model, processor, config, identity, settings, mine, done_keys, output, args.shard_index, think_end_id
        )
    else:
        with output.open("a", encoding="utf-8") as handle:
            for index, rollout in enumerate(mine):
                key = (str(rollout["prompt_id"]), int(rollout["candidate_id"]))
                if key in done_keys or not rollout.get("completion_token_ids"):
                    continue
                teacher_log_probs, tail = score_one(model, processor, rollout, config)
                if len(teacher_log_probs) != len(rollout["completion_token_ids"]):
                    raise AssertionError(f"teacher scored a different number of tokens for {key}")
                if not all(math.isfinite(value) for value in teacher_log_probs):
                    raise AssertionError(f"non-finite teacher log-prob for {key}")
                mask = answer_token_mask(rollout["completion_token_ids"], think_end_id)
                body = {
                    "schema": TEACHER_SCHEMA,
                    "prompt_id": key[0],
                    "candidate_id": key[1],
                    "rollout_fingerprint": rollout["rollout_fingerprint"],
                    "policy_fingerprint": rollout["policy_fingerprint"],
                    "teacher_fingerprint": identity["fingerprint"],
                    "teacher_token_logprobs": teacher_log_probs,
                    "answer_mask": mask,
                    "template_tail": tail,
                }
                body["record_fingerprint"] = record_fingerprint(body)
                append_jsonl(handle, body)
                handle.flush()
                written.append({**body, "old_token_logprobs": rollout["old_token_logprobs"]})
                if index < 3 or index % 50 == 0:
                    logger.info("scored %d/%d tail=%r summary=%s", index + 1, len(mine), tail, summarize_teacher_records(written))
    summary = {
        "complete": True,
        "teacher_identity": identity,
        "tokenizer_check": tokenizer_check,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "scored_this_run": len(written),
        "seconds": time.time() - started,
        "summary_this_run": summarize_teacher_records(written),
    }
    if think_summary is not None:
        summary["think_first"] = think_summary
    atomic_write_json(Path(args.done), summary)
    logger.info("teacher shard done: %s", json.dumps(summary["summary_this_run"]))
    return summary


def _read_jsonl_tolerant(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file another worker may be appending to (ignore an incomplete last line)."""

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
    return records


def run_think_first(
    model: Any,
    processor: Any,
    config: Mapping[str, Any],
    identity: Mapping[str, Any],
    settings: Mapping[str, Any],
    mine: Sequence[Mapping[str, Any]],
    done_keys: set[tuple[str, int]],
    output: Path,
    shard_index: int,
    think_end_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score this shard with the reasoning-conditioned teacher; return records and trace stats.

    1. Load every cached trace (`think_traces-*.jsonl` in the output dir) with this trace fingerprint.
    2. For pending prompts, in chunks of `think_batch_size`, generate missing traces and append them
       to this shard's cache (resumable; a restarted worker reuses traces from any shard).
    3. Teacher-force each candidate after `<think>\n + trace + </think>\n\n` and record log-probs.
    """

    import torch

    trace_fingerprint = str(identity["trace_fingerprint"])
    batch_size = max(1, int(config["opd"]["teacher"].get("think_batch_size", 4)))
    separator_ids = processor.tokenizer.encode(ANSWER_SEPARATOR, add_special_tokens=False)
    traces: dict[str, dict[str, Any]] = {}
    trace_path = output.parent / f"think_traces-{shard_index:05d}.jsonl"
    repair_incomplete_jsonl_tail(trace_path)
    for path in sorted(output.parent.glob("think_traces-*.jsonl")):
        for record in _read_jsonl_tolerant(path):
            if record.get("trace_fingerprint") != trace_fingerprint:
                raise ValueError(f"stale trace fingerprint in {path}")
            traces.setdefault(str(record["prompt_id"]), record)

    by_prompt: dict[str, list[Mapping[str, Any]]] = {}
    for rollout in mine:
        by_prompt.setdefault(str(rollout["prompt_id"]), []).append(rollout)
    pending = [
        pid
        for pid, group in by_prompt.items()
        if any(
            (pid, int(r["candidate_id"])) not in done_keys and r.get("completion_token_ids") for r in group
        )
    ]
    logger.info(
        "think_first: %d prompts in shard, %d pending, %d cached traces, batch %d, settings %s",
        len(by_prompt), len(pending), len(traces), batch_size, dict(settings),
    )

    written: list[dict[str, Any]] = []
    generated_this_run = 0
    trace_seconds = 0.0
    score_seconds = 0.0
    with output.open("a", encoding="utf-8") as handle, trace_path.open("a", encoding="utf-8") as trace_handle:
        for chunk_start in range(0, len(pending), batch_size):
            chunk = pending[chunk_start : chunk_start + batch_size]
            parts = {pid: think_prompt_parts(processor, by_prompt[pid][0]["prompt"], config) for pid in chunk}

            """
            Step 1: reasoning traces (batched; fall back to one prompt at a time on OOM)
            """
            need = [pid for pid in chunk if pid not in traces]
            if need:
                tick = time.time()
                seed = int(settings["seed"]) + int(sha256_json(need[0])[:8], 16) % (2**31)
                try:
                    generated = generate_traces(model, processor, [parts[pid] for pid in need], settings, seed)
                except torch.cuda.OutOfMemoryError:
                    if len(need) == 1:
                        raise
                    logger.warning("trace batch of %d OOM; retrying one prompt at a time", len(need))
                    torch.cuda.empty_cache()
                    generated = [
                        generate_traces(model, processor, [parts[pid]], settings, seed)[0] for pid in need
                    ]
                for pid, trace in zip(need, generated):
                    record = {
                        "schema": TRACE_SCHEMA,
                        "prompt_id": pid,
                        "trace_fingerprint": trace_fingerprint,
                        **trace,
                    }
                    append_jsonl(trace_handle, record)
                    trace_handle.flush()
                    traces[pid] = record
                generated_this_run += len(need)
                trace_seconds += time.time() - tick

            """
            Step 2: teacher-force each student candidate after the teacher's own reasoning
            """
            tick = time.time()
            for pid in chunk:
                trace = traces[pid]
                prefix_ids = [int(token) for token in trace["trace_token_ids"]] + separator_ids
                if prefix_ids[len(trace["trace_token_ids"]) - 1] != think_end_id:
                    raise AssertionError(f"trace for {pid} is not closed by {THINK_END}")
                for rollout in by_prompt[pid]:
                    key = (pid, int(rollout["candidate_id"]))
                    if key in done_keys or not rollout.get("completion_token_ids"):
                        continue
                    teacher_log_probs, tail = score_one_think(model, processor, rollout, parts[pid], prefix_ids)
                    if len(teacher_log_probs) != len(rollout["completion_token_ids"]):
                        raise AssertionError(f"teacher scored a different number of tokens for {key}")
                    if not all(math.isfinite(value) for value in teacher_log_probs):
                        raise AssertionError(f"non-finite teacher log-prob for {key}")
                    body = {
                        "schema": TEACHER_SCHEMA,
                        "prompt_id": key[0],
                        "candidate_id": key[1],
                        "rollout_fingerprint": rollout["rollout_fingerprint"],
                        "policy_fingerprint": rollout["policy_fingerprint"],
                        "teacher_fingerprint": identity["fingerprint"],
                        "teacher_token_logprobs": teacher_log_probs,
                        "answer_mask": answer_token_mask(rollout["completion_token_ids"], think_end_id),
                        "template_tail": tail,
                        "think_first": True,
                        "trace_fingerprint": trace_fingerprint,
                        "trace_tokens": int(trace["generated_tokens"]),
                        "trace_closed": bool(trace["trace_closed"]),
                    }
                    body["record_fingerprint"] = record_fingerprint(body)
                    append_jsonl(handle, body)
                    handle.flush()
                    written.append({**body, "old_token_logprobs": rollout["old_token_logprobs"]})
            score_seconds += time.time() - tick
            done_prompts = chunk_start + len(chunk)
            if chunk_start == 0 or done_prompts % (batch_size * 10) < batch_size:
                logger.info(
                    "think_first %d/%d prompts; traces gen %d in %.0fs; scoring %.0fs; tail=%r summary=%s",
                    done_prompts, len(pending), generated_this_run, trace_seconds, score_seconds,
                    written[-1]["template_tail"] if written else None, summarize_teacher_records(written),
                )

    shard_traces = [traces[pid] for pid in by_prompt if pid in traces]
    lengths = [int(trace["generated_tokens"]) for trace in shard_traces]
    stops: dict[str, int] = {}
    for trace in shard_traces:
        stops[str(trace["stop"])] = stops.get(str(trace["stop"]), 0) + 1
    stats = {
        "trace_fingerprint": trace_fingerprint,
        "trace_cache": str(trace_path),
        "settings": dict(settings),
        "batch_size": batch_size,
        "prompts": len(by_prompt),
        "traces": len(shard_traces),
        "traces_generated_this_run": generated_this_run,
        "trace_seconds": trace_seconds,
        "score_seconds": score_seconds,
        "trace_tokens_mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
        "trace_tokens_max": max(lengths) if lengths else 0,
        "close_rate": (stops.get("think_end", 0) / len(shard_traces)) if shard_traces else 0.0,
        "stops": stops,
    }
    return written, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--done", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-prompts", type=int, default=0, help="score only the first N prompt ids (0 = all)")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
