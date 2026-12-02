#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Score cross-tokenizer student rollouts with the Qwen3-Omni teacher (OPD teacher stage).

Student-family agnostic: the two student-specific helpers (answer mask, tokenizer fingerprint) come from
`students.student_module` (`model.family` gemma4 -> `gemma4.student`, nemotron_omni -> `nemotron.student`;
the Nemotron stop token `<|im_end|>` is paired with the teacher's `<|im_end|>` exactly like Gemma's `<turn|>`).
For each student completion (Gemma wording below):

1. Split the Gemma tokens into the answer text tokens and the final stop token (`<turn|>`) via
   `gemma4.student.answer_mask_and_text_tokens`; decode the text tokens and record per-token
   character ends (`teacher.xtok_align.student_char_ends`).
2. Re-tokenize the decoded answer with the Qwen tokenizer (offset mapping), append `<|im_end|>`
   when the student stopped, and teacher-force those ids after the teacher prompt. The prompt is
   rendered by `teacher.score.encode_teacher_prompt` from the same rollout prompt (same video /
   audio, Qwen route, `media` block of the config, `use_audio_in_video`). Teacher conditioning:
   Qwen3-Omni-30B-A3B-Thinking with `enable_thinking: false`, i.e. the answer follows an EMPTY
   `<think>\n\n</think>\n\n` block -- the student is a non-thinking model and is scored on its
   final answer exactly as in the validated Qwen OPD (no teacher reasoning trace the student
   never sees; 1 forward per candidate).
3. Map teacher log-probs onto student tokens by common character-boundary chunks with an equal
   share of each chunk's teacher-minus-student log-ratio (`teacher.xtok_align.align_teacher_logprobs`;
   whole-answer single chunk if the decoded strings disagree). The stop token is its own chunk
   against `<|im_end|>`.

Output records keep the Qwen OPD schema (`teacher_token_logprobs` per STUDENT token, `answer_mask`,
fingerprints), so `examples.load_opd_examples` / `losses.opd_token_advantages` apply unchanged,
plus alignment diagnostics. Rollouts are sharded by prompt and each prompt is encoded once.

Usage:
    python rl/teacher/score_xtok.py --config cfg.yaml --rollout-dir CYCLE/rollouts \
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

from rl.gemma4.student import answer_mask_and_text_tokens
from rl.losses import completion_logits_only, selected_token_log_probs
from rl.runtime import append_jsonl, atomic_write_json, iter_jsonl, load_yaml, record_fingerprint, sha256_json
from rl.students import student_module
from rl.teacher.score import encode_teacher_prompt, teacher_identity
from rl.teacher.xtok_align import align_teacher_logprobs, single_chunk, student_char_ends, teacher_char_ends

logger = logging.getLogger(__name__)
TEACHER_SCHEMA = "opd_xtok_teacher_scores_v1"
ALIGNMENT_VERSION = "char_common_boundary_chunks_equal_share_v1"
TEACHER_END = "<|im_end|>"


def xtok_teacher_identity(config: Mapping[str, Any]) -> dict[str, Any]:
    """Teacher identity (weights + conditioning) + alignment version + student tokenizer hash."""

    identity = {
        "schema": "opd_xtok_teacher_identity_v1",
        "teacher": teacher_identity(config),
        "alignment": ALIGNMENT_VERSION,
        "student_tokenizer": student_module(config).student_tokenizer_fingerprint(config),
    }
    identity["fingerprint"] = sha256_json(identity)
    return identity


def align_record(
    rollout: Mapping[str, Any], student_tokenizer: Any, teacher_tokenizer: Any, stop_ids: set[int],
    mask_fn: Any = None,
) -> dict[str, Any]:
    """Prepare teacher ids and the alignment plan for one student completion (no model call).

    `mask_fn` is the student family's `answer_mask_and_text_tokens` (default: Gemma's).
    """

    ids = [int(t) for t in rollout["completion_token_ids"]]
    old = [float(v) for v in rollout["old_token_logprobs"]]
    mask, text_index, stopped = (mask_fn or answer_mask_and_text_tokens)(ids, student_tokenizer, stop_ids)
    text_ids = [ids[i] for i in text_index]
    plan: dict[str, Any] = {"mask": mask, "text_index": text_index, "stopped": stopped, "fallback": None}
    if text_ids:
        text, ends, clean = student_char_ends(student_tokenizer, text_ids)
        encoded = teacher_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        teacher_text_ids = list(encoded.input_ids)
        if not teacher_text_ids:
            raise ValueError("teacher tokenized a non-empty answer to nothing")
        t_ends, t_cuts = teacher_char_ends(encoded.offset_mapping, len(text))
        if teacher_tokenizer.decode(teacher_text_ids) != text or ends[-1] != len(text):
            plan["fallback"] = "decode_mismatch"
        plan.update(text=text, ends=ends, clean=clean, t_ends=t_ends, t_cuts=t_cuts, teacher_text_ids=teacher_text_ids)
    else:
        plan.update(text="", teacher_text_ids=[])
    end_id = teacher_tokenizer.convert_tokens_to_ids(TEACHER_END)
    plan["teacher_ids"] = plan["teacher_text_ids"] + ([int(end_id)] if stopped else [])
    plan["old"] = old
    return plan


def finish_record(plan: Mapping[str, Any], teacher_log_probs: Sequence[float]) -> dict[str, Any]:
    """Combine teacher log-probs with the plan into per-student-token teacher log-probs."""

    old = plan["old"]
    n_text = len(plan["teacher_text_ids"])
    text_lp = list(teacher_log_probs[:n_text])
    per_token = list(old)  # masked tokens: teacher := old (zero advantage)
    diag: dict[str, Any] = {"alignment_fallback": plan["fallback"], "answer_chars": len(plan["text"])}
    if plan["text_index"]:
        s_old = [old[i] for i in plan["text_index"]]
        if plan["fallback"] is None:
            aligned = align_teacher_logprobs(
                student_old_logprobs=s_old, student_ends=plan["ends"], student_clean=plan["clean"],
                teacher_logprobs=text_lp, teacher_ends=plan["t_ends"], teacher_cuts=plan["t_cuts"],
                text_length=len(plan["text"]),
            )
        else:
            aligned = single_chunk(s_old, text_lp)
        for slot, index in enumerate(plan["text_index"]):
            per_token[index] = aligned["teacher_token_logprobs"][slot]
        one_to_one = sum(
            1 for s, t in zip(aligned["chunk_student_tokens"], aligned["chunk_teacher_tokens"]) if s == 1 and t == 1
        )
        diag.update(
            chunks=aligned["chunks"],
            chunks_one_to_one=one_to_one,
            text_tokens_student=len(s_old),
            text_tokens_teacher=n_text,
            student_text_logprob=aligned["student_seq_logprob"],
            teacher_text_logprob=aligned["teacher_seq_logprob"],
        )
    else:
        diag.update(chunks=0, chunks_one_to_one=0, text_tokens_student=0, text_tokens_teacher=0,
                    student_text_logprob=0.0, teacher_text_logprob=0.0)
    if plan["stopped"]:
        per_token[-1] = float(teacher_log_probs[-1])
        diag["teacher_end_logprob"] = float(teacher_log_probs[-1])
        diag["student_end_logprob"] = float(old[-1])
    return {"teacher_token_logprobs": per_token, "answer_mask": plan["mask"], **diag}


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate alignment and teacher/student statistics over scored records."""

    if not records:
        return {"records": 0}
    tokens = sum(sum(r["answer_mask"]) for r in records)
    s_total = sum(sum(o for o, m in zip(r["old_token_logprobs"], r["answer_mask"]) if m) for r in records)
    t_total = sum(sum(t for t, m in zip(r["teacher_token_logprobs"], r["answer_mask"]) if m) for r in records)
    chunks = sum(r["chunks"] for r in records)
    deltas = [t - o for r in records for t, o, m in zip(r["teacher_token_logprobs"], r["old_token_logprobs"], r["answer_mask"]) if m]
    deltas.sort()
    return {
        "records": len(records),
        "answer_tokens": tokens,
        "student_logprob_mean": s_total / max(1, tokens),
        "teacher_logprob_mean": t_total / max(1, tokens),
        "reverse_kl_k1_mean": (s_total - t_total) / max(1, tokens),
        "delta_p05_p50_p95": [deltas[int(q * (len(deltas) - 1))] for q in (0.05, 0.5, 0.95)] if deltas else None,
        "delta_clip5_fraction": sum(abs(d) > 5.0 for d in deltas) / max(1, len(deltas)),
        "chunks_one_to_one_fraction": sum(r["chunks_one_to_one"] for r in records) / max(1, chunks),
        "student_tokens_per_chunk": sum(r["text_tokens_student"] for r in records) / max(1, chunks),
        "fallbacks": sum(1 for r in records if r["alignment_fallback"]),
        "stopped_fraction": sum(1 for r in records if "teacher_end_logprob" in r) / len(records),
        "teacher_end_logprob_mean": (
            sum(r["teacher_end_logprob"] for r in records if "teacher_end_logprob" in r)
            / max(1, sum(1 for r in records if "teacher_end_logprob" in r))
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

    config = load_yaml(args.config)
    teacher_cfg = config["opd"]["teacher"]
    if bool(teacher_cfg.get("think_first", False)):
        raise ValueError("think_first is not supported by the cross-tokenizer scorer")
    student_tokenizer = AutoTokenizer.from_pretrained(config["model"]["base_path"])
    processor = Qwen3OmniMoeProcessor.from_pretrained(teacher_cfg["base_path"])
    stop_ids = {int(i) for i in config["student"].get("stop_token_ids", [1, 106, 50])}
    mask_fn = student_module(config).answer_mask_and_text_tokens
    identity = xtok_teacher_identity(config)

    rollout_paths = sorted(p for p in Path(args.rollout_dir).glob("shard-*.jsonl") if not p.name.endswith(".errors.jsonl"))
    rollouts = sorted(iter_jsonl(rollout_paths), key=lambda r: (str(r["prompt_id"]), int(r["candidate_id"])))
    all_ids = sorted({str(r["prompt_id"]) for r in rollouts})
    if args.max_prompts > 0:
        all_ids = all_ids[: args.max_prompts]
    my_ids = {pid for index, pid in enumerate(all_ids) if index % args.num_shards == args.shard_index}
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    for record in rollouts:
        if str(record["prompt_id"]) in my_ids:
            by_prompt.setdefault(str(record["prompt_id"]), []).append(record)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    if output.exists():
        for record in iter_jsonl(output):
            if record.get("teacher_fingerprint") != identity["fingerprint"]:
                raise ValueError(f"stale teacher fingerprint in {output}")
            done_keys.add((str(record["prompt_id"]), int(record["candidate_id"])))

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
        attn_implementation=teacher_cfg.get("attn_implementation", "sdpa"),
        low_cpu_mem_usage=True,
        device_map=teacher_cfg.get("device_map", "auto"),
    )
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    logger.info("teacher loaded; %d prompts / %d rollouts in shard", len(by_prompt), sum(map(len, by_prompt.values())))

    written: list[dict[str, Any]] = []
    errors = 0
    started = time.time()
    with output.open("a", encoding="utf-8") as handle:
        for prompt_number, (pid, group) in enumerate(sorted(by_prompt.items()), 1):
            pending = [r for r in group if (pid, int(r["candidate_id"])) not in done_keys and r.get("completion_token_ids")]
            if not pending:
                continue
            try:
                encoded = encode_teacher_prompt(processor, group[0]["prompt"], config)
            except Exception:  # noqa: BLE001 - unscoreable prompt; its rollouts are dropped by the update
                errors += 1
                logger.exception("teacher prompt encoding failed for %s", pid)
                continue
            tail = str(encoded.pop("_template_tail"))
            use_aiv = bool(encoded.pop("use_audio_in_video"))
            encoded.pop("position_ids", None)
            encoded.pop("rope_deltas", None)
            prompt_length = int(encoded["input_ids"].shape[1])
            for rollout in pending:
                key = (pid, int(rollout["candidate_id"]))
                plan = align_record(rollout, student_tokenizer, processor.tokenizer, stop_ids, mask_fn=mask_fn)
                if not plan["teacher_ids"] or not any(plan["mask"]):
                    continue
                completion = torch.tensor([plan["teacher_ids"]], dtype=encoded["input_ids"].dtype)
                inputs = dict(encoded)
                inputs["input_ids"] = torch.cat([encoded["input_ids"], completion], dim=1)
                inputs["attention_mask"] = torch.cat(
                    [encoded["attention_mask"], torch.ones((1, completion.shape[1]), dtype=encoded["attention_mask"].dtype)], 1
                )
                moved = {
                    k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) and torch.is_floating_point(v)
                        else v.to(device) if torch.is_tensor(v) else v)
                    for k, v in inputs.items()
                }
                with torch.no_grad(), completion_logits_only(model, prompt_length, completion.shape[1]):
                    logits = model(**moved, use_audio_in_video=use_aiv).logits
                log_probs = selected_token_log_probs(logits, completion.to(logits.device))[0].float().cpu().tolist()
                del logits, moved
                if not all(math.isfinite(v) for v in log_probs):
                    raise AssertionError(f"non-finite teacher log-prob for {key}")
                result = finish_record(plan, log_probs)
                if len(result["teacher_token_logprobs"]) != len(rollout["completion_token_ids"]):
                    raise AssertionError(f"per-student-token teacher log-probs have the wrong length for {key}")
                body = {
                    "schema": TEACHER_SCHEMA,
                    "prompt_id": key[0],
                    "candidate_id": key[1],
                    "rollout_fingerprint": rollout["rollout_fingerprint"],
                    "policy_fingerprint": rollout["policy_fingerprint"],
                    "teacher_fingerprint": identity["fingerprint"],
                    "template_tail": tail,
                    "teacher_token_ids": plan["teacher_ids"],
                    "teacher_raw_logprobs": log_probs,
                    **result,
                }
                body["record_fingerprint"] = record_fingerprint(body)
                append_jsonl(handle, body)
                handle.flush()
                written.append({**body, "old_token_logprobs": rollout["old_token_logprobs"]})
            if prompt_number <= 3 or prompt_number % 25 == 0:
                logger.info(
                    "prompts %d/%d %.0fs tail=%r summary=%s",
                    prompt_number, len(by_prompt), time.time() - started, tail[-40:], json.dumps(summarize(written)),
                )
    summary = {
        "complete": True,
        "teacher_identity": identity,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "prompts": len(by_prompt),
        "prompt_encoding_errors": errors,
        "scored_this_run": len(written),
        "seconds": time.time() - started,
        "summary_this_run": summarize(written),
    }
    atomic_write_json(Path(args.done), summary)
    logger.info("xtok teacher shard done: %s", json.dumps(summary["summary_this_run"]))
    return summary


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
