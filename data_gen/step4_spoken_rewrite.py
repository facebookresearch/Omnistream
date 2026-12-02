#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 4: spoken-style rewriting of every question that will be synthesized.

Each eligible turn (a user request of a video conversation, including questions that were first written as typed
text) is rewritten into a natural spoken request by an instruction-tuned LLM (gpt-oss-20b, temperature 0.7),
conditioned on the dataset, question type, language, a speaking STYLE (one of six, drawn from the request key) and a
suggested EMOTION (per question type). The prompt requires every fact, count, name, negation and temporal relation,
the viewpoint and any quoted speech to be preserved and numbers / symbols to become pronounceable words; the model
returns a rewritten question and answer plus a slightly more verbal `spoken_question` for TTS.

Checks (fail closed to the original question):
  * the response must parse and keep every required field, the language and each quoted span;
  * discourse markers are re-balanced over all rewritten turns (none 40%, hesitation filler 30%, "So" 10%,
    "Wait" / "Oh" / "Hey" / "Okay" 5% each, matched to the emotion) so the requests do not all open alike;
  * a meaning-equivalence judge (temperature 0) compares the spoken text (marker included) with the original question
    given the earlier questions of the conversation; a failed or unparsable verdict keeps the original question
    (with its marker).

Not rewritten: audio-only dialogues (their user turns were written as speech), proactive / silent turns, turns with
unintelligible text, and turns whose QA says `meta.rewrite: false` (template questions that are already spoken style).

Output `${OMNISTREAM_WORKSPACE}/data/step4_spoken_rewrite/conversations.jsonl`: step-3 conversations with per turn
`spoken_text` (exact TTS text), `style`, `emotion` and `rewrite` (status, rewritten question / answer, marker, judge
verdict, `fallback_texts` for re-synthesis in step 5). The turn's `question` stays the conversation question; for
the builders in `replace_answer_builders` the accepted conversational answer replaces `answer`.

Stages: `rewrite` and `judge` call the LLM (sharded by request key, resumable); `finalize` writes the output. The
marker balance is global, so `judge` and `finalize` need every rewrite response.

Usage:
    python -m data_gen.step4_spoken_rewrite --config configs/data/omnistream_instruct.yaml [--stage all]
        [--shard 0 --num_shards 1] [--limit N] [--dry_run]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from omnistream import config as config_lib
from omnistream import io, paths
from data_gen import verify as V
from omnistream.llm import extract_json
from data_gen.sources import load_prompt, merged, parallel_resumable

STEP = "step4_spoken_rewrite"

# Defaults of the `step4:` config section (paper step 4); unknown keys are an error.
DEFAULTS: dict[str, Any] = {
    "input": "step3_conversation/conversations.jsonl",  # relative to ${OMNISTREAM_WORKSPACE}/data
    "llm": "generator",           # endpoint name under `llm:` (gpt-oss-20b)
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 512,
    "reasoning_effort": "low",
    "judge": True,                # meaning-equivalence check of the spoken text
    "judge_temperature": 0.0,
    "judge_attempts": 3,
    "workers": 64,
    # Builders whose accepted conversational answer replaces the reference answer; dialogue references (md/sg) were
    # verified as written and stay unchanged, as do the answers of `keep_answer_generators` (Ego4D video windows:
    # only their typed questions were re-realized as speech).
    "replace_answer_builders": ["chronological", "single"],
    "keep_answer_generators": ["video_windows"],
}

PROMPT_VERSION = "conversation_rewrite_v2"  # salt of the request key
STYLES = ("casual and direct", "brief and conversational", "thoughtful but concise", "natural spoken question",
          "friendly and matter-of-fact", "lightly hesitant when appropriate")
EMOTIONS = {"sound": "curious", "who_speaks": "curious", "temporal": "thoughtful", "recall": "thoughtful",
            "verify": "concerned", "negative": "concerned", "count": "matter_of_fact", "spatial": "curious",
            "object": "curious", "identify": "curious", "howto": "neutral", "paralinguistic": "curious"}
VALID_EMOTIONS = {"neutral", "curious", "thoughtful", "concerned", "urgent", "matter_of_fact"}

# Discourse-marker balance over all rewritten requests.
VALID_REWRITE_STATUSES = {"accepted", "fallback_original"}
TARGET_WEIGHTS = {"none": 0.40, "filler": 0.30, "so": 0.10, "wait": 0.05, "oh": 0.05, "hey": 0.05, "okay": 0.05}
PREFERENCE_BY_EMOTION = {
    "thoughtful": ("filler", "none", "so", "okay", "oh", "hey", "wait"),
    "curious": ("filler", "oh", "hey", "none", "so", "okay", "wait"),
    "concerned": ("filler", "wait", "hey", "none", "oh", "so", "okay"),
    "urgent": ("wait", "filler", "hey", "oh", "none", "so", "okay"),
    "matter_of_fact": ("none", "so", "okay", "filler", "oh", "hey", "wait"),
    "neutral": ("none", "okay", "so", "filler", "oh", "hey", "wait"),
}
ENGLISH_PREFIXES = {"filler": ("Hmm, ", "Um, ", "Uh, "), "so": ("So, ",), "wait": ("Wait, ",), "oh": ("Oh, ",),
                    "hey": ("Hey, ",), "okay": ("Okay, ",)}
CHINESE_PREFIXES = {"filler": ("嗯，", "呃，", "额，"), "so": ("那，",), "wait": ("等等，",), "oh": ("哦，",),
                    "hey": ("欸，",), "okay": ("好，",)}
ENGLISH_MARKER_RE = re.compile(r"^\s*(?:so|hmm|hm|um|uh|oh+|hey|wait|okay|well)[,\.\s!?…-]+", re.I)
CHINESE_MARKER_RE = re.compile(r"^\s*(?:嗯|呃|额|啊|哦|欸|诶|等等|好|那|这个)[，,。\.\s!\?…-]*")


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return merged(DEFAULTS, cfg.get("step4"), "step4")


# ================================================================================================================
# Requests and response validation
# ================================================================================================================

def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[一-鿿]", text or ""))


def eligible(turn: dict[str, Any], conv: dict[str, Any]) -> tuple[bool, str]:
    """Whether a turn is rewritten, else the skip status."""
    if conv.get("kind") == "audio_only":
        return False, "skip_audio_only"
    if (turn.get("meta") or {}).get("rewrite") is False or (conv.get("meta") or {}).get("rewrite") is False:
        return False, "skip_written_as_spoken"
    if turn.get("mode", "reactive") != "reactive":
        return False, f"skip_{turn.get('mode') or 'unknown'}"
    if not str(turn.get("question") or "").strip():
        return False, "skip_missing_question"
    if not str(turn.get("answer") or "").strip():
        return False, "skip_missing_answer"
    if re.search(r"\*?unintelligible\*?", f"{turn.get('question') or ''} {turn.get('answer') or ''}", re.I):
        return False, "skip_unreadable_text"
    return True, "eligible"


def turn_rows(convs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per eligible turn: the fields of the request key plus the earlier questions (judge context)."""
    rows = []
    for conv in convs:
        meta = conv.get("meta") or {}
        for j, turn in enumerate(conv["turns"]):
            if not eligible(turn, conv)[0]:
                continue
            rows.append({"id": f"{conv['conv_id']}#{j}", "source": meta.get("dataset") or "",
                         "need_type": turn.get("skill") or "", "lang": (turn.get("meta") or {}).get("lang") or "en",
                         "decision_type": "reactive", "question_text": turn["question"], "gold_answer": turn["answer"],
                         "context": [t.get("question") or "" for t in conv["turns"][:j]]})
    return rows


def rewrite_key(row: dict[str, Any]) -> str:
    """Stable key of one (dataset, question type, language, question, answer) request."""
    payload = json.dumps([PROMPT_VERSION, row.get("source"), row.get("need_type"), row.get("lang"),
                          row.get("question_text"), row.get("gold_answer")], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_requests(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    template = load_prompt("step4_rewrite")
    requests: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row["rewrite_key"] = rewrite_key(row)
        if key in requests:
            continue
        values = {"source": str(row["source"]), "need_type": str(row["need_type"]), "lang": str(row["lang"] or "en"),
                  "style": STYLES[int(key[:8], 16) % len(STYLES)],
                  "emotion": EMOTIONS.get(str(row["need_type"]), "neutral"), "question": str(row["question_text"]),
                  "answer": str(row["gold_answer"])}
        requests[key] = {"rewrite_key": key, **values, "default_emotion": values["emotion"],
                         "prompt": template.format(**values)}
    return requests


def normalize_response(request: dict[str, Any], payload: Any) -> dict[str, Any]:
    """Validate one rewrite response; any failure falls back to the original question and answer."""
    failure = ""
    if not isinstance(payload, dict):
        failure, payload = "missing_json_object", {}
    question = str(payload.get("question") or "").strip()
    answer = str(payload.get("answer") or "").strip()
    spoken = str(payload.get("spoken_question") or "").strip()
    emotion = str(payload.get("emotion") or request["default_emotion"]).strip().lower()
    if not question or not answer or not spoken:
        failure = failure or "empty_required_field"
    before_chinese = str(request.get("lang") or "").lower().startswith("zh") or contains_chinese(request["question"])
    if before_chinese != contains_chinese(question) or before_chinese != contains_chinese(spoken):
        failure = failure or "language_changed"
    for quote in re.findall(r'"([^"]+)"', request["question"]):
        if quote not in question or quote not in spoken:
            failure = failure or "quoted_speech_changed"
            break
    for quote in re.findall(r'"([^"]+)"', request["answer"]):
        if quote not in answer:
            failure = failure or "quoted_answer_changed"
            break
    if contains_chinese(request["answer"]) and not contains_chinese(answer):
        failure = failure or "answer_language_changed"
    if emotion not in VALID_EMOTIONS:
        emotion = request["default_emotion"]
    if failure:
        question, answer, spoken = request["question"], request["answer"], request["question"]
    return {"rewrite_key": request["rewrite_key"], "status": "fallback_original" if failure else "accepted",
            "failure": failure, "question": question, "answer": answer, "spoken_question": spoken, "emotion": emotion}


def generate_one(client: Any, request: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    try:
        text = client.chat([{"role": "user", "content": request["prompt"]}], temperature=st["temperature"],
                           top_p=st["top_p"], max_tokens=st["max_tokens"],
                           extra_body={"chat_template_kwargs": {"reasoning_effort": st["reasoning_effort"]}})
        return normalize_response(request, extract_json(text))
    except Exception as error:  # noqa: BLE001 - kept as a fallback, retried by the next run
        result = normalize_response(request, None)
        result["failure"] = f"backend_error:{error!r}"[:300]
        return result


# ================================================================================================================
# Discourse-marker balance
# ================================================================================================================

def _rw(row: dict[str, Any]) -> dict[str, Any]:
    return row.setdefault("meta", {}).setdefault("rewrite", {})


def _stable_int(row: dict[str, Any], salt: str = "") -> int:
    payload = json.dumps([salt, row.get("source"), row.get("id"), row.get("need_type"), row.get("question_text"),
                          _rw(row).get("tts_text")], ensure_ascii=False, separators=(",", ":"))
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest(), 16)


def _target_counts(total: int) -> dict[str, int]:
    raw = {k: total * w for k, w in TARGET_WEIGHTS.items()}
    counts = {k: int(v) for k, v in raw.items()}
    order = sorted(raw, key=lambda k: (raw[k] - counts[k], k), reverse=True)
    for k in order[:total - sum(counts.values())]:
        counts[k] += 1
    return counts


def strip_marker(text: str) -> str:
    """Remove leading discourse markers from a spoken request."""
    stripped, previous = text.strip(), None
    while previous != stripped:
        previous = stripped
        stripped = ENGLISH_MARKER_RE.sub("", stripped, count=1).strip()
        stripped = CHINESE_MARKER_RE.sub("", stripped, count=1).strip()
    return stripped


def _first_alpha(text: str, upper: bool) -> str:
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + (ch.upper() if upper else ch.lower()) + text[i + 1:]
    return text


def prefix_case(text: str, chinese: bool = False) -> str:
    """Lower-case the first English word after a discourse marker."""
    return text if chinese or not text else _first_alpha(text, upper=False)


def rebalance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Assign one marker bucket per row (global target counts, emotion preference) and rewrite `tts_text`."""
    rows = [r for r in rows if r.get("decision_type") == "reactive" and _rw(r).get("status") in VALID_REWRITE_STATUSES
            and str(_rw(r).get("tts_text") or r.get("question_text") or "").strip()]
    remaining = _target_counts(len(rows))
    buckets: dict[int, str] = {}
    for index in sorted(range(len(rows)), key=lambda i: _stable_int(rows[i], "assign")):
        emotion = str(_rw(rows[index]).get("emotion") or "neutral")
        for bucket in PREFERENCE_BY_EMOTION.get(emotion, PREFERENCE_BY_EMOTION["neutral"]) + tuple(TARGET_WEIGHTS):
            if remaining.get(bucket, 0) > 0:
                buckets[index] = bucket
                remaining[bucket] -= 1
                break
    counts: collections.Counter = collections.Counter()
    for index, row in enumerate(rows):
        rw = _rw(row)
        base = strip_marker(str(rw.get("tts_text") or row.get("question_text") or ""))
        chinese = str(row.get("lang") or "").lower().startswith("zh") or contains_chinese(base)
        bucket = buckets[index]
        prefix = ""
        if bucket != "none":
            choices = (CHINESE_PREFIXES if chinese else ENGLISH_PREFIXES)[bucket]
            prefix = choices[_stable_int(row, f"prefix:{bucket}") % len(choices)]
        base = prefix_case(base, chinese) if prefix else (base if chinese or not base else _first_alpha(base, True))
        rw.update({"tts_text": f"{prefix}{base}".strip(), "marker_bucket": bucket, "marker_prefix": prefix.strip()})
        counts[bucket] += 1
    return {"eligible_rows": len(rows), "marker_buckets": dict(counts)}


# ================================================================================================================
# Meaning-equivalence judge and final text
# ================================================================================================================

def judge_key(question: str, spoken: str, answer: str, context: str) -> str:
    return hashlib.sha1("|".join(["judge_v1", question, spoken, answer, context]).encode()).hexdigest()[:24]


def judge_one(client: Any, request: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
    last = ""
    for _ in range(st["judge_attempts"]):
        try:
            text = client.chat([{"role": "user", "content": request["prompt"]}], temperature=st["judge_temperature"],
                               max_tokens=st["max_tokens"])
            obj = extract_json(text)
            if isinstance(obj, dict) and isinstance(obj.get("same"), bool):
                return {"key": request["key"], "same": obj["same"], "reason": str(obj.get("reason", ""))[:200]}
            last = "unparsable"
        except Exception as error:  # noqa: BLE001
            last = f"backend_error:{error!r}"[:300]
    return {"key": request["key"], "same": None, "reason": "", "failure": last}


def marked_rows(rows: list[dict[str, Any]], responses: dict[str, dict[str, Any]]) -> tuple[list[dict], dict]:
    """Rows with their rewrite applied (spoken text only) and markers re-balanced."""
    out = []
    for row in rows:
        x = responses.get(row["rewrite_key"]) or {
            "status": "missing_response", "question": row["question_text"], "answer": row["gold_answer"],
            "spoken_question": row["question_text"], "emotion": EMOTIONS.get(row["need_type"], "neutral"),
            "failure": "missing"}
        status = x["status"] if x["status"] in VALID_REWRITE_STATUSES else "fallback_original"
        out.append({**row, "question_text": x["question"],
                    "meta": {"rewrite": {"status": status, "failure": x.get("failure", ""),
                                         "tts_text": x["spoken_question"], "emotion": x["emotion"],
                                         "question": x["question"], "answer": x["answer"]}}})
    return out, rebalance(out)


def judge_requests(rows: list[dict[str, Any]], marked: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    template = load_prompt("step4_meaning_judge")
    requests = {}
    for row, m in zip(rows, marked):
        rw = m["meta"]["rewrite"]
        if rw["status"] != "accepted":
            continue
        ctx = "\n".join(f"- {q}" for q in row["context"]) or "(none)"
        key = row["judge_key"] = judge_key(row["question_text"], rw["tts_text"], row["gold_answer"], ctx)
        if key not in requests:
            requests[key] = {"key": key, "prompt": template.format(context=ctx, question=row["question_text"],
                                                                   answer=row["gold_answer"], spoken=rw["tts_text"])}
    return requests


def final_text(row: dict[str, Any], marked: dict[str, Any], verdict: dict[str, Any] | None,
               use_judge: bool) -> dict[str, Any]:
    """The text step 5 synthesizes, its provenance and the fallback wordings (marker-free, then the original)."""
    rw = marked["meta"]["rewrite"]
    prefix = rw.get("marker_prefix", "")
    original = (f"{prefix} {prefix_case(row['question_text'])}" if prefix else row["question_text"]).strip()
    verdict = verdict or {}
    if rw["status"] != "accepted":
        source, text = "rewrite_fallback_original", original
    elif not use_judge or verdict.get("same") is True:
        source, text = "rewrite", rw["tts_text"]
    elif verdict.get("same") is False:
        source, text = "judge_fallback_original", original
    else:
        source, text = "judge_error_fallback_original", original
    cands = [strip_marker(text), row["question_text"]]
    cands = [c for i, c in enumerate(cands) if c and c != text and c not in cands[:i]]
    return {"spoken_text": text, "text_source": source, "fallback_texts": cands}


# ================================================================================================================
# Stages
# ================================================================================================================

def _run_requests(requests: list[dict[str, Any]], key: str, work: Path, stem: str, shard: int, num_shards: int,
                  fn: Callable[[dict], dict], workers: int) -> None:
    """Resumable parallel LLM calls; results recorded with a backend error are retried once per run."""
    have = V.cached_results(work, stem, key)
    retry = {k for k, r in have.items() if str(r.get("failure", "")).startswith("backend_error")}
    out = work / f"{stem}{V.shard_tag(shard, num_shards)}.jsonl"
    if retry and out.exists():
        io.write_jsonl(out, [r for r in io.read_jsonl(out) if r[key] not in retry])
    todo = [r for r in requests if r[key] not in have or r[key] in retry]
    print(f"[{stem}] {len(requests)} requests, {len(todo)} to run", flush=True)
    if todo:
        parallel_resumable(todo, key, out, fn, workers)


def _mine(keys: list[str], shard: int, num_shards: int) -> set[str]:
    return {k for k in keys if num_shards <= 1 or int(k[:16], 16) % num_shards == shard}


def _client(cfg: dict[str, Any], st: dict[str, Any]) -> Any:
    from omnistream import llm

    return llm.client(cfg["llm"][st["llm"]])


def run(cfg: dict[str, Any], stage: str, shard: int = 0, num_shards: int = 1, limit: int = 0, dry_run: bool = False,
        client: Any = None) -> dict[str, Any] | None:
    st = settings(cfg)
    work = paths.data_dir(STEP)
    in_path = paths.workspace() / "data" / st["input"]
    convs = list(io.read_jsonl(in_path))
    if limit:
        convs = convs[:limit]
    rows = turn_rows(convs)
    requests = build_requests(rows)
    print(f"[step4] {len(convs)} conversations, {len(rows)} eligible turns, {len(requests)} unique requests",
          flush=True)
    if dry_run:
        if requests:
            print(next(iter(requests.values()))["prompt"])
        return None
    if stage in ("all", "rewrite"):
        mine = _mine(list(requests), shard, num_shards)
        client = client or _client(cfg, st)
        _run_requests([r for k, r in sorted(requests.items()) if k in mine], "rewrite_key", work, "rewrite_responses",
                      shard, num_shards, lambda r: generate_one(client, r, st), st["workers"])
    if stage == "rewrite" or (stage == "all" and num_shards > 1):
        return None
    responses = V.cached_results(work, "rewrite_responses", "rewrite_key")
    missing = [k for k in requests if k not in responses]
    if missing:
        raise RuntimeError(f"{len(missing)} rewrite requests have no response yet; run --stage rewrite on every shard")
    marked, markers = marked_rows(rows, responses)
    jreqs = judge_requests(rows, marked) if st["judge"] else {}
    if stage in ("all", "judge") and jreqs:
        mine = _mine(list(jreqs), shard, num_shards)
        client = client or _client(cfg, st)
        _run_requests([r for k, r in sorted(jreqs.items()) if k in mine], "key", work, "judge_responses", shard,
                      num_shards, lambda r: judge_one(client, r, st), st["workers"])
    if stage == "judge" or (stage == "all" and num_shards > 1):
        return None
    verdicts = V.cached_results(work, "judge_responses", "key")
    missing = [k for k in jreqs if k not in verdicts]
    if missing:
        raise RuntimeError(f"{len(missing)} judge requests have no verdict yet; run --stage judge on every shard")
    return finalize(convs, rows, marked, verdicts, st, work, markers)


def finalize(convs: list[dict[str, Any]], rows: list[dict[str, Any]], marked: list[dict[str, Any]],
             verdicts: dict[str, dict[str, Any]], st: dict[str, Any], work: Path,
             markers: dict[str, Any]) -> dict[str, Any]:
    by_id = {row["id"]: (row, m) for row, m in zip(rows, marked)}
    stats: collections.Counter = collections.Counter()
    for conv in convs:
        meta = conv.get("meta") or {}
        for j, turn in enumerate(conv["turns"]):
            hit = by_id.get(f"{conv['conv_id']}#{j}")
            if hit is None:
                status = eligible(turn, conv)[1]
                turn.update({"spoken_text": str(turn.get("question") or ""), "style": "",
                             "emotion": (turn.get("meta") or {}).get("emotion") or "neutral",
                             "rewrite": {"status": status}})
                stats[status] += 1
                continue
            row, m = hit
            rw = m["meta"]["rewrite"]
            verdict = verdicts.get(row.get("judge_key", "")) if rw["status"] == "accepted" else None
            text = final_text(row, m, verdict, st["judge"])
            style = STYLES[int(row["rewrite_key"][:8], 16) % len(STYLES)]
            turn.update({"spoken_text": text["spoken_text"], "style": style, "emotion": rw["emotion"],
                         "rewrite": {"status": rw["status"], "failure": rw.get("failure", ""),
                                     "question": rw["question"], "answer": rw["answer"],
                                     "marker_bucket": rw.get("marker_bucket"), "marker_prefix": rw.get("marker_prefix"),
                                     "judge_same": (verdict or {}).get("same"),
                                     "judge_reason": (verdict or {}).get("reason", ""),
                                     "text_source": text["text_source"], "fallback_texts": text["fallback_texts"],
                                     "original_answer": turn["answer"]}})
            if rw["status"] == "accepted" and meta.get("builder") in st["replace_answer_builders"] \
                    and meta.get("generator") not in st["keep_answer_generators"]:
                turn["answer"] = rw["answer"]
            stats[text["text_source"]] += 1
    io.write_jsonl(work / "conversations.jsonl", convs)
    report = {"conversations": len(convs), "eligible_turns": len(rows), "text_source": dict(stats), **markers}
    (work / "conversations.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "rewrite", "judge", "finalize"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N conversations")
    ap.add_argument("--dry_run", action="store_true", help="print counts and one prompt; no LLM calls, no outputs")
    a = ap.parse_args(argv)
    if not 0 <= a.shard < a.num_shards:
        ap.error("--shard must be in [0, --num_shards)")
    run(config_lib.load(a.config), a.stage, a.shard, a.num_shards, a.limit, a.dry_run)


if __name__ == "__main__":
    main()
