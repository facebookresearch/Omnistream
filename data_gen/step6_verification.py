#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paper step 6: verification of the spoken conversations (data pipeline; Appendix "Data verification").

Every turn gets a weighted quality score (`data_gen.verify.SCORE_WEIGHTS`) from rule-based gates, cross-model
answer verification and the reliability prior of its annotation source; low-scoring turns are dropped (tiers gold >=
0.85, silver >= 0.75, train_only >= 0.65 are kept). Conversation-level checks cover cross-turn consistency.

Checks (all in `data_gen/verify.py`):
1. rule gates on the QA record behind each turn (evidence ends before the question time, proactive / silent windows,
   answer type, silent windows >= 10 s from positive events);
2. LLM judge (gpt-oss-20b): grounding, uniqueness, naturalness, taxonomy ratings replace the score priors;
3. cross-model answer verification for LLM-written questions not verified at generation: the other model answers from
   the captions up to the question time, the turn is dropped unless both answers agree;
4. frame check (Ego-Exo4D): a vision-language model compares contact sheets of the window with the answer; only
   contradicted turns are dropped, and the run refuses to publish below 95 % judged coverage;
5. cross-turn consistency of multi-turn conversations whose follow-ups were rewritten in step 3: every turn is
   re-answered from the facts up to its own moment plus the earlier dialogue; the longest agreeing prefix (>= 2 turns)
   is kept;
6. audio-only conversations: every reference assistant turn is judged against the conversation and its standing
   instructions; a failing turn drops the conversation unless a verified prefix may be kept;
7. exo audit: >= 30 sampled exo turns judged against frames, caption and answer support >= 0.80, else no output.
A dropped turn also drops the turns that depend on it (`depends_on`). The strict second judge of the Ego4D
video-window QA runs in step 2 (data_gen/sources/ego4d.py) with the shared rules of data_gen/verify.py.

Inputs (`step6.inputs`, relative to ${OMNISTREAM_WORKSPACE}/data): step-5 conversations, step-2 QA, step-1 sources
and timelines. Work files in ${OMNISTREAM_WORKSPACE}/data/step6_verification/: `qa_checks*.jsonl`,
`frame_checks*.jsonl`, `conversations*.jsonl` (every conversation with per-turn `scores, score, quality, keep,
drop_reason`), `exo_audit.jsonl`. Output (written once every gate passes): `verified.jsonl` (kept conversations with
their kept turns, the Source record under `source`; multi-turn video turns carry the stream `facts` up to their
moment) and `report.json`.

Usage:
    python -m data_gen.step6_verification --config configs/data/omnistream_instruct.yaml [--limit N] [--dry_run]
        [--shard i --num_shards n]   # shards run checks only; a final run without --num_shards publishes
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import threading
from pathlib import Path
from typing import Any

from omnistream import config as config_lib
from omnistream import io, paths
from data_gen import sources as S
from data_gen import verify as V

STEP = "step6_verification"

# Defaults of the `step6:` config section; unknown keys are an error. Weights and tier thresholds of the quality
# score are module constants of data_gen/verify.py (shared with step 2's generation-time gates).
DEFAULTS: dict[str, Any] = {
    # Inputs, relative to ${OMNISTREAM_WORKSPACE}/data (globs allowed).
    "inputs": {
        "conversations": ["step5_speech_mixing/conversations.jsonl"],
        "qa": ["step2_qa/qa.jsonl"],
        "sources": ["step1_annotation/sources*.jsonl"],
        "timelines": ["step1_annotation/timelines*.jsonl"],
    },
    # Quality tiers that stay in the data (train_only = training only, never OmniStream-Bench).
    "keep_tiers": ["gold", "silver", "train_only"],
    # Concurrent LLM / VLM requests.
    "workers": 32,
    # Causal context of a question: 90 s, moved back to the evidence start (at most 240 s) as in the export window.
    "context_s": 90.0,
    "max_context_s": 240.0,
    "judge": {"enabled": True, "llm": "generator", "temperature": 0.0, "max_tokens": 80},
    # Verifier = the first listed endpoint whose model differs from the question's writer.
    "cross_model": {"enabled": True, "llms": ["verifier", "generator"], "max_tokens": 2048},
    "cross_turn": {"enabled": True, "llms": ["verifier", "generator"], "min_turns": 2, "max_tokens": 4096},
    "audio_only": {"enabled": True, "llm": "generator", "max_tokens": 3000},
    "frame_check": {"enabled": True, "llm": "caption_verifier", "datasets": ["egoexo4d"], "min_coverage": 0.95,
                    "max_tokens": 512},
    "exo_audit": {"enabled": True, "llm": "caption_verifier", "n": 50, "min_judged": 30, "min_answer_supported": 0.80,
                  "min_caption_supported": 0.80, "seed": 20261017, "max_tokens": 512},
}


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """`step6:` merged over DEFAULTS (nested; unknown keys raise)."""
    def walk(defaults: dict[str, Any], given: Any, where: str) -> dict[str, Any]:
        out = S.merged(defaults, given, where)
        for key, value in defaults.items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key] = walk(value, (given or {}).get(key), f"{where}.{key}")
        return out

    return walk(DEFAULTS, cfg.get("step6"), "step6")


# ======================================================================================================================
# Inputs
# ======================================================================================================================

class Data:
    """Conversations of this shard plus the QA, Source and timeline records they reference."""

    def __init__(self, st: dict[str, Any], args: argparse.Namespace) -> None:
        inp = st["inputs"]
        convs = [c for c in V.workspace_rows(inp["conversations"]) if c.get("conv_id") and c.get("turns")]
        convs = io.shard(convs, args.shard, args.num_shards)
        self.convs = convs[: args.limit] if args.limit else convs
        sids = {c["source_id"] for c in self.convs}

        def mine(row: dict[str, Any]) -> bool:
            return row.get("source_id") in sids

        self.qa = {r["qa_id"]: r for r in V.workspace_rows(inp["qa"], mine) if r.get("qa_id")}
        self.sources = {s["source_id"]: s for s in V.workspace_rows(inp["sources"], mine)}
        self.events = {t["source_id"]: t.get("events") or [] for t in V.workspace_rows(inp["timelines"], mine)}
        self.positives: dict[str, list[float]] = collections.defaultdict(list)
        for qa in self.qa.values():
            if qa.get("mode") != "silent":
                self.positives[qa["source_id"]].append(float(qa.get("question_time_s") or 0.0))

    def source(self, conv: dict[str, Any]) -> dict[str, Any]:
        """The conversation's Source record (step-3 media meta fills fields a missing record would hold)."""
        meta = conv.get("meta") or {}
        src = dict(self.sources.get(conv["source_id"]) or {"source_id": conv["source_id"], "meta": {}})
        for key in ("dataset", "view", "video_path", "audio_path", "duration_s"):
            if src.get(key) in (None, "") and meta.get(key) not in (None, ""):
                src[key] = meta[key]
        if not src.get("view") and conv.get("kind") == "audio_only":
            src["view"] = "audio_only"
        return src


def turn_qa(turn: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
    """QA record of one turn for the gates and the score: the step-2 record with the turn's own question time,
    evidence and (possibly recomputed) answer; previous scores are discarded."""
    qa = {k: v for k, v in (record or {}).items() if k not in ("subscores", "score", "quality")}
    qa["meta"] = dict(qa.get("meta") or {})
    qa["question"] = turn.get("question_written") or qa.get("question") or turn.get("question") or ""
    for key in ("answer", "question_time_s", "evidence", "skill", "mode", "task_family"):
        if turn.get(key) is not None:
            qa[key] = turn[key]
    if qa.get("mode") in S.ANSWER_TYPE and not qa.get("answer_type"):
        qa["answer_type"] = S.ANSWER_TYPE[qa["mode"]]
    return qa


def verified(qa: dict[str, Any]) -> bool:
    return (qa.get("meta") or {}).get("verified") in (True, "correct", "yes", "pass")


# QA meta fields that record a model check at generation time (cross-model verification, independent solver,
# strict judge); such questions are not re-answered again here.
GENERATION_CHECKS = ("solver_answer", "verify_model", "strict_judge", "support_judge")


def checked_at_generation(qa: dict[str, Any]) -> bool:
    meta = qa.get("meta") or {}
    return verified(qa) or any(meta.get(k) for k in GENERATION_CHECKS)


def writer_model(qa: dict[str, Any]) -> str:
    meta = qa.get("meta") or {}
    return meta.get("gen_model") or meta.get("generator_model") or meta.get("model") or ""


def answer_time(qa: dict[str, Any]) -> float:
    """Moment of the reply: the question time, or the alert onset of a proactive turn."""
    if qa.get("mode") == "proactive" and qa.get("answer_window"):
        return float(qa["answer_window"][0])
    return float(qa.get("question_time_s") or 0.0)


# ======================================================================================================================
# Checks
# ======================================================================================================================

class Checker:
    """Runs the checks of one step-6 invocation (clients are created lazily, once per endpoint name)."""

    def __init__(self, cfg: dict[str, Any], st: dict[str, Any], data: Data) -> None:
        self.cfg, self.st, self.data = cfg, st, data
        self._clients: dict[str, Any] = {}
        self._lock = threading.Lock()

    def client(self, name: str) -> Any:
        from omnistream.llm import client as make_client

        with self._lock:
            if name not in self._clients:
                spec = (self.cfg.get("llm") or {}).get(name)
                if not spec:
                    raise KeyError(f"llm endpoint {name!r} is not configured (llm: section)")
                self._clients[name] = make_client(spec)
            return self._clients[name]

    def context_start(self, qa: dict[str, Any]) -> float:
        t = float(qa.get("question_time_s") or 0.0)
        return V.window_start(t, qa.get("evidence"), self.st["context_s"], self.st["max_context_s"])[0]

    # --- turn-level QA checks (judge, cross-model) ---------------------------------------------------------------

    def cross_applies(self, qa: dict[str, Any], view: str, events: list[dict[str, Any]]) -> bool:
        """LLM-written reactive questions without a model check at generation, on ego / exo footage with captions."""
        return (self.st["cross_model"]["enabled"] and qa.get("origin") == "llm" and not checked_at_generation(qa)
                and qa.get("mode", "reactive") == "reactive" and view in V.VIEW_PROMPT and bool(events))

    def qa_jobs(self) -> list[dict[str, Any]]:
        """Model checks of the video turns backed by a step-2 QA record that pass the rule gates."""
        jobs: dict[str, dict[str, Any]] = {}
        for conv in self.data.convs:
            if conv.get("kind") == "audio_only":
                continue
            view = self.data.source(conv).get("view") or ""
            for turn in conv["turns"]:
                qid = turn.get("qa_id")
                if qid and qid in self.data.qa and qid not in jobs:
                    qa = turn_qa(turn, self.data.qa[qid])
                    if not V.deterministic_verifier(qa, self.data.positives.get(conv["source_id"])):
                        jobs[qid] = {"qa_id": qid, "qa": qa, "view": view, "source_id": conv["source_id"]}
        return list(jobs.values())

    def check_qa(self, job: dict[str, Any]) -> dict[str, Any]:
        st, qa, view = self.st, job["qa"], job["view"]
        events = self.data.events.get(job["source_id"], [])
        res: dict[str, Any] = {"qa_id": job["qa_id"]}
        if st["judge"]["enabled"]:
            res["judge"] = V.judge_subscores(self.client(st["judge"]["llm"]), qa, st["judge"]["temperature"],
                                             st["judge"]["max_tokens"])
        if self.cross_applies(qa, view, events):
            t = float(qa.get("question_time_s") or 0.0)
            facts = V.render_facts(events, self.context_start(qa), t)
            client = V.pick_verifier([self.client(n) for n in st["cross_model"]["llms"]], writer_model(qa))
            status, solver = V.reanswer(client, qa["question"], qa.get("answer") or "", facts, view,
                                        st["cross_model"]["max_tokens"])
            res["cross"] = {"status": status, "solver_answer": solver, "model": client.model}
        return res

    # --- frame check -------------------------------------------------------------------------------------------

    def frame_jobs(self) -> list[dict[str, Any]]:
        fc = self.st["frame_check"]
        if not fc["enabled"]:
            return []
        jobs: dict[str, dict[str, Any]] = {}
        for conv in self.data.convs:
            src = self.data.source(conv)
            if src.get("dataset") not in fc["datasets"] or conv.get("kind") == "audio_only":
                continue
            for turn in conv["turns"]:
                qid = turn.get("qa_id")
                if not qid or qid not in self.data.qa or qid in jobs:
                    continue
                qa = turn_qa(turn, self.data.qa[qid])
                if qa.get("mode") == "silent":
                    continue
                jobs[qid] = {"qa_id": qid, "video": src.get("video_path") or "", "view": src.get("view") or "",
                             "start_s": self.context_start(qa), "answer_t": answer_time(qa),
                             "questions": [qa["question"]] if qa.get("question") else [],
                             "answer": qa.get("answer") or ""}
        return list(jobs.values())

    def check_frames(self, job: dict[str, Any]) -> dict[str, Any] | None:
        if not job["video"] or not os.path.isfile(job["video"]):
            return None  # unjudged: counts against the coverage gate
        fc = self.st["frame_check"]
        v = V.frame_check(self.client(fc["llm"]), job["video"], job["start_s"], job["answer_t"], job["questions"],
                          job["answer"], job["view"], fc["max_tokens"])
        return None if v["verdict"].startswith("error") else {"qa_id": job["qa_id"], **v}

    # --- conversations -----------------------------------------------------------------------------------------

    def cross_turn_applies(self, conv: dict[str, Any], view: str, events: list[dict[str, Any]]) -> bool:
        turns = conv["turns"]
        rewritten = any((t.get("question") or "") != (t.get("question_written") or t.get("question") or "")
                        for t in turns)
        checked = all((t.get("meta") or {}).get("solver_answer") for t in turns)  # verified when written
        return (self.st["cross_turn"]["enabled"] and conv.get("kind") == "multi" and len(turns) > 1 and rewritten
                and not checked and view in V.VIEW_PROMPT and bool(events))

    def verify_conversation(self, conv: dict[str, Any], qa_checks: dict[str, Any], frames: dict[str, Any]
                            ) -> dict[str, Any]:
        st, data = self.st, self.data
        src = data.source(conv)
        view, events = src.get("view") or "", data.events.get(conv["source_id"], [])
        reasons: dict[int, str] = {}
        turns = []
        for k, turn in enumerate(conv["turns"]):
            qid = turn.get("qa_id")
            qa = turn_qa(turn, data.qa.get(qid))
            chk = qa_checks.get(qid) or {}
            gates = V.deterministic_verifier(qa, data.positives.get(conv["source_id"]))
            cross = (chk.get("cross") or {}).get("status")
            if gates:
                reasons[k] = "gate:" + gates[0]
            elif cross in ("solver_unknown", "solver_mismatch"):
                reasons[k] = "cross_model:" + cross
            elif (frames.get(qid) or {}).get("verdict") == "contradicted":
                reasons[k] = "frame_contradicted"
            if cross == "ok":
                qa["meta"]["verified"] = True
            qa["subscores"] = dict(chk.get("judge") or {})
            V.score(qa)
            tier = V.keep_policy(qa)
            if k not in reasons and tier not in st["keep_tiers"]:
                reasons[k] = "tier:" + tier
            extra = {key: qa[key] for key in ("dataset", "gt_source", "answer_type", "answer_window",
                                                "required_modality", "generator", "origin") if key in qa}
            # grounding facts the question was written from (judge context for training targets)
            ev_text = qa["meta"].get("evidence_text") or (qa["meta"]["evidence"]
                                                          if isinstance(qa["meta"].get("evidence"), str) else None)
            if ev_text and not turn.get("evidence_text"):
                extra["evidence_text"] = ev_text
            turns.append({**turn, **extra, "evidence": qa.get("evidence"), "skill": qa.get("skill"),
                          "mode": qa.get("mode"), "task_family": qa.get("task_family"), "scores": qa["subscores"],
                          "score": qa["score"], "quality": tier,
                          "verification": {"cross_model": chk.get("cross"), "frame": frames.get(qid)}})
        log: dict[str, Any] = {}
        # multi-turn video turns carry the verified stream facts up to their moment (judge context for training)
        if conv.get("kind") == "multi" and events:
            first = turn_qa(conv["turns"][0], data.qa.get(conv["turns"][0].get("qa_id")))
            t0 = self.context_start(first)
            for turn in turns:
                if not turn.get("facts") and not (turn.get("meta") or {}).get("facts"):
                    tk = float(turn.get("question_time_s") or 0.0)
                    turn["facts"] = V.render_facts(events, t0, tk, ref=tk)

        # cross-turn consistency of rewritten follow-ups (longest agreeing prefix of >= min_turns turns)
        if self.cross_turn_applies(conv, view, events):
            ct = st["cross_turn"]
            first = turn_qa(conv["turns"][0], data.qa.get(conv["turns"][0].get("qa_id")))
            client = V.pick_verifier([self.client(n) for n in ct["llms"]],
                                     (conv.get("meta") or {}).get("rewrite_model") or writer_model(first))
            n, log["cross_turn"] = V.verified_prefix(client, conv["turns"], events, view, self.context_start(first),
                                                     ct["min_turns"], ct["max_tokens"])
            for k in range(n, len(turns)):
                reasons.setdefault(k, "cross_turn_inconsistent")

        # audio-only conversations: every reference assistant turn judged (no reference shown)
        if conv.get("kind") == "audio_only" and st["audio_only"]["enabled"]:
            ao = st["audio_only"]
            view_ao = V.audio_view(conv)
            verdicts = [V.audio_judge_turn(self.client(ao["llm"]), view_ao, k, view_ao["turns"][k]["assistant"],
                                           with_reference=False, max_tokens=ao["max_tokens"])
                        for k in range(len(view_ao["turns"]))]
            n, status = V.audio_salvage(view_ao, verdicts)
            log["audio_only"] = {"status": status, "verdicts": verdicts}
            for k in range(n, len(turns)):
                reasons.setdefault(k, "audio_ref:" + status)

        # a dropped turn drops the turns that depend on it
        for k, turn in enumerate(turns):
            if k not in reasons and any(d in reasons for d in turn.get("depends_on") or []):
                reasons[k] = "depends_on_dropped"
        for k, turn in enumerate(turns):
            turn["keep"] = k not in reasons
            turn["drop_reason"] = reasons.get(k)
        kept = [t for t in turns if t["keep"]]
        return {**conv, "source": src, "turns": turns, "keep": bool(kept),
                "quality": min(t["score"] for t in kept) if kept else 0.0, "verification": log}


def published(conv: dict[str, Any]) -> dict[str, Any]:
    """A conversation as published in verified.jsonl: kept turns only, `depends_on` renumbered."""
    index = {k: i for i, k in enumerate(k for k, t in enumerate(conv["turns"]) if t["keep"])}
    turns = []
    for k, t in enumerate(conv["turns"]):
        if t["keep"]:
            turns.append({**{key: v for key, v in t.items() if key not in ("keep", "drop_reason")},
                          "depends_on": [index[d] for d in t.get("depends_on") or [] if d in index]})
    return {**{key: v for key, v in conv.items() if key not in ("keep", "verification")}, "turns": turns}


# ======================================================================================================================
# Driver
# ======================================================================================================================

def run(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    st = settings(cfg)
    data = Data(st, args)
    chk = Checker(cfg, st, data)
    qa_jobs, frame_jobs = chk.qa_jobs(), chk.frame_jobs()
    plan = {"conversations": len(data.convs), "turns": sum(len(c["turns"]) for c in data.convs),
            "kinds": dict(collections.Counter(c.get("kind") for c in data.convs)), "qa_checks": len(qa_jobs),
            "cross_model": sum(chk.cross_applies(j["qa"], j["view"], data.events.get(j["source_id"], []))
                               for j in qa_jobs),
            "frame_checks": len(frame_jobs),
            "cross_turn": sum(chk.cross_turn_applies(c, data.source(c).get("view") or "",
                                                     data.events.get(c["source_id"], [])) for c in data.convs)}
    if args.dry_run:
        print(json.dumps({"step": STEP, "dry_run": True, **plan}, indent=1))
        return plan

    work = paths.data_dir(STEP)
    shard_args = {"shard": args.shard, "num_shards": args.num_shards, "workers": st["workers"]}
    qa_checks = V.resumable_results(qa_jobs, "qa_id", work, "qa_checks", chk.check_qa, **shard_args)
    frames = V.resumable_results(frame_jobs, "qa_id", work, "frame_checks", chk.check_frames, **shard_args)
    results = V.resumable_results(data.convs, "conv_id", work, "conversations",
                                  lambda c: chk.verify_conversation(c, qa_checks, frames), **shard_args)
    if args.num_shards > 1:
        done = sum(c["conv_id"] in results for c in data.convs)
        print(json.dumps({"step": STEP, "shard": args.shard, "num_shards": args.num_shards, "done": done, **plan}))
        return {"done": done, **plan}
    return finalize(st, data, chk, work, results, frames, frame_jobs, limited=bool(args.limit), plan=plan)


def finalize(st: dict[str, Any], data: Data, chk: Checker, work: Path, results: dict[str, Any],
             frames: dict[str, Any], frame_jobs: list[dict[str, Any]], limited: bool, plan: dict[str, Any]
             ) -> dict[str, Any]:
    """Publish verified.jsonl when every conversation is verified and the frame-check and exo-audit gates pass."""
    convs = [results[c["conv_id"]] for c in data.convs if c["conv_id"] in results]
    turns = [t for c in convs for t in c["turns"]]
    report: dict[str, Any] = {
        "plan": plan, "verified_conversations": len(convs), "missing": len(data.convs) - len(convs),
        "kept_conversations": sum(c["keep"] for c in convs), "turns": len(turns),
        "kept_turns": sum(t["keep"] for t in turns),
        "drop_reasons": dict(collections.Counter((t["drop_reason"] or "kept").split(":")[0] for t in turns)),
        "drop_details": dict(collections.Counter(t["drop_reason"] for t in turns if t["drop_reason"])),
        "tiers": dict(collections.Counter(t["quality"] for t in turns)),
        "kept_by_kind": dict(collections.Counter(c.get("kind") for c in convs if c["keep"]))}
    judged = sum(j["qa_id"] in frames for j in frame_jobs)
    report["frame_check"] = {"needed": len(frame_jobs), "judged": judged,
                             "coverage": round(judged / len(frame_jobs), 4) if frame_jobs else 1.0,
                             "verdicts": dict(collections.Counter(frames[j["qa_id"]]["verdict"] for j in frame_jobs
                                                                  if j["qa_id"] in frames))}
    problems = []
    if report["missing"]:
        problems.append(f"{report['missing']} conversations not verified yet (endpoint errors); run again")
    if report["frame_check"]["coverage"] < st["frame_check"]["min_coverage"]:
        problems.append(f"frame-check coverage {report['frame_check']['coverage']} < "
                        f"{st['frame_check']['min_coverage']}; run again")

    # exo audit over the kept exo turns of the frame-checked datasets
    ea = st["exo_audit"]
    if ea["enabled"] and not problems:
        cands = []
        for c in convs:
            src = c["source"]
            if src.get("view") != "exo" or src.get("dataset") not in st["frame_check"]["datasets"]:
                continue
            for k, t in enumerate(c["turns"]):
                if t["keep"] and src.get("video_path"):
                    qa = {**t, "question": t.get("question_written") or t.get("question")}
                    cands.append({"key": f"{c['conv_id']}:{k}", "style": (t.get("meta") or {}).get("style") or
                                  t.get("skill"), "video": src["video_path"], "source_id": c["source_id"],
                                  "start_s": chk.context_start(qa), "answer_t": answer_time(qa),
                                  "questions": [qa["question"]] if qa.get("question") else [],
                                  "answer": V.SILENT if t.get("mode") == "silent" else t.get("answer") or ""})
        if limited or len(cands) < ea["min_judged"]:
            report["exo_audit"] = {"skipped": "smoke run (--limit)" if limited else
                                   f"only {len(cands)} exo turns (< {ea['min_judged']})"}
        else:
            def audit(item: dict[str, Any]) -> dict[str, Any]:
                facts = V.render_facts(data.events.get(item["source_id"], []), item["start_s"], item["answer_t"],
                                       visual_only=True, max_lines=60)
                v = V.exo_audit_judge(chk.client(ea["llm"]), item["video"], item["start_s"], item["answer_t"],
                                      facts, item["questions"], item["answer"], ea["max_tokens"])
                return {"key": item["key"], "style": item["style"], **v}

            pick = V.exo_audit_sample(cands, ea["n"], ea["seed"])
            got = V.resumable_results(pick, "key", work, "exo_audit", audit, workers=st["workers"])
            report["exo_audit"] = V.exo_audit_report([got[p["key"]] for p in pick if p["key"] in got],
                                                     ea["min_judged"], ea["min_answer_supported"],
                                                     ea["min_caption_supported"])
            if not report["exo_audit"]["pass"]:
                problems.append("exo audit failed: " + json.dumps(report["exo_audit"]))

    report["ok"] = not problems
    report["problems"] = problems
    S.write_json(work / "report.json", report)
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(2)
    n = io.write_jsonl(work / "verified.jsonl", [published(c) for c in convs if c["keep"]])
    print(f"wrote {n} verified conversations -> {work / 'verified.jsonl'}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N conversations (smoke test)")
    ap.add_argument("--dry_run", action="store_true", help="count the work without calling models or writing")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(config_lib.load(args.config), args)


if __name__ == "__main__":
    main()
