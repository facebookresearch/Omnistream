# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/verify.py and data_gen/step6_verification.py (tiny synthetic records, fake LLM clients).

Run: python3 -m pytest -q tests/test_verify.py   or   python3 tests/test_verify.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from omnistream import io
from data_gen import verify as V

from data_gen import step6_verification as s6


@contextlib.contextmanager
def workspace():
    """Temporary OMNISTREAM_WORKSPACE / OMNISTREAM_STORAGE."""
    old = {k: os.environ.get(k) for k in ("OMNISTREAM_WORKSPACE", "OMNISTREAM_STORAGE")}
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OMNISTREAM_WORKSPACE"] = os.path.join(tmp, "ws")
        os.environ["OMNISTREAM_STORAGE"] = os.path.join(tmp, "st")
        try:
            yield tmp
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


# --------------------------------------------------------------------------------------------------------------
# Rule gates, weighted score, tiers, de-duplication (the functions step 2 uses)
# --------------------------------------------------------------------------------------------------------------

def reactive(**kw):
    base = dict(qa_id="r", source_id="ego4d:vid0", skill="identify", mode="reactive", answer_type="answer",
                gt_source="real_human_qa", question="Whose voice?", answer="Sam.", question_time_s=40.0,
                evidence=[0.0, 40.0], required_modality="", meta={})
    base.update(kw)
    return base


def proactive(**kw):
    base = dict(qa_id="p", source_id="egoexo4d:t:ego", skill="procedural_mistake", mode="proactive",
                answer_type="proactive_alert", gt_source="native_label", answer="Careful, wrong part.",
                question_time_s=50.0, evidence=[0.0, 50.0], answer_window=[50.0, 52.0], required_modality="",
                meta={})
    base.update(kw)
    return base


def silent(**kw):
    base = dict(qa_id="s", source_id="ego4d:vid0", skill="none", mode="silent", answer_type="no_response",
                gt_source="sampled_negative", question_time_s=100.0, evidence=[0.0, 100.0], required_modality="",
                meta={})
    base.update(kw)
    return base


def test_clean_pass():
    assert V.deterministic_verifier(reactive()) == []
    assert V.deterministic_verifier(proactive()) == []
    assert V.deterministic_verifier(silent(), positives=[10.0, 30.0]) == []


def test_future_leak_and_bad_time():
    assert "future_leak" in V.deterministic_verifier(reactive(evidence=[0.0, 60.0]))
    assert V.deterministic_verifier(reactive(evidence=[0.0, 40.04])) == []      # within the 0.05 s tolerance
    assert "bad_time" in V.deterministic_verifier(reactive(evidence=[30.0, 20.0]))


def test_empty_answer_and_query():
    assert "empty_answer" in V.deterministic_verifier(reactive(answer="  "))
    assert "reactive_no_query" in V.deterministic_verifier(reactive(question=""))
    assert V.deterministic_verifier(reactive(question="", meta={"query_audio_path": "/q.wav"})) == []


def test_decision_consistency():
    assert "reactive_needs_answer" in V.deterministic_verifier(reactive(answer_type="no_response"))
    assert "proactive_needs_alert" in V.deterministic_verifier(proactive(answer_type="answer"))
    assert "silent_needs_no_response" in V.deterministic_verifier(silent(answer_type="answer"))


def test_proactive_window():
    assert "proactive_window" in V.deterministic_verifier(proactive(answer_window=[50.0, 60.0]))  # > 3 s late
    assert "proactive_window" in V.deterministic_verifier(proactive(answer_window=[40.0, 41.0]))  # before onset


def test_silent_buffer():
    near = silent(question_time_s=12.0, evidence=[0.0, 12.0])
    far = silent(question_time_s=25.0, evidence=[0.0, 25.0])
    assert "silent_too_close" in V.deterministic_verifier(near, positives=[10.0])
    assert V.deterministic_verifier(far, positives=[10.0]) == []


def test_bad_modality():
    assert "bad_modality" in V.deterministic_verifier(reactive(required_modality="smell"))
    for ok in ("", "visual", "audio", "audio_visual"):
        assert V.deterministic_verifier(reactive(required_modality=ok)) == []


def test_score_weights_and_values():
    assert abs(sum(V.SCORE_WEIGHTS.values()) - 1.0) < 1e-9
    qa = reactive()
    assert V.score(qa) == 0.823  # priors of a real-human QA with a one-word answer and no modality requirement
    assert qa["subscores"]["answer_uniqueness"] == 0.5 and qa["subscores"]["source_gt_strength"] == 1.0
    real = V.score(reactive(gt_source="real_human_qa"))
    syn = V.score(reactive(gt_source="synthetic_verified"))
    assert 0.0 <= syn <= real <= 1.0


def test_judge_subscores_override_priors():
    qa = reactive(subscores={"grounding": 1.0, "taxonomy_correctness": 1.0, "answer_uniqueness": 1.0})
    assert V.score(qa) == 0.967 and V.keep_policy(qa) == "gold"
    verified = reactive(meta={"verified": True})
    assert V.score(verified) > V.score(reactive())  # a cross-model verified item is credited


def test_keep_tiers():
    assert V.keep_policy(reactive()) == "silver"                                     # 0.823
    visual = reactive(required_modality="visual", subscores={"grounding": 1.0, "taxonomy_correctness": 1.0,
                                                             "answer_uniqueness": 1.0})
    assert V.keep_policy(visual) == "silver"   # >= 0.85 but the visual claim lacks a modality-necessity check
    visual = dict(visual, score=None, subscores={**visual["subscores"], "modality_necessity": 0.9})
    assert V.keep_policy(visual) == "gold"
    weak = reactive(gt_source="synthetic_verified", subscores={"grounding": 0.0, "naturalness": 0.0})
    assert V.keep_policy(weak) == "drop"
    s = silent(subscores={"grounding": 1.0, "taxonomy_correctness": 1.0, "naturalness": 1.0})
    assert V.score(s) >= 0.90 and V.keep_policy(s) == "gold"


def test_dedup_pool_keeps_best():
    a = dict(reactive(qa_id="a"), score=0.80)
    b = dict(reactive(qa_id="b", question="  WHOSE voice? "), score=0.90)
    c = dict(reactive(qa_id="c", question_time_s=50.0, evidence=[0.0, 50.0]), score=0.70)
    kept = {q["qa_id"] for q in V.dedup_pool([a, b, c])}
    assert kept == {"b", "c"}


def test_window_start():
    assert V.window_start(100.0, [50.0, 99.0], 90.0, 240.0) == (10.0, True)
    assert V.window_start(300.0, [100.0, 290.0], 90.0, 240.0) == (100.0, True)      # back to the evidence start
    assert V.window_start(300.0, [10.0, 290.0], 90.0, 240.0) == (60.0, False)       # evidence too early
    assert V.window_start(30.0, None, 90.0, 240.0) == (0.0, True)


# --------------------------------------------------------------------------------------------------------------
# LLM-based checks with fake clients
# --------------------------------------------------------------------------------------------------------------

class FakeClient:
    """Answers by prompt type; `solve` maps a question to the solver's answer, `same` decides agreement."""

    def __init__(self, model="Qwen/Qwen3-30B-A3B-Instruct-2507", solve=None, judge=None, audio=None):
        self.model, self.solve, self.calls = model, solve or {}, []
        self.judge = judge or {"grounding": 0.9, "uniqueness": 0.9, "naturalness": 0.9, "taxonomy": 0.9}
        self.audio = audio or (lambda prompt: {"correct": True, "complete": True, "constraints_ok": True, "score": 9})

    def chat(self, messages, **kw):
        content = messages[-1]["content"]
        prompt = content if isinstance(content, str) else content[0]["text"]
        self.calls.append(prompt)
        if prompt.startswith("You grade one QA item"):
            return json.dumps(self.judge)
        if prompt.startswith("Answer the LAST question"):
            q = prompt.rsplit("Question:", 1)[1].split("\n")[0].strip()
            return json.dumps({"answer": self.solve.get(q, "UNKNOWN"), "ambiguous": False, "premise_supported": True})
        if prompt.startswith("You answer a user who is talking"):
            q = prompt.rsplit("User:", 1)[1].split("\n")[0].strip()
            return json.dumps({"answer": self.solve.get(q, "UNKNOWN"), "ambiguous": False})
        if prompt.startswith("Do these two answers"):
            a = re.search(r"Answer A: (.*)", prompt).group(1).strip().lower().rstrip(".")
            b = re.search(r"Answer B: (.*)", prompt).group(1).strip().lower().rstrip(".")
            return json.dumps({"same": a == b})
        if prompt.startswith("You are grading one reply"):
            return json.dumps(self.audio(prompt))
        raise AssertionError("unexpected prompt: " + prompt[:60])


def test_judge_subscores():
    got = V.judge_subscores(FakeClient(judge={"grounding": 1.4, "uniqueness": 0.5, "naturalness": -1,
                                              "taxonomy": "0.8"}), reactive())
    assert got == {"grounding": 1.0, "answer_uniqueness": 0.5, "naturalness": 0.0, "taxonomy_correctness": 0.8}
    assert V.judge_subscores(FakeClient(judge={"grounding": 1.0}), reactive()) is None


def test_reanswer_agreement():
    c = FakeClient(solve={"Where is the knife?": "On the board."})
    assert V.reanswer(c, "Where is the knife?", "On the board", "  -1.0s (visual) knife on board", "ego") == \
        ("ok", "On the board.")
    assert "FIRST-PERSON" in c.calls[0]  # ego view header from the shared prompt file
    assert V.reanswer(c, "Where is the knife?", "In the sink.", "", "exo")[0] == "solver_mismatch"
    assert V.reanswer(c, "What color is it?", "Red.", "", "ego")[0] == "solver_unknown"
    assert V.pick_verifier([FakeClient(model="openai/gpt-oss-20b"), c], "gpt-oss-20b") is c


def test_verified_prefix():
    turns = [{"question": "What did I pick up?", "answer": "A knife.", "question_time_s": 10.0},
             {"question": "And then?", "answer": "You cut the onion.", "question_time_s": 20.0},
             {"question": "Where is it now?", "answer": "In the sink.", "question_time_s": 30.0}]
    events = [{"t0": 9.0, "modality": "visual", "text": "wearer picks up a knife"}]
    good = {"What did I pick up?": "A knife.", "And then?": "You cut the onion.", "Where is it now?": "On the board"}
    n, log = V.verified_prefix(FakeClient(solve=good), turns, events, "ego", 0.0)
    assert n == 2 and [x["status"] for x in log] == ["ok", "ok", "solver_mismatch"]
    bad = dict(good, **{"And then?": "You left."})
    assert V.verified_prefix(FakeClient(solve=bad), turns, events, "ego", 0.0)[0] == 0   # prefix < 2 turns


def test_audio_judge_and_salvage():
    conv = {"meta": {"type": "retention", "spec": {"rules": [{"id": "r1", "turn": 0, "say": "keep answers short"}]}},
            "turns": [{"question": "Keep answers short, okay?", "answer": "Sure."},
                      {"question": "Name a fruit.", "answer": "Apple."},
                      {"question": "And a vegetable?", "answer": "Carrots are a good choice for soups."}]}
    view = V.audio_view(conv)
    fail_last = FakeClient(audio=lambda p: {"correct": "Carrots" not in p.split("REPLY TO GRADE:")[1],
                                            "complete": True, "constraints_ok": True, "score": 8})
    verdicts = [V.audio_judge_turn(fail_last, view, k, view["turns"][k]["assistant"], with_reference=False)
                for k in range(3)]
    assert "- Keep answers short." in fail_last.calls[1]                     # standing rule shown from turn 0 on
    assert V.audio_salvage(view, verdicts) == (2, "kept_truncated")
    view["type"] = "voice_editing"
    assert V.audio_salvage(view, [verdicts[0], {"correct": False}, verdicts[2]]) == (0, "ref_judge_fail")
    assert V.audio_salvage(view, [verdicts[0], verdicts[1], {"judge_error": "unparsed"}]) == (0, "ref_judge_error")


def test_strict_judge_rules():
    assert V.action_repeat("What does the person do after opening the drawer?", "The person opens the drawer.")
    assert not V.action_repeat("What does the person do after opening the drawer?", "They take out a spoon.")
    ev = "[0-5s] action (wearer): picks up a knife\n[6-9s] action (wearer): cuts an onion\n[2-8s] sound: chopping"
    assert V.temporal_check(ev, "What happens after picking up the knife?", "[0-5s] action (wearer): picks up a knife",
                            "[6-9s] action (wearer): cuts an onion") == ""
    assert V.temporal_check(ev, "q", "[6-9s] action (wearer): cuts an onion",
                            "[0-5s] action (wearer): picks up a knife") == "ts_overlap_or_wrong_order"
    j = {"sound_line": "[2-8s] sound: rhythmic chopping", "ties_to_event": False, "event_line": ""}
    assert V.sound_check("[2-8s] sound: rhythmic chopping on a board", "A rhythmic chopping on the board.", j) == ""
    assert V.sound_check("[2-8s] sound: rhythmic chopping on a board", "A dog barks.", j) == \
        "snd_answer_not_in_plain_claim"
    assert V.sound_check("[2-8s] sound: chopping", "chopping sounds", {**j, "sound_line": "[2-8s] sound: chopping"}) \
        == "snd_answer_not_in_plain_claim"   # fewer than two shared content words
    assert V.degenerate_options("Which happens first: opening the jar or opening the jar again?")
    assert V.hedged_sound("sound", "What made the sound?", "Possibly a kettle.")


def test_render_facts_and_exo_audit_helpers():
    events = [{"t0": 5.0, "modality": "visual", "text": "a"}, {"t0": 8.0, "modality": "speech", "text": "b"},
              {"t0": 20.0, "modality": "visual", "text": "late"}]
    assert V.render_facts(events, 0.0, 10.0) == "  -5.0s (visual) a\n  -2.0s (audio) b"
    assert V.render_facts(events, 0.0, 10.0, visual_only=True) == "  -5.0s (visual) a"
    items = [{"key": i, "style": s} for i, s in enumerate("aaaaab")]
    pick = V.exo_audit_sample(items, 4, 1)
    assert len(pick) == 4 and sum(p["style"] == "b" for p in pick) == 1
    judged = [{"status": "judged", "answer_supported": True, "caption_supported": True}] * 30
    assert V.exo_audit_report(judged, 30, 0.8, 0.8)["pass"]
    assert not V.exo_audit_report(judged[:29], 30, 0.8, 0.8)["pass"]


def test_resumable_results_shards_and_retry():
    with tempfile.TemporaryDirectory() as work:
        rows = [{"id": i} for i in range(6)]
        calls = []

        def fn(r):
            calls.append(r["id"])
            if r["id"] == 4:
                return None          # transient failure: not recorded
            if r["id"] == 5:
                raise RuntimeError("endpoint down")
            return {"id": r["id"], "v": r["id"] * 10}

        part = V.resumable_results(rows[:3], "id", work, "x", fn, shard=0, num_shards=2)
        assert sorted(part) == [0, 1, 2] and os.path.exists(os.path.join(work, "x.shard-000-of-002.jsonl"))
        got = V.resumable_results(rows, "id", work, "x", fn, workers=3)
        assert sorted(got) == [0, 1, 2, 3] and calls.count(0) == 1 and calls.count(4) == 1
        V.resumable_results(rows, "id", work, "x", fn)                   # failed rows are retried, done ones not
        assert calls.count(4) == 2 and calls.count(5) == 2 and calls.count(3) == 1


# --------------------------------------------------------------------------------------------------------------
# data_gen/step6_verification.py end to end
# --------------------------------------------------------------------------------------------------------------

def _qa(uid, source_id, t, q, a, **kw):
    rec = {"qa_id": uid, "source_id": source_id, "dataset": source_id.split(":")[0], "skill": "object",
           "mode": "reactive", "answer_type": "answer", "question": q, "answer": a, "question_time_s": t,
           "evidence": [t - 5.0, t], "answer_window": [0.0, 0.0], "required_modality": "",
           "gt_source": "synthetic_verified", "origin": "llm", "generator": "window_qa",
           "task_family": "spatial_object", "meta": {}}
    rec.update(kw)
    return rec


def _turn(qa, k, question=None, depends_on=None):
    return {"qa_id": qa["qa_id"], "question": question or qa["question"], "question_written": qa["question"],
            "answer": qa["answer"], "question_time_s": qa["question_time_s"], "evidence": qa["evidence"],
            "skill": qa["skill"], "mode": qa["mode"], "task_family": qa["task_family"],
            "depends_on": depends_on if depends_on is not None else [], "spoken_text": "Hey, " + qa["question"],
            "tts_wav": f"/w/{qa['qa_id']}.wav", "mix": {"start_s": qa["question_time_s"],
                                                       "end_s": qa["question_time_s"] + 2.0}}


def _fixture(tmp):
    video = os.path.join(tmp, "take.mp4")
    open(video, "wb").close()
    sources = [
        {"source_id": "egoexo4d:t1:ego", "dataset": "egoexo4d", "view": "ego", "video_path": video,
         "duration_s": 300.0, "split": "train", "meta": {"native_id": "t1", "take_uid": "t1"}},
        {"source_id": "egoexo4d:t1:exo", "dataset": "egoexo4d", "view": "exo", "video_path": video,
         "duration_s": 300.0, "split": "train", "meta": {"native_id": "t1", "take_uid": "t1"}},
        {"source_id": "ego4d:vid1", "dataset": "ego4d", "view": "ego", "video_path": video, "duration_s": 300.0,
         "split": "train", "meta": {"native_id": "vid1"}},
        {"source_id": "audio_only:d1", "dataset": "audio_only", "view": "audio_only", "split": "train", "meta": {}},
    ]
    timelines = [{"source_id": s["source_id"], "events": [{"t0": 30.0, "t1": 31.0, "modality": "visual",
                                                           "text": "wearer holds a red cup"}]} for s in sources[:3]]
    qa = [_qa("egoexo4d:a", "egoexo4d:t1:ego", 40.0, "What am I holding?", "A red cup."),
          _qa("egoexo4d:b", "egoexo4d:t1:exo", 50.0, "Which hand am I using?", "Your left hand.",
              meta={"verified": True}),
          _qa("ego4d:w", "ego4d:vid1", 200.0, "What is the person cutting?", "An onion.", generator="video_windows",
              meta={"evidence_text": "[0-10s] action (wearer): cuts an onion", "strict_judge": {"judge": {}}}),
          _qa("ego4d:c1", "ego4d:vid1", 60.0, "What did I pick up?", "A knife."),
          _qa("ego4d:c2", "ego4d:vid1", 80.0, "Where did I put the knife?", "On the board."),
          _qa("ego4d:c3", "ego4d:vid1", 100.0, "What is in the pan?", "Onions."),
          _qa("ego4d:e", "ego4d:vid1", 120.0, "What happened later?", "Nothing.", evidence=[100.0, 130.0])]
    q = {r["qa_id"]: r for r in qa}
    convs = [
        {"conv_id": "c_a", "source_id": "egoexo4d:t1:ego", "kind": "single", "turns": [_turn(q["egoexo4d:a"], 0)]},
        {"conv_id": "c_b", "source_id": "egoexo4d:t1:exo", "kind": "single", "turns": [_turn(q["egoexo4d:b"], 0)]},
        {"conv_id": "c_c", "source_id": "ego4d:vid1", "kind": "multi", "turns": [
            _turn(q["ego4d:c1"], 0), _turn(q["ego4d:c2"], 1, "And where did it go?", [0]),
            _turn(q["ego4d:c3"], 2, "And in the pan?", [0, 1])]},
        {"conv_id": "c_e", "source_id": "ego4d:vid1", "kind": "single", "turns": [_turn(q["ego4d:e"], 0)]},
        {"conv_id": "c_w", "source_id": "ego4d:vid1", "kind": "single", "turns": [_turn(q["ego4d:w"], 0)]},
        {"conv_id": "c_d", "source_id": "audio_only:d1", "kind": "audio_only",
         "meta": {"type": "voice_repair"}, "turns": [
             {"qa_id": "audio_only:d1:0", "question": "Book a table for two, no, three.", "answer": "Table for three.",
              "question_time_s": 0.0, "mode": "reactive", "skill": "voice_repair", "task_family": "ao_corrections",
              "final_intent": "a table for three", "tts_wav": "/w/d0.wav", "depends_on": []}]},
    ]
    paths_ = {}
    for name, rows in (("sources", sources), ("timelines", timelines), ("qa", qa), ("conversations", convs)):
        paths_[name] = os.path.join(tmp, f"{name}.jsonl")
        io.write_jsonl(paths_[name], rows)
    return paths_


def test_step6_end_to_end():
    with workspace() as tmp:
        p = _fixture(tmp)
        cfg = {"llm": {"generator": {"base_url": "x", "model": "openai/gpt-oss-20b"},
                       "verifier": {"base_url": "x", "model": "Qwen/Qwen3-30B-A3B-Instruct-2507"},
                       "caption_verifier": {"base_url": "x", "model": "gpt-5"}},
               "step6": {"inputs": {k: [v] for k, v in p.items()}, "workers": 2}}
        solve = {"What am I holding?": "A red cup", "What did I pick up?": "A knife.",
                 "Where did I put the knife?": "On the board.", "What is in the pan?": "Onions.",
                 "And where did it go?": "On the board.", "And in the pan?": "Carrots."}  # last follow-up disagrees
        clients = {"generator": FakeClient("openai/gpt-oss-20b", solve), "verifier": FakeClient(solve=solve),
                   "caption_verifier": FakeClient("gpt-5")}
        frame_calls = []

        def fake_frames(client, video, start, answer_t, questions, answer, view, max_tokens=512):
            frame_calls.append(questions)
            return {"verdict": "contradicted" if "hand" in questions[0] else "supported", "notes": ""}

        old_client, old_frames = s6.Checker.client, V.frame_check
        s6.Checker.client = lambda self, name: clients[name]
        V.frame_check = fake_frames
        try:
            args = argparse.Namespace(limit=0, dry_run=True, shard=0, num_shards=1)
            plan = s6.run(cfg, args)
            assert plan["qa_checks"] == 6 and plan["cross_model"] == 4      # gate failures get no model checks
            assert plan["frame_checks"] == 2 and plan["cross_turn"] == 1
            assert not os.path.exists(os.path.join(tmp, "ws", "data", "step6_verification"))   # dry run writes nothing
            args.dry_run = False
            report = s6.run(cfg, args)
        finally:
            s6.Checker.client, V.frame_check = old_client, old_frames
        work = os.path.join(tmp, "ws", "data", "step6_verification")
        out = {c["conv_id"]: c for c in io.read_jsonl(os.path.join(work, "verified.jsonl"))}
        assert report["ok"] and report["frame_check"]["coverage"] == 1.0
        assert sorted(out) == ["c_a", "c_c", "c_d", "c_w"]               # b: frame contradicted, e: future leak
        assert out["c_w"]["turns"][0]["evidence_text"].startswith("[0-10s]")   # checked in step 2: no re-answer
        assert report["drop_details"]["frame_contradicted"] == 1
        assert report["drop_details"]["gate:future_leak"] == 1
        assert report["drop_details"]["cross_turn_inconsistent"] == 1
        c = out["c_c"]
        assert [t["qa_id"] for t in c["turns"]] == ["ego4d:c1", "ego4d:c2"] and c["turns"][1]["depends_on"] == [0]
        assert c["source"]["dataset"] == "ego4d" and "red cup" in c["turns"][0]["facts"]
        a = out["c_a"]["turns"][0]
        assert a["verification"]["cross_model"]["status"] == "ok" and a["quality"] in ("gold", "silver")
        assert a["scores"]["grounding"] == 0.9                             # judge rating replaced the prior
        assert out["c_d"]["turns"][0]["final_intent"] == "a table for three"
        # a rerun reuses every cached result
        n_calls = sum(len(cl.calls) for cl in clients.values())
        s6.Checker.client = lambda self, name: clients[name]
        V.frame_check = fake_frames
        try:
            s6.run(cfg, args)
        finally:
            s6.Checker.client, V.frame_check = old_client, old_frames
        assert sum(len(cl.calls) for cl in clients.values()) == n_calls and len(frame_calls) == 2


def test_checked_at_generation():
    assert s6.checked_at_generation({"meta": {"verified": True}})
    assert s6.checked_at_generation({"meta": {"solver_answer": "A cup.", "verify_model": "x"}})   # styled items
    assert s6.checked_at_generation({"meta": {"strict_judge": {"judge": {}}}})                    # video windows
    assert not s6.checked_at_generation({"meta": {"gen_model": "x"}})


def test_step6_settings_reject_unknown_keys():
    try:
        s6.settings({"step6": {"judge": {"enabled": True, "max_token": 10}}})
    except KeyError as error:
        assert "max_token" in str(error)
    else:
        raise AssertionError("unknown key accepted")


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
