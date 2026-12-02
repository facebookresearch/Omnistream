# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for paper step 2 (data_gen/step2_qa.py and the dataset generators): long-context window QA with cross-model
verification, the streaming-QA pool (gates, score, quota), the CLI stages, Ego4D video windows and audio-only
conversations.

Synthetic fixtures and fake LLM clients only (no network, no GPU). Runs under pytest or as
`python3.9 tests/test_step2.py`.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

from data_gen import sources, tasks


def _step2():
    from data_gen import step2_qa

    return importlib.reload(step2_qa)


def _events(n=40, step=6.0):
    out = []
    for i in range(n):
        t = 5.0 + i * step
        if i % 4 == 3:
            out.append({"t": t, "end_t": t, "channel": "audio", "text": "a kettle whistles", "kind": "sound"})
        else:
            out.append({"t": t, "end_t": t + 2, "channel": "visual", "kind": "action",
                        "text": ["pick up the red mug", "open the fridge door", "pour milk into the mug"][i % 3]})
    return out


# ---------------------------------------------------------------------------------------------------------------
# long-context window QA
# ---------------------------------------------------------------------------------------------------------------

def test_window_qa_anchors_prompts_and_checks():
    s2 = _step2()
    events = _events()
    anchors = s2.build_anchors(events, 250.0, block_s=1800.0, anchors_per_hour=120, short_lookback_s=90.0,
                               long_lookback_s=3600.0, long_every_s=45.0, node_refractory_s=5.0)
    assert anchors and anchors == sorted(anchors, key=lambda a: a["t"])
    assert all(set(a["types"]) <= tasks.CAPTION_TRACK_TASKS for a in anchors)
    assert any(a["is_long"] for a in anchors) and len(anchors) <= 9  # ceil(120 * 250 / 3600)
    for a in anchors:
        assert all(a["t"] - (3600.0 if a["is_long"] else 90.0) <= e["t"] <= a["t"] for e in a["window"])
    blocked = s2.build_anchors(events, 250.0, block_s=1800.0, anchors_per_hour=120, short_lookback_s=90.0,
                               long_lookback_s=3600.0, long_every_s=45.0, node_refractory_s=5.0,
                               wearer_blocked=[(0.0, 300.0)])
    assert blocked == []  # openings-first: never inside the wearer's own speech
    user = s2.gen_user(anchors[0]["window"], anchors[0]["t"], anchors[0]["types"], 4)
    assert user.startswith(f"CURRENT MOMENT t = {anchors[0]['t']}s.") and "Output ONLY the JSON array." in user
    digest = s2.render_window_long(events)
    assert digest.startswith("EARLIER (session digest, binned):") and "sounds heard: a kettle whistles" in digest
    assert s2.object_index(events, 100.0)[0]["noun"] in {"mug", "red", "fridge", "door", "milk", "pour", "open"}
    ok = {"qa_type": "live_recall_did", "question": "Did I already pour the milk?", "answer": "Yes, earlier.",
          "evidence_t": 10.0}
    assert s2.mech_ok(ok, 20.0) and not s2.mech_ok({**ok, "evidence_t": 30.0}, 20.0)
    assert not s2.mech_ok({**ok, "question": "What am I holding?"}, 20.0)
    assert not s2.mech_ok({**ok, "qa_type": "live_who_speaks"}, 20.0)
    assert s2.parse_json('reasoning... ```json\n[{"a": 1}]\n```') == [{"a": 1}]
    rows = [{"id": "x", "video_uid": "v", "question_text": "Did I pour milk?", "inject_time_s": 9.0},
            {"id": "y", "video_uid": "v", "question_text": "did i pour milk", "inject_time_s": 4.0}]
    assert [r["id"] for r in s2.dedup_rows(rows)] == ["y"]


class _FakeClient:
    def __init__(self, model, log):
        self.model, self.log = model, log

    def chat(self, messages, **kw):
        self.log.append((self.model, kw.get("max_tokens")))
        if "CANDIDATE ITEM:" in messages[-1]["content"]:
            return '{"valid": true, "reason": "grounded"}'
        t = float(re.search(r"t = ([\d.]+)s", messages[-1]["content"]).group(1))
        qa_type = "live_recall_object" if "SESSION HISTORY" in messages[-1]["content"] else "live_next_step"
        return json.dumps([{"qa_type": qa_type, "question": f"What should I do now at {int(t)}?",
                            "answer": "Pour the milk.", "evidence_t": t}])


def test_window_qa_generation_is_cross_model(tmp_path):
    s2 = _step2()
    log = []
    cfg = {"sources": {"ego4d": {}}, "llm": {"generator": {"model": "gen-model"}, "verifier": {"model": "ver-model"}}}
    ctx = sources.Context(cfg, "ego4d", tmp_path)
    ctx.llm = lambda role: _FakeClient(cfg["llm"][role]["model"], log)
    events = _events()
    anchors = s2.build_anchors(events, 250.0, block_s=1800.0, anchors_per_hour=120, short_lookback_s=90.0,
                               long_lookback_s=3600.0, long_every_s=45.0, node_refractory_s=5.0)
    rows = s2.WindowQA(ctx, ["generator", "verifier"]).recording_rows(anchors, events, "v1", 4, 1)
    assert rows and all(r["gen_model"] != r["verify_model"] for r in rows)
    assert {r["gen_model"] for r in rows} == {"gen-model", "ver-model"}  # roles alternate per anchor
    assert all(r["verified"] and r["id"].startswith("v1__live_") for r in rows)
    assert {mt for _, mt in log} == {2048, 1536}


# ---------------------------------------------------------------------------------------------------------------
# streaming-QA pool and CLI stages
# ---------------------------------------------------------------------------------------------------------------

def _qa(uid, skill, mode, t, answer="Yes, earlier.", gt="native_label", window=None):
    return sources.make_qa("hd_epic", uid=uid, source_id="hd_epic:P01", skill=skill, mode=mode,
                           question="" if mode != "reactive" else "Did I wash the cup?",
                           answer="" if mode == "silent" else answer, question_time_s=t, evidence=(0.0, t),
                           answer_window=window, required_modality="" if mode == "silent" else "visual",
                           generator="annotation_rules", gt_source=gt, meta={"video_uid": "P01"})


def test_build_pool_gates_and_quota():
    s2 = _step2()
    from data_gen import verify

    recs = [_qa(f"v{i}", "verify", "reactive", 10.0 + 30 * i) for i in range(5)]
    recs += [_qa("leak", "verify", "reactive", 50.0), _qa("silent_far", "none", "silent", 400.0, gt="sampled_negative"),
             _qa("alert", "next_step", "proactive", 70.0, answer="Next, rinse it.", window=(70.0, 73.0))]
    recs[5]["evidence"] = [0.0, 60.0]  # evidence after the question time -> dropped by the gates
    rules = sources.RecordRules("hd_epic", "hd_epic", recs, ("verify", "next_step", "when_to_answer"))
    pool, coverage = s2.build_pool([rules], {"per_combo_target": 3, "keep_min": "silver", "backfill_mult": 5,
                                            "min_scan": 200}, verify)
    ids = {q["qa_id"].split(":")[1] for q in pool}
    assert "leak" not in ids and {"silent_far", "alert"} <= ids
    assert sum(q["skill"] == "verify" for q in pool) == 3  # quota per (rule set, capability)
    assert all(q["quality"] in ("gold", "silver") for q in pool)
    cov = {c[1]: c for c in coverage}
    assert cov["verify"][6] == "OK" and "future_leak" in cov["verify"][7]


def _cc4d_config(tmp_path):
    ann = tmp_path / "cc4d" / "annotation_json"
    ann.mkdir(parents=True)
    steps = [{"step_id": i, "description": d, "start_time": s, "end_time": e, "errors": []}
             for i, (d, s, e) in enumerate([("Pour-milk", 5.0, 15.0), ("Add-sugar", 40.0, 50.0),
                                            ("Add-salt", 80.0, 90.0), ("Stir-the mixture", 130.0, 140.0)])]
    (ann / "error_annotations.json").write_text(json.dumps([{"recording_id": "1_7", "is_error": False,
                                                             "step_annotations": steps}]))
    cfg = tmp_path / "data.yaml"
    cfg.write_text(json.dumps({"sources": {"captaincook4d": {"root": str(tmp_path / "cc4d")}},
                               "step2": {"pool": {"per_combo_target": 2}}}))  # JSON is valid YAML
    return cfg


def test_step2_cli_pool_finalize_and_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISTREAM_WORKSPACE", str(tmp_path / "ws"))
    s2 = _step2()
    cfg = _cc4d_config(tmp_path)
    s2.main(["--config", str(cfg), "--stage", "pool", "--dry_run"])
    assert not (tmp_path / "ws" / "data" / "step2_qa" / "pool.jsonl").exists()
    s2.main(["--config", str(cfg), "--stage", "all"])
    out = tmp_path / "ws" / "data" / "step2_qa"
    pool = [json.loads(x) for x in (out / "pool.jsonl").read_text().splitlines()]
    qa = [json.loads(x) for x in (out / "qa.jsonl").read_text().splitlines()]
    assert pool and len(qa) == len({q["qa_id"] for q in qa}) == len(pool)
    assert max(sum(q["skill"] == s for q in pool) for s in {q["skill"] for q in pool}) <= 2
    census = json.loads((out / "census.json").read_text())
    assert census["by_dataset"] == {"captaincook4d": len(qa)} and census["target_config_problems"] == []
    try:
        s2.step2_config({"step2": {"pool": {"per_combo_targett": 1}}})
        raise AssertionError("typo accepted")
    except KeyError:
        pass


# ---------------------------------------------------------------------------------------------------------------
# Ego4D video windows
# ---------------------------------------------------------------------------------------------------------------

def _vw_fixture(ws, n_ok=9):
    from data_gen.sources import ego4d as E  # noqa: F401  (import check)

    cap, raw = ws / "data/step1_annotation/captions", ws / "raw.mp4"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"x")
    wd = cap / "windows/u1"
    chunks, rev = [], []
    for i in range(9):
        cd = wd / f"cases/chunk_{i:02d}"
        cd.mkdir(parents=True)
        (cd / "status.json").write_text(json.dumps({"status": "accepted" if i < n_ok else "rejected"}))
        (cd / "verified.json").write_text(json.dumps({"scene": "kitchen", "people": [], "actions": [
            {"start_offset_s": 1, "end_offset_s": 4, "actor": "wearer", "description": f"picks up the knife {i}"},
            {"start_offset_s": 5, "end_offset_s": 9, "actor": "wearer", "description": f"slices the onion {i}"}],
            "objects": [{"name": "knife"}, {"name": "onion"}, {"name": "board"}, {"name": "bowl"}]}))
        chunks.append({"chunk_id": i, "start_s": 10.0 * i, "audio": {"sounds": []}})
        rev.append({"chunk_id": i, "acoustic_summary": "", "confidence": 0.7})
    (wd / "qwen_observations.json").write_text(json.dumps({"chunks": chunks, "audio_sequence_review": {"chunks": rev}}))
    (wd / "deletion_edit_summary.json").write_text('{"status": "complete"}')
    (cap / "units.jsonl").write_text(json.dumps({"unit_uid": "u1", "source_id": "ego4d:vidA", "dataset": "ego4d",
                                                 "raw_video_path": str(raw), "start_s": 0.0, "end_s": 90.0,
                                                 "duration_s": 90.0}) + "\n")


class _VWFake:
    model = "fake"

    def chat(self, messages, **kw):
        from data_gen.sources import ego4d as E

        if messages[0]["role"] == "system":
            return json.dumps({"question": "What does the person do after picking up the knife?",
                               "answer": "The person slices the onion."})
        t = messages[-1]["content"]
        if t.startswith("You check the time evidence"):
            ev = [x for x in t.split("OBSERVATIONS:\n")[1].split("\n") if " action " in x]
            return json.dumps({"earlier_line": ev[0], "later_line": ev[1]})
        return json.dumps({"supported": True, "answerable": True, "no_speech_quote": True,
                           **{k: True for k in E.VW_STRICT_KEYS}})


def _vw_ctx(tmp_path, dry=False):
    return types.SimpleNamespace(params={"vw_workers": 2}, source={}, work=tmp_path / "work", dry_run=dry, shard=0,
                                 num_shards=1, select=list, llm=lambda role: _VWFake(), log=print)


def test_ego4d_windows_temporal_row(tmp_path, monkeypatch):
    from data_gen.sources import ego4d as E

    monkeypatch.setenv("OMNISTREAM_WORKSPACE", str(tmp_path))
    _vw_fixture(tmp_path)
    assert E.generate_window_qa(_vw_ctx(tmp_path, dry=True)) == []
    rows = E.generate_window_qa(_vw_ctx(tmp_path))
    assert [r["skill"] for r in rows] == ["temporal"] and rows[0]["task_family"] == "temporal"
    assert rows[0]["evidence"] == [0.0, 90.0] and rows[0]["meta"]["window_uid"] == "u1"


def test_ego4d_windows_rules(tmp_path, monkeypatch):
    from data_gen.sources import ego4d as E

    monkeypatch.setenv("OMNISTREAM_WORKSPACE", str(tmp_path))
    _vw_fixture(tmp_path, n_ok=3)
    assert E.generate_window_qa(_vw_ctx(tmp_path)) == []  # too few verified visual chunks
    assert E._vw_action_repeat("What does the person do after opening the drawer?", "The person opens the drawer.")
    assert E._vw_det_check("object", "Where is it at 5 seconds?", "It is on the table now.") == "bad_phrase"


# ---------------------------------------------------------------------------------------------------------------
# audio-only conversations
# ---------------------------------------------------------------------------------------------------------------

def test_audio_only_specs_deterministic():
    from data_gen.sources import audio_only as AO

    bank = [{"clip": "c0", "wav": "/a/c0.wav", "caption": "rain on a roof", "category": "rain"}]
    rounds = [{"round": 1, "counts": {"retention": 6, "voice_editing": 4}},
              {"round": 5, "counts": {"voice_repair": 3, "ambient_memory": 2}}]
    a = AO.instruction_specs(rounds, 20261026, 3, bank)
    assert a == AO.instruction_specs(rounds, 20261026, 3, bank) and a[0]["id"] == "ai_retention_0000"
    for s in a:
        assert s["n_user_turns"] >= AO.MIN_TURNS[s["type"]]
        if s["type"] == "voice_editing":
            assert len(s["ops"]) == s["n_user_turns"] - 1
        if s["type"] == "ambient_memory":
            assert s["ambient"]["clip"] == "c0" and s["id"].startswith("ai_ambient_memory_r5_")
    d = AO.synthetic_dialogue_specs({"retention": 2, "editing": 1, "state": 1, "correction": 1}, 1.0, 20261008)
    assert [s["category"] for s in d] == ["retention", "retention", "editing", "state", "correction"]
    assert "Number of user turns: exactly" in AO.dialogue_prompt(d[0])


def test_audio_only_rules_and_parsers():
    from data_gen.sources import audio_only as AO

    assert AO.check_rule({"id": "ban_word", "params": {"name": "M", "w": "great"}}, "That's great!") is False
    assert AO.check_rule({"id": "end_question", "params": {"name": "M"}}, "Ready to go?") is True
    assert AO.check_rule({"id": "persona", "params": {"name": "M"}}, "Ahoy") is None
    assert AO.parse_json_object('x {"a": "}{", "b": [1]} y') == {"a": "}{", "b": [1]}
    spec = {"category": "state", "n_user_turns": 2, "min_words": 15}
    text = json.dumps({"turns": [{"user": "okay so add two apples please", "assistant": "Added two apples."},
                                 {"user": "so what is on the list now then", "assistant": " ".join(["word"] * 20)}],
                       "requirements": ["two apples", "no pears"]})
    turns, reqs, err = AO.parse_dialogue(text, spec)
    assert err is None and len(turns) == 2 and reqs == ["two apples", "no pears"]
    assert AO.parse_dialogue(text.replace("apples please", "**apples**"), spec)[2] == "user_turn_style"
    assert AO.validate_written({"type": "retention", "n_user_turns": 2}, {"turns": [{}]}) == "turn_count"


def test_audio_only_generate_qa_fake_llm(tmp_path):
    from data_gen.sources import audio_only as AO

    calls = []

    class Fake:
        def chat(self, messages, **kw):
            calls.append(kw)
            text = messages[-1]["content"]
            if "Check this training conversation" in text:
                return json.dumps(dict.fromkeys(AO.CHECK_KEYS, True))
            m = re.search(r"Number of user turns: exactly (\d+)", text)
            if m:
                turn = {"user": "okay so what is next on our plan",
                        "assistant": "Next you pack the tent and the stove."}
                return json.dumps({"turns": [turn] * int(m.group(1)), "requirements": ["tent", "stove"]})
            n = int(re.search(r"EXACTLY (\d+) user turns", text).group(1))
            return json.dumps({"turns": [{"user": "um help me", "assistant": "Sure.", "checks": ["helps"]}] * n})

    cfg = {"sources": {"audio_only": {}}, "step2": {"audio_only": {
        "instruction_rounds": [{"round": 1, "counts": {"retention": 2}}],
        "dialogue_counts": {"retention": 0, "editing": 0, "state": 1, "correction": 0, "oasst2": 0}}}}
    ctx = sources.Context(cfg, "audio_only", tmp_path / "work")
    ctx.llm = lambda role: Fake()
    recs = AO.generate_qa(ctx)
    assert sorted(r["skill"] for r in recs) == ["mt_state", "retention", "retention"]
    assert {r["task_family"] for r in recs} == {"ao_recall"}
    assert all(r["question"] == r["meta"]["turns"][-1]["user"] for r in recs)
    n = len(calls)
    assert len(AO.generate_qa(ctx)) == 3 and len(calls) == n  # resumed from the cache: no new calls
    dry = sources.Context(cfg, "audio_only", tmp_path / "dry", dry_run=True)
    assert AO.generate_qa(dry) == [] and not (tmp_path / "dry").exists()


if __name__ == "__main__":
    from tests.test_sources import _run_as_script

    _run_as_script(dict(globals()))
