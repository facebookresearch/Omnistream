# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the dataset adapters (data_gen/sources) and the task-family registry (data_gen/tasks.py).

Tiny synthetic annotation fixtures only: no network, no GPU, no media decoding. Runs under pytest or as
`python3.9 tests/test_sources.py`.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

from data_gen import sources, tasks
from omnistream.schema import check_qa


def _ctx(dataset, src_cfg, tmp_path, step2=None, **kw):
    cfg = {"sources": {dataset: src_cfg}, "step2": {dataset: step2} if step2 else {}}
    return sources.Context(cfg, dataset, tmp_path / "work", **kw)


def _valid(qas):
    for q in qas:
        probe = q if q["mode"] == "reactive" else {**q, "question": q["question"] or "-", "answer": q["answer"] or "-"}
        assert not check_qa(probe), (q["qa_id"], check_qa(probe))
        assert q["evidence"][1] <= q["question_time_s"] + 1e-6
        assert q["task_family"] in tasks.FAMILIES
        if q["mode"] == "proactive":
            assert q["answer_window"][0] >= q["question_time_s"] - 1e-6
            assert q["answer_window"][1] <= q["question_time_s"] + 3.0 + 1e-6
        assert q["answer_type"] == sources.ANSWER_TYPE[q["mode"]]


# ---------------------------------------------------------------------------------------------------------------
# registry, records, task families
# ---------------------------------------------------------------------------------------------------------------

def test_registry_context_and_unknown_keys(tmp_path):
    cfg = {"sources": {"hd_epic": {"root": "x"}, "ami": {"enabled": False}}}
    assert sources.enabled(cfg) == ["hd_epic"]
    ctx = sources.Context(cfg, "hd_epic", tmp_path)
    assert ctx.source["root"] == "x" and ctx.source["video_dir"] == ""
    assert ctx.select(list(range(10))) == list(range(10))
    sharded = sources.Context(cfg, "hd_epic", tmp_path, shard=1, num_shards=3, limit=2)
    assert sharded.select(list(range(10))) == [1, 4]
    for bad in ({"sources": {"hd_epic": {"rooot": "x"}}}, {"sources": {"not_a_dataset": {}}}):
        try:
            sources.enabled(bad) and sources.Context(bad, "hd_epic", tmp_path)
            raise AssertionError("typo accepted")
        except KeyError:
            pass


def test_make_qa_family_modality_and_prompt(tmp_path):
    qa = sources.make_qa("hd_epic", uid="u1", source_id="hd_epic:P01", skill="sound", mode="reactive",
                         question="What was that?", answer="A kettle.", question_time_s=12.0, evidence=(0, 12.0),
                         generator="annotation_rules", gt_source="native_label", required_modality="audio")
    assert qa["qa_id"] == "hd_epic:u1" and qa["task_family"] == "audio_reasoning" and not check_qa(qa)
    assert sources.modality_of(["audio", "vision"]) == "audio_visual" and sources.modality_of([]) == ""
    assert sources.silent_from_injects([30.0, 35.0, 80.0]) == [15.0, 57.5]
    text = sources.load_prompt("step2_window_qa_verify")
    assert text.startswith("You strictly verify ONE candidate") and not text.endswith("\n")
    assert sources.text_ok(["Where did I put my keys?"], "On the table.") == ""
    assert sources.text_ok(["Where did he put the keys?"], "x") == "question_perspective"
    assert sources.text_ok(["What happens in the video?"], "") == "meta_in_question"


def test_task_family_rules():
    f = tasks.family_of
    assert f({"dataset": "egoexo4d", "skill": "howto", "mode": "proactive"}) == "procedural"
    assert f({"dataset": "egoexo4d", "skill": "none", "mode": "silent"}) == "silent"
    assert f({"dataset": "ego4d", "skill": "describe", "mode": "reactive"}) == "scene_description"
    assert f({"dataset": "ego4d", "skill": "identify", "mode": "reactive"}) == "spatial_object"
    assert f({"dataset": "ami", "skill": "who_speaks", "mode": "reactive"}) == "audio_reasoning"
    assert f({"dataset": "audio_only", "skill": "voice_repair", "mode": "reactive"}) == "ao_corrections"
    assert f({"dataset": "audio_only", "skill": "open_ended", "mode": "reactive"}) == "ao_open_ended"
    pt = lambda skill, tags, area=None: f({"dataset": "perception_test", "skill": skill, "mode": "reactive",  # noqa
                                         "meta": {"pt_tags": tags, "pt_area": area}})
    assert pt("count", []) == "counting" and pt("object", ["action counting"]) == "counting"
    assert pt("object", [], "memory") == "recall" and pt("object", ["task completion"]) == "verification"
    assert pt("object", ["motion"]) == "temporal" and pt("object", ["motion", "occlusion"]) == "spatial_object"
    assert tasks.qa_type_skill("live_recall_before") == "temporal" and tasks.qa_type_skill("unlisted") == "recall"
    assert tasks.table1_row("procedural", "proactive") == "Proactive guidance"
    try:
        f({"dataset": "hd_epic", "skill": "mystery", "mode": "reactive"})
        raise AssertionError("unknown skill accepted")
    except ValueError:
        pass
    sup = tasks.support()
    assert "egoexo4d" in sup["silent"]["datasets"] and "rule" in {tasks.GENERATORS[g]["kind"]
                                                                  for g in sup["counting"]["generators"]}


def test_config_targets_are_consistent(monkeypatch):
    monkeypatch.setenv("OMNISTREAM_STORAGE", "/storage")
    monkeypatch.setenv("OMNISTREAM_WORKSPACE", "/workspace")
    from omnistream import config

    cfg = config.load(REPO / "configs" / "data" / "omnistream_instruct.yaml")
    assert set(cfg) == {"llm", "tts", "sources", "tasks", "step1", "step2", "step3", "step4", "step5", "step6", "export"}
    assert tasks.check_targets(cfg["tasks"], sources.ADAPTERS) == []
    fam = cfg["tasks"]["families"]
    assert sum(v["turns"] for k, v in fam.items() if not k.startswith("ao_")) == 70449
    assert sum(v["turns"] for k, v in fam.items() if k.startswith("ao_")) == 24170
    turns = sum(c["turns"] for views in cfg["tasks"]["sources"].values() for c in views.values())
    assert turns == cfg["tasks"]["totals"]["turns"] == 94619
    for name in sources.enabled(cfg):  # every section is accepted by its adapter (no typos, no missing keys)
        ctx = sources.Context(cfg, name, "/tmp/unused")
        assert set(ctx.source) == {"enabled", *getattr(ctx.module, "SOURCE_DEFAULTS", {})}
    bad = {"families": {"counting": {"turns": 1, "by_source": {"nowhere": 2}}}, "extra": 1}
    assert len(tasks.check_targets(bad, sources.ADAPTERS)) == 3


# ---------------------------------------------------------------------------------------------------------------
# annotation-rule adapters
# ---------------------------------------------------------------------------------------------------------------

def test_captaincook4d_rules(tmp_path):
    ann = tmp_path / "cc4d" / "annotation_json"
    ann.mkdir(parents=True)
    steps = [{"step_id": i, "description": d, "start_time": s, "end_time": e, "errors": err}
             for i, (d, s, e, err) in enumerate([
                 ("Pour-milk into the bowl", 5.0, 15.0, []),
                 ("Add-sugar to the bowl", 40.0, 50.0, [{"tag": "Measurement Error", "description": "too much sugar"}]),
                 ("Whisk-the mixture", 60.0, 80.0, [{"tag": "Missing Step", "description": "skipped"}]),
                 ("Add-salt", 120.0, 125.0, []),
                 ("Bake-the cake", -1, -1, [{"tag": "Missing Step", "description": "forgot to bake"}])])]
    (ann / "error_annotations.json").write_text(json.dumps([{"recording_id": "1_7", "is_error": True,
                                                             "step_annotations": steps}]))
    (ann / "step_annotations.json").write_text(json.dumps({"1_7": {"steps": steps}}))
    ctx = _ctx("captaincook4d", {"root": str(tmp_path / "cc4d")}, tmp_path)
    mod = sources.adapter("captaincook4d")
    assert [s["source_id"] for s in mod.sources(ctx)] == ["captaincook4d:1_7"]
    events = mod.native_events(ctx, mod.sources(ctx)[0])
    assert {e["kind"] for e in events} == {"step", "error"} and events == sorted(events, key=lambda e: e["t0"])
    rules = mod.rule_sets(ctx)[0]
    assert "1_7" in rules.clips("procedural_mistake") and "1_7" in rules.clips("count")
    qas = rules.emit("1_7")
    _valid(qas)
    skills = {q["skill"] for q in qas}
    assert {"procedural_mistake", "missing_step", "next_step", "count", "temporal", "recall", "verify", "howto",
            "none"} <= skills
    count = next(q for q in qas if q["skill"] == "count")
    assert count["answer"] == "2 times." and count["question"] == "How many times did I add something so far?"
    assert next(q for q in qas if q["skill"] == "missing_step")["question_time_s"] == 120.0


def test_hd_epic_rules(tmp_path):
    root = tmp_path / "hd"
    for d in ("vqa-benchmark", "audio-annotations", "youtube-links"):
        (root / d).mkdir(parents=True)
    (root / "youtube-links" / "HD_EPIC_YouTube_URLs.csv").write_text("video_id,youtube_url,duration\nP01-a,u,300\n")
    (root / "audio-annotations" / "HD_EPIC_Sounds.csv").write_text(
        "video_id,class,class_id,start_timestamp,stop_timestamp\n"
        "P01-a,tap,1,00:00:30.0,00:00:32.0\nP01-a,kettle,2,00:01:30.0,00:01:35.5\n")
    (root / "vqa-benchmark" / "fine_grained_how_recognition.json").write_text(json.dumps({"q1": {
        "inputs": {"video 1": {"id": "P01-a"}}, "question": "How did I open the jar?", "choices": ["a", "by twisting"],
        "correct_idx": 1}}))
    ctx = _ctx("hd_epic", {"root": str(root)}, tmp_path)
    mod = sources.adapter("hd_epic")
    rules = mod.rule_sets(ctx)[0]
    assert rules.clips("howto") == ["P01-a"] and rules.clips("recall") == ["P01-a"]
    qas = rules.emit("P01-a")
    _valid(qas)
    by = {q["skill"]: q for q in qas}
    assert by["howto"]["answer"] == "by twisting" and by["howto"]["question_time_s"] == 300.0
    assert by["recall"]["answer"] == "tap" and by["recall"]["question_time_s"] == 95.5
    assert sum(q["mode"] == "silent" for q in qas) == 2 and by["sound"]["required_modality"] == "audio"
    assert [e["text"] for e in mod.native_events(ctx, mod.sources(ctx)[0])] == ["tap", "kettle"]


def test_holoassist_rules(tmp_path):
    root = tmp_path / "ha"
    root.mkdir()
    conv = lambda t, e, p, x: {"start_time": t, "end_time": e, "purpose": p, "text": x}  # noqa: E731
    fg = lambda t, v, n, c="Correct Action": {"start_time": t, "fine_grained_action_attributes":  # noqa: E731
                                              {"Verb": v, "Noun": n, "Action Correctness": c}}
    rec = {"video_name": "R1", "taskType": "printer", "video_duration": {"seconds": 400},
           "initial_conversation": [conv(5, 7, "student: ask questions", "Is this the right cable?"),
                                    conv(8, 12, "instructor: answer", "Yes, plug it into the back port.")],
           "actions": [{"conversations": [conv(60, 62, "student: ask questions", "What do I do now?"),
                                          conv(63, 66, "instructor: correct the wrong action", "Use the other tray.")],
                        "fine_grained_actions": [fg(20, "grab", "paper_tray"), fg(30, "open", "lid"),
                                                 fg(70, "insert", "cartridge", "Wrong Action"),
                                                 fg(100, "close", "lid")]}]}
    (root / "R1.json").write_text(json.dumps(rec))
    ctx = _ctx("holoassist", {"root": str(root)}, tmp_path)
    mod = sources.adapter("holoassist")
    qas = mod.rule_sets(ctx)[0].emit("R1")
    _valid(qas)
    skills = [q["skill"] for q in qas]
    assert {"procedural_mistake", "verify", "howto", "who_speaks", "count", "temporal", "next_step"} <= set(skills)
    assert next(q for q in qas if q["skill"] == "verify")["answer"] == "Yes, plug it into the back port."
    assert next(q for q in qas if q["skill"] == "temporal")["answer"] == "You grab the paper tray."


def _egoexo_fixture(tmp_path, monkeypatch):
    root, ann = tmp_path / "ee", tmp_path / "ee" / "annotations"
    vid = root / "takes" / "t1" / "frame_aligned_videos" / "downscaled" / "448"
    vid.mkdir(parents=True)
    ann.mkdir(parents=True)
    for name in ("aria01_214-1.mp4", "cam01.mp4", "cam02.mp4", "ego_preview.mp4"):
        (vid / name).write_bytes(b"x" * 2048)
    take = {"take_uid": "t1", "capture_uid": "c1", "take_name": "cooking_1", "root_dir": "takes/t1",
            "parent_task_name": "Cooking", "task_name": "Omelet", "best_exo": "cam03",
            "frame_aligned_videos": {"aria01": {"rgb": {"readable_stream_id": "rgb",
                                                        "relative_path": "x/aria01_214-1.mp4"}},
                                     "cam01": {"0": {"relative_path": "x/cam01.mp4"}},
                                     "cam02": {"0": {"relative_path": "x/cam02.mp4"}}}}
    (root / "takes.json").write_text(json.dumps([take]))
    (ann / "splits.json").write_text(json.dumps({"split_to_take_uids": {"train": ["t1"]}}))
    segs = [{"step_id": i, "step_name": n, "start_time": s, "end_time": e}
            for i, (n, s, e) in enumerate([("crack eggs", 5, 15), ("whisk eggs", 50, 60), ("heat pan", 90, 100)])]
    (ann / "keystep_train.json").write_text(json.dumps({"annotations": {"t1": {"scenario": "Cooking",
                                                                              "segments": segs}}}))
    (ann / "expert_commentary_train.json").write_text(json.dumps({"annotations": {"t1": [{"commentary_data": [
        {"video_time": 40.0, "text": "You should have used a fork.", "error": False}]}]}}))
    (ann / "atomic_descriptions_train.json").write_text(json.dumps({"annotations": {"t1": [{"rejected": False,
        "descriptions": [{"text": "C cracks an egg", "timestamp": 6.0, "ego_visible": True, "subject": "C",
                          "best_exo": {"cam_id": "cam02"}},
                         {"text": "C whisks", "timestamp": 52.0, "ego_visible": False,
                          "best_exo": {"cam_id": "cam02"}}]}]}}))
    from data_gen.sources import egoexo4d

    monkeypatch.setattr(egoexo4d, "probe_media", lambda path: (120.0, True, "ego_preview" in str(path)))
    return egoexo4d, _ctx("egoexo4d", {"root": str(root), "annotations": str(ann), "probe_workers": 2}, tmp_path)


def test_egoexo4d_sessions_native_events_and_rules(tmp_path, monkeypatch):
    mod, ctx = _egoexo_fixture(tmp_path, monkeypatch)
    rows = mod.sources(ctx)
    by_view = {r["view"]: r for r in rows}
    assert set(by_view) == {"ego", "exo"} and by_view["exo"]["source_id"] == "egoexo4d:t1:exo"
    # best_exo (cam03) has no file: the annotators' majority best-exo camera is used
    assert by_view["exo"]["meta"]["cam"] == "cam02" and by_view["exo"]["meta"]["cam_policy"] == "atomic_best_exo_vote"
    assert by_view["ego"]["meta"]["audio_route"] == "unit_audio"
    exo_meta = by_view["exo"]["meta"]
    assert exo_meta["audio_route"] == "take_audio_from_ego_track" and exo_meta["audio_src"] == ""
    ev = mod.native_events(ctx, by_view["ego"])
    atomic = [e for e in ev if e["kind"] == "native_atomic"]
    assert [(e["text"], e["in_track"]) for e in atomic] == [("wearer: cracks an egg", True), ("wearer: whisks", False)]
    assert not any(e.get("in_track") for e in mod.native_events(ctx, by_view["exo"]))
    rules = mod.rule_sets(ctx)[0]
    qas = rules.emit("t1")
    _valid(qas)
    assert {q["source_id"] for q in qas} == {"egoexo4d:t1:ego"}
    assert {"temporal", "recall", "count", "next_step", "howto", "none"} <= {q["skill"] for q in qas}
    alert = next(q for q in qas if q["skill"] == "howto")
    assert alert["mode"] == "proactive" and alert["answer"] == "Heads up — You should have used a fork."


def test_egoexo4d_style_slots_and_text_gate():
    from data_gen.sources import egoexo4d as E

    tracks = [{"video_uid": "egoexo4d_t1_ego", "view": "ego", "duration_s": 70.0, "has_audio": False},
              {"video_uid": "egoexo4d_t1_exo", "view": "exo", "duration_s": 28.0, "has_audio": True}]
    slots = E.plan_slots(tracks, 14.0, 20261017)
    assert slots == E.plan_slots(tracks, 14.0, 20261017) and len(slots) == 5 + 2
    assert not any(s["style"] == "audiomc" for s in slots if s["video_uid"].endswith("_ego"))
    assert abs(sum(q[1] for q in E.QV_TYPES) - 1.0) < 1e-9


def test_ego4d_count_negative_and_conversations(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISTREAM_WORKSPACE", str(tmp_path))
    from data_gen.sources import ego4d as E

    ev = lambda t, text, mod="visual": sources.make_event(t, t, mod, text, "caption")  # noqa: E731
    timeline = {"source_id": "ego4d:v1", "dataset": "ego4d", "events": [
        ev(5, "you pick up a cup"), ev(9, "Speech: hello", "audio"), ev(20, "you pick up a plate"),
        ev(40, "you open the fridge")]}  # the verb pattern matches base forms
    rules = E.CountNegativeRules([timeline])
    assert rules.clips("count") == ["v1"] and rules.clips("negative") == ["v1"]
    qas = rules.emit("v1")
    _valid(qas)
    assert [(q["skill"], q["answer"]) for q in qas][0] == ("count", "2 times.")
    assert sum(q["skill"] == "negative" for q in qas) == 3
    avd = tmp_path / "data" / "step1_annotation" / "avd"
    avd.mkdir(parents=True)
    (avd / "qa_rows.jsonl").write_text(json.dumps({
        "id": "avd_p0_x", "need_type": "fact", "question_text": "Is this cheese still good?",
        "gold_answer": "It looks fresh.", "inject_time_s": 41.0, "evidence_window_s": [11.0, 41.0],
        "required_modality": ["vision"], "gt_source": "llm_regenerated_from_raw_avd",
        "query_audio_path": "/q.wav", "meta": {"video_uid": "v1"}}) + "\n")
    recs = E.conversation_records()
    _valid(recs)
    assert recs[0]["skill"] == "object" and recs[0]["origin"] == "asr"
    assert recs[0]["meta"]["query_audio_path"] == "/q.wav"
    live = E.rule_sets(sources.Context({"sources": {"ego4d": {}}}, "ego4d", tmp_path / "w"))[0]
    assert live.name == "ego4d_live" and live.clips("recall") == []


# ---------------------------------------------------------------------------------------------------------------
# Perception Test, AMI, paralinguistic (fixtures from the adapters' own rules)
# ---------------------------------------------------------------------------------------------------------------

def _pt_root(tmp_path):
    root = tmp_path / "pt"
    for d in ("annotations/train_annotations", "videos/train/videos", "manifest", "misc"):
        (root / d).mkdir(parents=True)
    (root / "manifest/valid_videos_ziplist.txt").write_text("\n".join(f"video_{900000 + i}" for i in range(5900)))
    (root / "misc/mc_question_valid_id_list.csv").write_text("")
    seg = lambda lab, a, b: {"label": lab, "timestamps": [int(a * 1e6), int(b * 1e6)], "parent_objects": []}  # noqa
    ann = {"video_1": {"metadata": {"split": "train", "num_frames": 900, "frame_rate": 30.0}, "object_tracking": [],
                       "action_localisation": [seg("Clapping hands", 2 + 1.6 * i, 2.6 + 1.6 * i) for i in range(3)],
                       "mc_question": [{"id": 1, "question": "Is the paper lined or plain?", "answer_id": 1,
                                        "options": ["lined", "plain"], "area": "memory", "tag": ["material"]}]}}
    (root / "annotations/train_annotations/all_train.json").write_text(json.dumps(ann))
    (root / "videos/train/videos/video_1.mp4").write_bytes(b"")
    return root


def test_perception_test_rows(tmp_path):
    ctx = sources.Context({"sources": {"perception_test": {"root": str(_pt_root(tmp_path))}}}, "perception_test",
                          tmp_path / "w")
    mod = sources.adapter("perception_test")
    assert [s["source_id"] for s in mod.sources(ctx)] == ["perception_test:video_1"]
    qas = mod.generate_qa(ctx)
    assert {q["meta"]["style"] for q in qas} == {"ptest_count_seg", "ptest_qa"}
    for q in qas:
        assert q["evidence"][1] <= q["question_time_s"]
        assert q["task_family"] == ("recall" if q["meta"]["style"] == "ptest_qa" else "counting")
        if q["meta"]["style"] == "ptest_count_seg":
            assert q["meta"]["count"] == len(q["meta"]["instances_s"]) >= 2


def test_ami_binding_candidates_and_heldout(tmp_path):
    U = lambda t0, spk, text, split="train": {"t0": t0, "t1": t0 + 3, "spk": spk, "text": text, "split": split}  # noqa
    tl = {"ES2002a": [U(1, "A", "HI I'M SARAH THE PROJECT MANAGER TODAY"),
                      U(12, "A", "THE REMOTE CONTROL SHOULD BE CURVED AND BRIGHT YELLOW")],
          "ES2004a": [U(1, "X", "I'M PETER THE PROJECT MANAGER", "test")]}
    (tmp_path / "tl.json").write_text(json.dumps(tl))
    ctx = sources.Context({"sources": {"ami": {"timelines": str(tmp_path / "tl.json")}}}, "ami", tmp_path / "w")
    mod = sources.adapter("ami")
    assert [s["source_id"] for s in mod.sources(ctx)] == ["ami:ES2002a"]
    ask = lambda p: ({"is_own_name": True, "name": "Sarah"} if '"SARAH"' in p  # noqa: E731
                     else {"name": "Peter", "t0": 1} if "participant (speaker X)" in p else {})
    bind = mod.bind_names(tl, ask, ctx.params)
    assert bind["ES2002a"]["A"]["name"] == "Sarah" and bind["ES2004a"]["X"]["name"] == "Peter"
    cands = mod.build_candidates(tl, bind, random.Random(0), ctx.params)
    assert sorted(c["kind"] for c in cands if c["mid"] == "ES2002a") == ["pos", "role"]
    assert mod.answer_for("role", "What's the name of the project manager?", "Sarah", "x") == \
        "The project manager is Sarah."
    kept, rep = mod.filter_rows([{"videos": ["ami_whosp_ES2004a_X_15_pos.mp4"]}, {"videos": ["ES2002a.mp4"]}])
    assert len(kept) == 1 and rep["ami_heldout_rows_excluded"] == 1


def test_paralinguistic_pairs_and_design(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISTREAM_WORKSPACE", str(tmp_path / "ws"))
    from data_gen.sources import paralinguistic as P

    meta = P.SOUND_META()
    assert len(meta) == 29 and not P.compatible(meta[0], meta[1])  # same acoustic family
    car = next(m for m in meta if m["key"] == "car_horn")
    train = next(m for m in meta if m["key"] == "train_horn")
    assert not P.compatible(car, train)
    clips = [(f"{i:04d}abcd", f"{i:04d}abcd_{i:07d}.mp4") for i in range(8)]
    a, b = P.build_items(5, list(clips), 13), P.build_items(5, list(clips), 13)
    assert a == b and [x["item_id"] for x in a] == [f"AMB_{i:04d}" for i in range(5)]
    for it in a:
        assert it["variant_a"]["gt"] != it["variant_b"]["gt"]
        assert it["variant_a"]["reject"] == it["variant_b"]["accept"]
    refs, cdir = tmp_path / "refs", tmp_path / "clips"
    refs.mkdir()
    cdir.mkdir()
    for uid, name in clips[:4]:
        (cdir / name).write_bytes(b"x")
        (refs / f"{uid}.wav").write_bytes(b"x")
    cfg = {"sources": {"paralinguistic": {"clips_dir": str(cdir), "refs_dir": str(refs)}},
           "step2": {"paralinguistic": {"n_items": 3}}}
    ctx = sources.Context(cfg, "paralinguistic", tmp_path / "work", dry_run=True)
    qas = P.generate_qa(ctx)
    assert len(qas) == 6 and len(P.sources(ctx)) == 6
    assert {q["task_family"] for q in qas} == {"audio_reasoning"}
    assert all(q["evidence"] == [0.0, q["question_time_s"]] and q["required_modality"] == "audio" for q in qas)
    assert not (tmp_path / "ws").exists()
    rep = tmp_path / "l1.json"
    rep.write_text('{"items": [{"id": "AMB_0002", "passed": true}]}')
    cfg["step2"]["paralinguistic"]["layer1_report"] = str(rep)
    ctx = sources.Context(cfg, "paralinguistic", tmp_path / "work", dry_run=True)
    assert [it["item_id"] for it in P.designs(ctx)] == ["AMB_0002"]


def _run_as_script(namespace):
    """Run every test_* function without pytest (tmp_path / monkeypatch provided by small stand-ins)."""
    import inspect
    import tempfile

    class MonkeyPatch:
        def __init__(self):
            self._undo = []

        def setenv(self, key, value):
            self._undo.append(("env", key, os.environ.get(key)))
            os.environ[key] = str(value)

        def setattr(self, obj, name, value):
            self._undo.append(("attr", (obj, name), getattr(obj, name)))
            setattr(obj, name, value)

        def undo(self):
            for kind, key, old in reversed(self._undo):
                if kind == "attr":
                    setattr(key[0], key[1], old)
                elif old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

    failed = 0
    for name, fn in sorted(namespace.items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        params = inspect.signature(fn).parameters
        mp = MonkeyPatch()
        kwargs = {"tmp_path": Path(tempfile.mkdtemp()), "monkeypatch": mp}
        try:
            fn(**{k: v for k, v in kwargs.items() if k in params})
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        finally:
            mp.undo()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _run_as_script(dict(globals()))
