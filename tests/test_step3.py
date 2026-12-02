# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/step3_conversation.py on tiny synthetic QA pools, annotations and fake LLM clients.

Run: python3 -m pytest -q tests/test_step3.py   or   python3 tests/test_step3.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from data_gen import step3_conversation as s3


def qa(uid, t, question, answer, skill="temporal", source_id="hd_epic:v1", dataset="hd_epic", mode="reactive",
       meta=None, family="temporal"):
    return {"qa_id": f"{dataset}:{uid}", "source_id": source_id, "dataset": dataset, "skill": skill, "mode": mode,
            "question": question, "answer": answer, "question_time_s": t, "evidence": [max(0.0, t - 5), t],
            "generator": "annotation_rules", "task_family": family, "meta": meta or {}}


SOURCES = {
    "hd_epic:v1": {"source_id": "hd_epic:v1", "dataset": "hd_epic", "video_path": "/v/v1.mp4", "audio_path": None,
                   "duration_s": 300.0, "view": "ego", "split": "train", "meta": {"native_id": "v1"}},
    "hd_epic:v2": {"source_id": "hd_epic:v2", "dataset": "hd_epic", "video_path": "/v/v2.mp4", "audio_path": None,
                   "duration_s": 300.0, "view": "ego", "split": "train", "meta": {"native_id": "v2"}},
}


def pool():
    return [
        qa("a", 10.0, "What did I do first?", "You washed the tomatoes."),
        qa("b", 11.0, "What did I do right after that?", "You dried them."),           # too close to a
        qa("c", 20.0, "Where is the knife?", "On the cutting board.", skill="spatial", family="spatial_object"),
        qa("d", 30.0, "Where is the knife?", "In the sink.", skill="spatial", family="spatial_object"),  # same subject
        qa("e", 40.0, "Did I already add salt?", "Yes.", skill="verify", family="verification"),
        qa("f", 50.0, "Ok.", "Ok.", skill="recall", family="recall"),                   # backchannel fragment
        qa("g", 15.0, "Which of these is the pan?", "The left one.", skill="object", source_id="hd_epic:v2",
           family="spatial_object"),
        qa("h", 25.0, "What sound did I just hear?", "A kettle whistling.", skill="sound", source_id="hd_epic:v2",
           family="audio_reasoning"),
    ]


def test_long_reactive_dedups_content_and_respects_the_speaking_gap():
    usable = [q for q in pool() if q["source_id"] == "hd_epic:v1" and s3.usable_reactive(q, SOURCES["hd_epic:v1"])]
    assert [q["qa_id"] for q in usable] == ["hd_epic:a", "hd_epic:b", "hd_epic:c", "hd_epic:d", "hd_epic:e"]
    picked = s3.long_reactive(usable)
    assert [q["qa_id"] for q in picked] == ["hd_epic:a", "hd_epic:c", "hd_epic:e"]
    assert s3.touched_events(pool()[2]) == {"knife"} and s3.touched_events(pool()[4]) == {"add salt"}


def test_chronological_plan_and_single_backfill():
    convs, singles = s3.chronological_plan(pool(), SOURCES, s3.DEFAULTS["chronological"])
    assert len(convs) == 1 and [q["qa_id"] for q in convs[0]["turns"]] == ["hd_epic:a", "hd_epic:c", "hd_epic:e"]
    assert convs[0]["conv_id"].startswith("chrono:hd_epic:")
    # v2 has one usable turn ("which of these" is an annotation-style question): the sound QA becomes a single
    assert [q["qa_id"] for q in singles] == ["hd_epic:h"]


def test_naturalize_regenerates_flagged_turns_and_applies_only_accepted_rewrites():
    turns = [{"turn_index": 0, "need_type": "temporal", "question": "What did I do first?",
              "gold_answer": "You washed the tomatoes.", "is_followup": False},
             {"turn_index": 1, "need_type": "spatial", "question": "Where is the knife?",
              "gold_answer": "On the cutting board.", "is_followup": True},
             {"turn_index": 2, "need_type": "verify", "question": "Did I already add salt?", "gold_answer": "Yes.",
              "is_followup": True}]
    knife = {"turn_index": 1, "question": "And the knife, where's it now?", "answer": "On the cutting board."}
    salt = {"turn_index": 2, "question": "You said salt earlier, did I add it?", "answer": "Yes."}
    drafts = [{"turns": [knife, salt]},
              {"turns": [knife, {"turn_index": 2, "question": "Oh, did I add the salt already?", "answer": "Yes."}]}]
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return drafts[len(prompts) - 1]

    def verify(prompt):
        return {"turns": [{"turn_index": 1, "decision": "accept"}, {"turn_index": 2, "decision": "accept"}]}

    rewrite, verdict = s3.naturalize(turns, generate, verify, max_rounds=3)
    assert len(prompts) == 2 and "FIX exactly these turns" in prompts[1]
    assert '"question": "Where is the knife?"' in prompts[0]
    assert s3.accepted_rewrites({"rewrite": rewrite, "verdict": verdict}) == {
        1: "And the knife, where's it now?", 2: "Oh, did I add the salt already?"}
    flagged = s3.deterministic_overrides({"turns": [{"turn_index": 2, "decision": "accept"}]}, turns, drafts[0])
    assert flagged["turns"][0]["decision"] == "fix" and "banned_explicit_callback" in flagged["turns"][0]["issue"]
    lost = s3.deterministic_overrides({"turns": [{"turn_index": 1, "decision": "accept"}]},
                                      [{"turn_index": 1, "gold_answer": "3 times"}],
                                      {"turns": [{"turn_index": 1, "question": "How often?", "answer": "twice"}]})
    assert "number_changed" in lost["turns"][0]["issue"]
    dropped = {"rewrite": rewrite, "verdict": {"turns": [{"turn_index": 1, "decision": "drop"}]}}
    assert s3.accepted_rewrites(dropped) == {}


def test_fix_self_count():
    turns = [s3._turn("q0", "How many questions have I asked you so far?", "Two.", 1.0, 0),
             s3._turn("q1", "Where is the cup?", "On the table.", 5.0, 1),
             s3._turn("q2", "What did I do then?", "You sat down.", 9.0, 2),
             s3._turn("q3", "How many questions have I asked so far?", "One.", 13.0, 3)]
    kept, recomputed, dropped = s3.fix_self_count(turns)
    assert (recomputed, dropped) == (1, 1) and [t["qa_id"] for t in kept] == ["q1", "q2", "q3"]
    assert kept[-1]["answer"] == "You've asked 2 questions so far." and kept[-1]["depends_on"] == [0, 1]


def test_audio_dialogue_keeps_its_turns():
    q = qa("d1", 0.0, "Read me the list.", "Eggs and milk.", skill="mt_state", source_id="audio_only:d1",
           dataset="audio_only", family="ao_recall",
           meta={"turns": [{"user": "Add eggs to my list.", "assistant": "Added eggs."},
                           {"user": "And milk.", "assistant": "Added milk."},
                           {"user": "Read me the list.", "assistant": "Eggs and milk."}],
                 "system": None, "requirements": ["mentions eggs"]})
    conv = s3.qa_conversation(q, None, s3.DEFAULTS)
    assert conv["kind"] == "audio_only" and conv["meta"]["builder"] == "audio_dialogue"
    assert [t["question_time_s"] for t in conv["turns"]] == [0.0, 1.0, 2.0]
    assert conv["turns"][2]["depends_on"] == [0, 1] and conv["meta"]["requirements"] == ["mentions eggs"]
    window_qa = {**qa("w1", 30.0, "What is this?", "A whisk."), "generator": "video_windows"}
    single = s3.qa_conversation(window_qa, SOURCES["hd_epic:v1"], s3.DEFAULTS)
    assert single["kind"] == "single" and single["meta"]["question_anchor"] == "end"


def test_spoken_question_lists_become_one_turn_with_context_requests():
    item = qa("ee1", 40.0, "And what am I holding now?", "A wrench.", skill="object", source_id="egoexo4d:t1:exo",
              dataset="egoexo4d", family="spatial_object",
              meta={"turns": [{"t": 20.0, "question": "What did I just pick up?"},
                              {"t": 40.0, "question": "And what am I holding now?"}], "rewrite": False,
                    "clip_start_s": 10.0})
    conv = s3.qa_conversation(item, None, s3.DEFAULTS)
    assert conv["kind"] == "single" and len(conv["turns"]) == 1
    turn = conv["turns"][0]
    assert turn["request_time_s"] == 40.0 and turn["answer"] == "A wrench."
    assert turn["context_requests"] == [{"time_s": 20.0, "question": "What did I just pick up?"}]
    assert conv["meta"]["clip_start_s"] == 10.0 and conv["meta"]["rewrite"] is False
    alert = qa("pa1", 50.0, "Tell me when I start sanding.", "You just started sanding.", skill="next_step",
               source_id="egoexo4d:t1:ego", dataset="egoexo4d", mode="proactive", family="procedural",
               meta={"turns": [{"t": 30.0, "question": "Tell me when I start sanding."}]})
    alert["answer_window"] = [50.0, 53.0]
    turn = s3.qa_conversation(alert, None, s3.DEFAULTS)["turns"][0]
    assert turn["request_time_s"] == 30.0 and turn["question_time_s"] == 50.0 and turn["answer_window"] == [50.0, 53.0]
    assert turn["context_requests"] == []


def pt_annotations():
    us = 1e6
    return {"video_10": {
        "metadata": {"split": "train", "num_frames": 600, "frame_rate": 10.0},
        "object_tracking": [{"id": 1, "label": "cup", "timestamps": [1 * us]}, {"id": 2, "label": "box",
                                                                               "timestamps": [1 * us]},
                            {"id": 3, "label": "book", "timestamps": [1 * us]}],
        "action_localisation": [
            {"label": "Putting something into something", "timestamps": [5 * us, 6.5 * us], "parent_objects": [1, 2]},
            {"label": "Taking something out of something", "timestamps": [15 * us, 16.5 * us],
             "parent_objects": [1, 2]},
            {"label": "Opening something", "timestamps": [22 * us, 23.5 * us], "parent_objects": [2]},
            {"label": "Showing something to the camera", "timestamps": [30 * us, 31.5 * us], "parent_objects": [3]},
            {"label": "Closing something", "timestamps": [40 * us, 41.5 * us], "parent_objects": [2]},
        ]}}


def test_perception_test_dialogues_are_well_formed():
    videos = s3.pt_load_videos(pt_annotations(), s3.Path("/pt/videos"), set(), check_files=False)
    assert len(videos) == 1 and sum(s["usable"] for s in videos[0]["segs"]) == 5
    found = {"sg": None, "md": None}
    for seed in range(40):
        for typ in found:
            if found[typ] is None:
                rng, persp = random.Random(seed), s3.Persp("first" if seed % 2 else "observer")
                found[typ] = (s3.make_sg(videos[0], rng, s3.Balance(), persp) if typ == "sg"
                              else s3.make_md(videos[0], rng, persp))
    for typ, conv in found.items():
        assert conv is not None, typ
        times = [t["t"] for t in conv["turns"]]
        assert len(times) >= 2 and all(b - a >= 3.0 - 1e-6 for a, b in zip(times, times[1:]))
        assert all(t["question"].endswith("?") and t["reference"] for t in conv["turns"])
    items, stats = s3.pt_round(videos, dict(s3.ROUND_KEYS, pt_sg=1, pt_md=1, pt_max_per_video=2), set())
    assert items and all(it["id"].startswith("perception_test:pt_") for it in items)
    conv = s3.dialogue_conversation(items[0], "perception_test:video_10", {"dataset": "perception_test"},
                                    s3.settings({}))
    assert conv["kind"] == "multi" and conv["meta"]["question_anchor"] == "end"
    assert conv["turns"][0]["task_family"] in ("recall", "spatial_object")


class FakeClient:
    def __init__(self, fn, model="fake"):
        self.fn, self.model, self.prompts = fn, model, []

    def chat(self, messages, **kwargs):
        self.prompts.append(messages[-1]["content"])
        return self.fn(messages[-1]["content"])


def test_egoexo_dialogue_written_and_verified_turn_by_turn():
    events = [{"t": float(t), "channel": "visual", "text": f"the wearer handles item {t}"} for t in range(0, 200, 4)]
    writer = FakeClient(lambda p: json.dumps({"ok": True, "turns": [
        {"at": -10, "question": "What did I just pick up?", "answer": "You picked up a red cup.", "dep": "first"},
        {"at": 0, "question": "Where did I put it?", "answer": "You put it on the table.", "dep": "where_now"}]}))
    checker = FakeClient(lambda p: '{"same": true}' if p.startswith("Do these two answers") else
                         '{"answer": "matches", "ambiguous": false}')
    slot = {"video_uid": "egoexo4d:take1:ego", "type": "md", "seg": [100.0, 200.0], "seed": "egoexo4d:take1:ego:3"}
    track = {"video_uid": slot["video_uid"], "view": "ego", "duration_s": 200.0}
    item, status = s3.make_ee_item(slot, track, events, writer, checker)
    assert status == "ok" and len(item["turns"]) == 2, status
    assert item["turns"][1]["t"] - item["turns"][0]["t"] >= 4.0 and item["clip_start_s"] <= item["turns"][0]["t"] - 4
    assert "FACTS" in writer.prompts[0] and len(checker.prompts) == 4
    assert s3.text_gate("What is in the video now?", "A cup.") == "meta_in_question"
    assert s3.text_gate("Is that the one you said?", "Yes, it is.") == ""
    assert s3.text_ok(["Where did he go?"], "") == "question_perspective"
    bad = FakeClient(lambda p: json.dumps({"ok": False}))
    assert s3.make_ee_item(slot, track, events, bad, checker) == (None, "write_declined")


def test_plan_slots_and_round_skips():
    tracks = [{"video_uid": "egoexo4d:t:ego", "duration_s": 100.0}]
    slots = s3.plan_slots(tracks, 45.0, ["md", "sg"])
    assert [s["seg"] for s in slots] == [[0.0, 50.0], [50.0, 100.0]] and slots[0]["seed"] == "egoexo4d:t:ego:0"
    used = [{"slot": "egoexo4d:t:ego:0", "video_id": "egoexo4d:t:ego", "clip_start_s": 10.0, "turns": [{"t": 30.0}]}]
    plan = s3.ee_round_plan(tracks, dict(s3.ROUND_KEYS, ee_every_s=45.0), used)
    assert [s["seed"] for s in plan] == ["egoexo4d:t:ego:1"]
    plan = s3.ee_round_plan(tracks, dict(s3.ROUND_KEYS, ee_every_s=20.0, ee_seed_tag="w_", ee_skip_overlap=True), used)
    assert all(not (s["seg"][0] < 30.0 and s["seg"][1] > 10.0) for s in plan) and len(plan) == 3


def test_assemble_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OMNISTREAM_WORKSPACE"] = tmp
        data_dir = os.path.join(tmp, "data")
        for sub in ("step1_annotation", "step2_qa"):
            os.makedirs(os.path.join(data_dir, sub))
        with open(os.path.join(data_dir, "step1_annotation", "sources.jsonl"), "w") as f:
            for s in SOURCES.values():
                f.write(json.dumps(s) + "\n")
        with open(os.path.join(data_dir, "step2_qa", "pool.jsonl"), "w") as f:
            for q in pool():
                f.write(json.dumps(q) + "\n")
        other = [qa("x1", 12.0, "What am I holding?", "A spoon.", skill="object", source_id="hd_epic:v2",
                    family="spatial_object"),
                 qa("d1", 0.0, "And now?", "Done.", skill="voice_editing", source_id="audio_only:d1",
                    dataset="audio_only", family="ao_corrections",
                    meta={"turns": [{"user": "Write hi to Sam.", "assistant": "Hi Sam!"},
                                    {"user": "Make it formal.", "assistant": "Dear Sam, hello."}]})]
        with open(os.path.join(data_dir, "step2_qa", "qa.jsonl"), "w") as f:  # finalized QA: pool rows + the rest
            for q in pool() + other:
                f.write(json.dumps(q) + "\n")
        cfg = {"step3": {"dialogue": {"perception_test": {"enabled": False}, "egoexo4d": {"enabled": False}}}}
        st = s3.settings(cfg)
        data = s3.load_inputs(st)
        assert len(data["chronological"]) == 8 and len(data["qa"]) == 2
        work = s3.paths.data_dir(s3.STEP)
        plans, _ = s3.chronological_plan(data["chronological"], data["sources"], st["chronological"])
        with open(work / "follow_up.shard-000-of-001.jsonl", "w") as f:
            f.write(json.dumps({"conv_id": plans[0]["conv_id"],
                                "rewrite": {"turns": [{"turn_index": 1, "question": "And the knife?"}]},
                                "verdict": {"turns": [{"turn_index": 1, "decision": "accept"}]}}) + "\n")
        report = s3.assemble(cfg, st, data, work)
        convs = [json.loads(line) for line in open(work / "conversations.jsonl")]
        assert report["totals"]["by_builder"] == {"chronological": 2, "single": 1, "audio_dialogue": 1}
        chrono = next(c for c in convs if c["conv_id"] == plans[0]["conv_id"])
        assert chrono["kind"] == "multi" and chrono["turns"][1]["question"] == "And the knife?"
        assert chrono["turns"][1]["question_written"] == "Where is the knife?"
        assert chrono["meta"]["video_path"] == "/v/v1.mp4" and chrono["meta"]["question_anchor"] == "start"
        assert sorted(c["kind"] for c in convs) == ["audio_only", "multi", "single", "single"]


def test_settings_reject_unknown_keys():
    try:
        s3.settings({"step3": {"follow_up": {"temprature": 0.1}}})
    except KeyError as error:
        assert "temprature" in str(error)
    else:
        raise AssertionError("unknown key accepted")


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
