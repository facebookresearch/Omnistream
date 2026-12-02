# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/step4_spoken_rewrite.py: fail-closed validation, marker balance, judge fallback, end-to-end run.

Run: python3 -m pytest -q tests/test_step4.py   or   python3 tests/test_step4.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from data_gen import step4_spoken_rewrite as s4

REQUEST = {"rewrite_key": "k", "question": 'Did the man say "turn it off"?', "answer": "Yes, he did.", "lang": "en",
           "default_emotion": "concerned"}


def test_normalize_response_accepts_and_fails_closed():
    ok = s4.normalize_response(REQUEST, {"question": 'Did he say "turn it off"?', "answer": "Yep, he did.",
                                         "spoken_question": 'Wait, did he say "turn it off"?', "emotion": "Curious"})
    assert ok["status"] == "accepted" and ok["emotion"] == "curious" and ok["spoken_question"].startswith("Wait")
    quote = s4.normalize_response(REQUEST, {"question": "Did he ask to switch it off?", "answer": "Yes.",
                                            "spoken_question": "Did he ask to switch it off?", "emotion": "neutral"})
    assert quote["status"] == "fallback_original" and quote["failure"] == "quoted_speech_changed"
    assert quote["spoken_question"] == REQUEST["question"] and quote["answer"] == REQUEST["answer"]
    lang = s4.normalize_response(REQUEST, {"question": '他说了"turn it off"吗？', "answer": "是的。",
                                           "spoken_question": '他说了"turn it off"吗？'})
    assert lang["failure"] == "language_changed"
    assert s4.normalize_response(REQUEST, None)["failure"] == "missing_json_object"
    empty = s4.normalize_response(REQUEST, {"question": "x", "answer": "", "spoken_question": "x", "emotion": "odd"})
    assert empty["failure"] == "empty_required_field" and empty["emotion"] == "concerned"


def test_requests_are_keyed_and_rendered():
    rows = [{"id": "c#1", "source": "hd_epic", "need_type": "count", "lang": "en", "question_text": "How many eggs?",
             "gold_answer": "3 eggs.", "context": []},
            {"id": "d#0", "source": "hd_epic", "need_type": "count", "lang": "en", "question_text": "How many eggs?",
             "gold_answer": "3 eggs.", "context": []}]
    requests = s4.build_requests(rows)
    assert len(requests) == 1 and rows[0]["rewrite_key"] == rows[1]["rewrite_key"]
    req = next(iter(requests.values()))
    assert req["emotion"] == "matter_of_fact" and req["style"] in s4.STYLES
    assert "ORIGINAL QUESTION: How many eggs?\nORIGINAL ANSWER: 3 eggs.\n" in req["prompt"]
    assert '{\n  "question": "natural rewritten question",' in req["prompt"] and "{{" not in req["prompt"]
    assert "STYLE: " + req["style"] in req["prompt"] and "SOURCE: hd_epic" in req["prompt"]


def test_marker_targets_and_rebalance():
    assert s4._target_counts(20) == {"none": 8, "filler": 6, "so": 2, "wait": 1, "oh": 1, "hey": 1, "okay": 1}
    rows = [{"id": f"r{i}", "source": "x", "need_type": "count", "decision_type": "reactive", "lang": "en",
             "question_text": f"How many cups are there {i}?",
             "meta": {"rewrite": {"status": "accepted", "tts_text": f"Hmm, how many cups are there {i}?",
                                  "emotion": ("curious", "neutral", "urgent")[i % 3]}}} for i in range(20)]
    summary = s4.rebalance(rows)
    assert summary["marker_buckets"] == {"none": 8, "filler": 6, "so": 2, "wait": 1, "oh": 1, "hey": 1, "okay": 1}
    for row in rows:
        rw = row["meta"]["rewrite"]
        if rw["marker_bucket"] == "none":
            assert rw["tts_text"].startswith("How many") and rw["marker_prefix"] == ""
        else:
            assert re.match(r"^(Hmm|Um|Uh|So|Wait|Oh|Hey|Okay), how many", rw["tts_text"]), rw["tts_text"]
    assert s4.strip_marker("Hmm, so where is it?") == "where is it?"
    assert s4.prefix_case("Where is it?") == "where is it?"


def test_final_text_follows_the_judge():
    row = {"question_text": "Where is the lid?"}
    marked = {"meta": {"rewrite": {"status": "accepted", "tts_text": "Oh, where'd the lid go?",
                                   "marker_prefix": "Oh,"}}}
    same = s4.final_text(row, marked, {"same": True}, True)
    assert same == {"spoken_text": "Oh, where'd the lid go?", "text_source": "rewrite",
                    "fallback_texts": ["where'd the lid go?", "Where is the lid?"]}
    differs = s4.final_text(row, marked, {"same": False}, True)
    assert differs["spoken_text"] == "Oh, where is the lid?" and differs["text_source"] == "judge_fallback_original"
    assert s4.final_text(row, marked, None, True)["text_source"] == "judge_error_fallback_original"
    assert s4.final_text(row, marked, None, False)["text_source"] == "rewrite"
    failed = {"meta": {"rewrite": {"status": "fallback_original", "tts_text": "Where is the lid?",
                                   "marker_prefix": ""}}}
    assert s4.final_text(row, failed, None, True)["spoken_text"] == "Where is the lid?"


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        prompt = messages[-1]["content"]
        if prompt.startswith("You check a spoken rewrite"):
            return '{"same": false, "reason": "drops the count"}' if "sink" in prompt else '{"same": true}'
        question = re.search(r"ORIGINAL QUESTION: (.*)\n", prompt).group(1)
        answer = re.search(r"ORIGINAL ANSWER: (.*)\n", prompt).group(1)
        return json.dumps({"question": question, "answer": "Well, " + answer, "spoken_question": "So " + question,
                           "emotion": "curious"})


def test_run_end_to_end():
    convs = [
        {"conv_id": "chrono:a", "source_id": "hd_epic:v1", "kind": "multi", "meta": {"builder": "chronological",
                                                                                     "dataset": "hd_epic"},
         "turns": [{"qa_id": "q1", "question": "Where is the knife?", "answer": "On the board.", "skill": "spatial",
                    "mode": "reactive", "meta": {}},
                   {"qa_id": "q2", "question": "And the sponge, is it in the sink?", "answer": "Yes.",
                    "skill": "verify", "mode": "reactive", "meta": {}}]},
        {"conv_id": "single:p", "source_id": "egoexo4d:t:ego", "kind": "single", "meta": {"builder": "single"},
         "turns": [{"qa_id": "p1", "question": "", "answer": "Next, add the oil.", "skill": "next_step",
                    "mode": "proactive", "meta": {}}]},
        {"conv_id": "pt:sg", "source_id": "perception_test:v", "kind": "multi", "meta": {"builder": "sg",
                                                                                         "dataset": "perception_test"},
         "turns": [{"qa_id": "s1", "question": "Is the box open right now?", "answer": "No, it is closed.",
                    "skill": "object", "mode": "reactive", "meta": {}}]},
        {"conv_id": "tpl", "source_id": "perception_test:w", "kind": "single", "meta": {"builder": "single"},
         "turns": [{"qa_id": "t1", "question": "How many times did I clap?", "answer": "3 times.", "skill": "count",
                    "mode": "reactive", "meta": {"rewrite": False}}]},
        {"conv_id": "audio:d", "source_id": "audio_only:d", "kind": "audio_only", "meta": {"builder": "audio_dialogue"},
         "turns": [{"qa_id": "a1", "question": "Write a note to Sam.", "answer": "Hi Sam!", "mode": "reactive",
                    "meta": {}}]},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OMNISTREAM_WORKSPACE"] = tmp
        os.makedirs(os.path.join(tmp, "data", "step3_conversation"))
        with open(os.path.join(tmp, "data", "step3_conversation", "conversations.jsonl"), "w") as f:
            for c in convs:
                f.write(json.dumps(c) + "\n")
        llm = FakeLLM()
        report = s4.run({}, "all", client=llm)
        assert report["eligible_turns"] == 3 and llm.calls == 3 + 3
        out = {c["conv_id"]: c for c in map(json.loads, open(os.path.join(tmp, "data", s4.STEP,
                                                                           "conversations.jsonl")))}
        t1, t2 = out["chrono:a"]["turns"]
        assert t1["rewrite"]["status"] == "accepted" and t1["rewrite"]["text_source"] == "rewrite"
        assert t1["answer"] == "Well, On the board." and t1["rewrite"]["original_answer"] == "On the board."
        assert t1["question"] == "Where is the knife?" and t1["style"] in s4.STYLES
        assert t2["rewrite"]["text_source"] == "judge_fallback_original"
        assert t2["spoken_text"].lower().endswith("and the sponge, is it in the sink?")
        sg = out["pt:sg"]["turns"][0]
        assert sg["answer"] == "No, it is closed." and sg["rewrite"]["status"] == "accepted"  # dialogue: kept
        assert out["single:p"]["turns"][0]["rewrite"]["status"] == "skip_proactive"
        assert out["tpl"]["turns"][0]["spoken_text"] == "How many times did I clap?"
        assert out["audio:d"]["turns"][0]["rewrite"]["status"] == "skip_audio_only"
        again = s4.run({}, "all", client=llm)  # resumable: nothing new to call
        assert llm.calls == 6 and again["eligible_turns"] == 3


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
