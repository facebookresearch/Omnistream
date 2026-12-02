# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for omnistream/leakindex.py (synthetic benchmark manifests; runs without scikit-learn).

Run: python3 -m pytest -q tests/test_leakindex.py   or   python3 tests/test_leakindex.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from omnistream import io
from omnistream import leakindex as L

UUID = "0d4ed1f2-6a52-4f2e-9a43-000000000001"
QIVD = [{"question": "What color is the mug on the left side of the table?", "answer": "It is blue.",
         "video": f"/bench/qivd/{UUID}.mp4", "system_prompt": "you are a helpful assistant that answers questions"},
        {"question_text": "Am I holding a screwdriver?", "choices": ["yes", "no"]}]
AUDIOMC = [{"turns": [{"user_transcripts": "remind me to water the plants every morning at seven"},
                      {"reference": "Sure, I will remind you to water the plants every morning at seven o'clock."}],
            "audio": "/bench/audiomc/clip_017.wav"}]


def build(tmp):
    qivd = os.path.join(tmp, "qivd.jsonl")
    io.write_jsonl(qivd, QIVD)
    audiomc = os.path.join(tmp, "audiomc.json")
    with open(audiomc, "w") as f:
        json.dump({"rows": AUDIOMC}, f)
    return L.LeakIndex.build({"qivd": qivd, "audiomc": audiomc, "heldout": [{"question_text": "What did I cut?"}]})


def test_fingerprints():
    with tempfile.TemporaryDirectory() as tmp:
        idx = build(tmp)
    assert UUID in idx.uuids and idx.uuids[UUID] == {"qivd"}
    assert {f"{UUID}.mp4", UUID, "clip_017.wav", "clip_017"} <= idx.basenames
    assert "what color is the mug on the left side of the table" in idx.questions
    assert idx.questions["remind me to water the plants every morning at seven"] == "audiomc"
    assert not any("helpful assistant" in g for g in idx.grams8)   # system prompts are not fingerprinted
    assert idx.counts["qivd"]["questions"] == 2 and idx.report()["questions"] == 4


def test_check_user_text():
    with tempfile.TemporaryDirectory() as tmp:
        idx = build(tmp)
    assert idx.check_user_text("Am I holding a screwdriver?") == ["exact:qivd", "5gram_containment:qivd"]
    assert idx.check_user_text("hey what color is the mug on the left side of the table now")[0] == "8gram:qivd"
    assert idx.check_user_text("color is the mug on the right?") == ["5gram_containment:qivd"]   # 2 of 3 5-grams
    assert idx.check_user_text("so am I holding a screwdriver") == []                            # 1 of 2 5-grams
    assert idx.check_user_text("What is the weather like in the garden?") == []
    assert idx.check_user_text("") == []


def test_near_dup_pure_python():
    with tempfile.TemporaryDirectory() as tmp:
        idx = build(tmp)
    sims = idx.near_dup(["Am I holding a screwdriver?", "am i holding a screw driver", "Totally unrelated words"])
    assert abs(sims[0][0] - 1.0) < 1e-9 and sims[0][1] == "qivd"
    assert 0.6 < sims[1][0] < 1.0
    assert sims[2][0] < 0.5
    assert idx.near_dup([]) == [] and L.LeakIndex().near_dup(["x"]) == [(0.0, None)]


def test_char_wb_matches_scikit_learn_definition():
    assert L._char_wb("ab") == [" ab", "ab ", " ab "]          # a short word counts once per order it reaches
    assert L._char_wb("a") == [" a "]
    assert L._char_wb("abc")[:4] == [" ab", "abc", "bc ", " abc"]
    tf = L._CharTfidf(["ab", "ab cd"])
    # smooth idf: ln((1 + n) / (1 + df)) + 1
    assert abs(tf.idf[" cd"] - (math.log(3 / 2) + 1)) < 1e-12 and abs(tf.idf[" ab"] - 1.0) < 1e-12
    score, j = tf.best("ab")
    assert j == 0 and abs(score - 1.0) < 1e-9


def test_turn_reason_media_and_uuid_gates():
    with tempfile.TemporaryDirectory() as tmp:
        idx = build(tmp)
    assert idx.turn_reason(["Am I holding a screwdriver?"], "Yes.", [1.0]) == "leak_question"
    assert idx.turn_reason(["fine question here"], "ok", [0.95]) == "leak_question_tfidf"
    answer = "Sure, I will remind you to water the plants every morning at seven o'clock."
    assert idx.turn_reason(["fine question here"], answer, [0.1]) == "leak_answer_8gram"
    assert idx.turn_reason(["fine question here"], L.SILENT, [0.1]) is None
    assert idx.media_hits([f"/train/{UUID}.mp4", "/train/other.mp4"]) == [f"basename:{UUID}.mp4"]
    assert idx.uuid_hits([f"ego4d:{UUID}", "no id"]) == [f"uuid:{UUID}"]


def test_build_from_export_spec():
    with tempfile.TemporaryDirectory() as tmp:
        old = os.environ.get("OMNISTREAM_WORKSPACE")
        os.environ["OMNISTREAM_WORKSPACE"] = tmp
        try:
            try:
                L.LeakIndex.build()
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("build() without a spec must fail")
            manifest = os.path.join(tmp, "qivd.jsonl")
            io.write_jsonl(manifest, QIVD)
            spec = os.path.join(tmp, "data", "export", L.SPEC_FILE)
            os.makedirs(os.path.dirname(spec))
            with open(spec, "w") as f:
                json.dump({"benchmarks": {"qivd": manifest}, "near_dup_threshold": 0.8}, f)
            idx = L.LeakIndex.build()
            assert idx.threshold == 0.8 and idx.check_user_text("Am I holding a screwdriver?")
        finally:
            if old is None:
                os.environ.pop("OMNISTREAM_WORKSPACE", None)
            else:
                os.environ["OMNISTREAM_WORKSPACE"] = old


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
