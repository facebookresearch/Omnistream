# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for paper step 1 (data_gen/step1_annotation.py): deletion-only caption verification, caption units, timeline
events, speech timelines and the Ego4D conversation candidates.

Synthetic fixtures only (no network, no GPU, no ffmpeg). Runs under pytest or as `python3.9 tests/test_step1.py`.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _step1(tmp_path):
    os.environ.setdefault("OMNISTREAM_WORKSPACE", str(Path(tmp_path) / "ws"))
    from data_gen import step1_annotation

    return importlib.reload(step1_annotation)


def test_step1_deletion_only_validator(tmp_path):
    m = _step1(tmp_path)
    cand = {"scene": "a small kitchen", "people": [], "objects": [], "scene_changes": [], "uncertain_observations": [],
            "actions": [{"start_offset_s": 1.0, "end_offset_s": 2.0, "actor": "wearer", "description": "opens a jar",
                         "visibility": "direct", "confidence": 0.9}]}
    m.validate_visual_edit(cand, {**cand, "scene": "a kitchen", "actions": []})  # deletions only: accepted
    for bad in ({**cand, "scene": "a big kitchen"},                                   # inserted word
                {**cand, "actions": [{**cand["actions"][0], "end_offset_s": 3.0}]},  # changed number
                {k: v for k, v in cand.items() if k != "objects"}):                  # dropped top-level field
        try:
            m.validate_visual_edit(cand, bad)
            raise AssertionError("non-deletion edit accepted")
        except m.DeletionOnlyViolation:
            pass
    assert m.extract_json_text('ok {"a": "}", "b": {}} x') == '{"a": "}", "b": {}}'


def test_step1_units_events_speech_avd(tmp_path):
    m = _step1(tmp_path)
    src = {"source_id": "egoexo4d:t:exo", "dataset": "egoexo4d", "view": "exo", "video_path": "v.mp4",
           "duration_s": 180.3, "meta": {"native_id": "t", "caption": True, "audio_src": "a.mp4", "take_uid": "t"}}
    units = m.caption_units(src, 90.0, 0.5, tmp_path)
    assert [u["end_s"] for u in units] == [90.0, 180.0] and units[0]["audio_route"] == "take_audio_from_ego_track"
    vis = m.normalize_visual({"scene": "lab", "actions": [{"start_offset_s": 2, "end_offset_s": 30, "actor": "wearer",
                                                           "description": "pours water"}]}, 1, 10.0, 20.0)
    chunk = {"task_id": "u:001", "caption_unit_uid": "u", "chunk_id": 1, "parent_start_s": 100.0,
             "parent_end_s": 110.0, "unit_start_s": 90.0, "visual": vis, "audio": {}}
    events = [m.caption_event(e) for e in m.events_for_chunk(chunk)] * 2
    assert [(e["t0"], e["kind"]) for e in m.deduplicate(events)] == [(100.0, "scene"), (102.0, "action")]
    clip = {"clip_uid": "c", "video_start_sec": 50.0, "camera_wearer": {"person_id": 1},
            "persons": [{"person_id": "2", "voice_segments": [{"start_time": 1.0, "end_time": 2.0}]}],
            "transcriptions": [{"person_id": "1", "transcription": "what is that", "start_time_sec": 0.0,
                                "end_time_sec": 1.5, "video_start_time": 50.0}]}
    (tmp_path / "av_train.json").write_text(json.dumps({"videos": [{"video_uid": "v1", "clips": [clip]}]}))
    assert m.speech_timelines(tmp_path)[0]["segments"][0] == {"start": 50.0, "end": 51.5, "pid": "1",
                                                              "is_wearer": True}
    cands = m.build_source_candidates(tmp_path, tmp_path, pre_s=30.0, min_query_s=0.6)
    assert len(cands) == 1 and cands[0]["absolute_end_s"] == 51.0 and cands[0]["query_boundary_speaker"] == "P2"
    try:
        m.normalize_result({"keep": True, "question": "What did you say?", "answer": "x", "need_type": "sound"}, "huh")
        raise AssertionError("observer-perspective violation accepted")
    except ValueError:
        pass


def test_step1_prompts_and_config_defaults(tmp_path):
    m = _step1(tmp_path)
    from data_gen import sources

    # the exo variants differ from the ego prompts only by the third-person edits
    ego, exo = sources.load_prompt("step1_visual_chunk"), sources.load_prompt("step1_visual_chunk_exo")
    assert ego != exo and "third-person video" in exo and "egocentric video" in ego
    assert sources.load_prompt("step1_visual_delete_verify").startswith("You are the final evidence-grounding editor")
    assert m.STEP1_DEFAULTS["unit_s"] == 90.0 and m.STEP1_DEFAULTS["chunk_s"] == 10.0
    assert m.AVD_DEFAULTS["temperature"] == 0.1 and m.AVD_DEFAULTS["asr_max_tokens"] == 512


if __name__ == "__main__":
    from tests.test_sources import _run_as_script

    _run_as_script(dict(globals()))
