# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/export.py: clip plans, interleaved rows, split, decontamination, collection, census, end to end.

Clips are not rendered (a fake renderer writes placeholder files), so no ffmpeg is needed.
Run: python3 -m pytest -q tests/test_export.py   or   python3 tests/test_export.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from omnistream import io
from omnistream.leakindex import LeakIndex

from data_gen import export as E

OPTS = E.settings({})
HELDOUT_UID = "00eab18b-912b-44ec-bca8-c76e94e9e260"   # listed in data_gen/splits/heldout_video_uids.json


@contextlib.contextmanager
def workspace():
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


def turn(k, t, q="What did I pick up?", a="A knife.", mode="reactive", written=None, dur=2.0, **kw):
    out = {"qa_id": f"q{k}", "question": q, "question_written": written or q, "spoken_text": "Hey, " + q.lower(),
           "answer": a, "question_time_s": t, "evidence": [max(0.0, t - 10.0), t], "mode": mode, "skill": "object",
           "task_family": "spatial_object", "depends_on": list(range(k)) if written else [], "quality": "gold",
           "score": 0.9, "tts_wav": f"/w/q{k}.wav", "mix": {"start_s": t, "end_s": t + dur}}
    out.update(kw)
    return out


def conv(cid, turns, kind="single", dataset="ego4d", native="vid1", view="ego", split="train", **kw):
    sid = f"{dataset}:{native}" + (f":{view}" if dataset == "egoexo4d" else "")
    out = {"conv_id": cid, "source_id": sid, "kind": kind, "turns": turns, "mixed_media": f"/m/{cid}.mp4",
           "meta": {"mixed_media_offset_s": 0.0}, "voice_id": "v07", "quality": 0.9,
           "source": {"source_id": sid, "dataset": dataset, "view": view, "video_path": f"/src/{native}.mp4",
                      "duration_s": 600.0, "split": split, "meta": {"native_id": native}}}
    out.update(kw)
    return out


# --------------------------------------------------------------------------------------------------------------
# Plans
# --------------------------------------------------------------------------------------------------------------

def test_window_plan_reactive_and_evidence_extension():
    c = conv("c", [turn(0, 200.0)])
    assert E.window_plan(c, c["turns"][0], OPTS) == {"status": "planned", "start_s": 110.0, "end_s": 202.5,
                                                     "covered_s": 92.0}
    far = turn(0, 200.0, evidence=[30.0, 199.0])                 # evidence 170 s back: window grows to it
    assert E.window_plan(c, far, OPTS)["start_s"] == 30.0
    too_far = turn(0, 300.0, evidence=[20.0, 299.0])             # 280 s back > 240 s
    assert E.window_plan(c, too_far, OPTS) == {"status": "evidence_outside_clip"}
    assert E.window_plan(c, turn(0, 200.0, mix={}), OPTS) == {"status": "unmixed"}
    c2 = conv("c2", [turn(0, 200.0)], meta={"mixed_media_offset_s": 150.0})
    plan = E.window_plan(c2, c2["turns"][0], OPTS)
    assert plan["start_s"] == 150.0 and plan["evidence_clipped"]
    assert E.window_plan(c, turn(0, 599.5), OPTS) == {"status": "outside_video"}


def test_window_plan_decisions():
    c = conv("c", [])
    pro = turn(0, 100.0, mode="proactive", answer_window=[100.0, 102.0], mix={"start_s": 90.0, "end_s": 92.0})
    assert E.window_plan(c, pro, OPTS)["end_s"] == 101.0                       # alert onset + 1.0 s
    sil = turn(0, 100.0, mode="silent", mix={})
    plan = E.window_plan(c, sil, OPTS)
    assert plan["end_s"] == 100.5 and plan["covered_s"] == 90.0               # decision moment + 0.5 s


def test_chunk_groups():
    turns = [turn(k, 40.0 + 20.0 * k) for k in range(3)]
    groups = E.chunk_groups({"turns": turns}, OPTS["multiturn"])
    assert len(groups) == 1
    g = groups[0]
    assert (g[0]["start_s"], g[0]["end_s"]) == (12.35, 42.35)                 # 30 s of context before q_end+0.35
    assert (g[1]["start_s"], g[1]["end_s"]) == (42.35, 62.35)                 # starts where the previous ended
    long = [turn(k, 10.0 + 5.0 * k, dur=1.0) for k in range(13)]
    assert [len(x) for x in E.chunk_groups({"turns": long}, OPTS["multiturn"])] == [12, 1]
    gap = [turn(0, 10.0), turn(1, 400.0)]
    assert [len(x) for x in E.chunk_groups({"turns": gap}, OPTS["multiturn"])] == [1, 1]
    stop = [turn(0, 10.0), turn(1, 20.0, mode="silent", mix={}), turn(2, 30.0)]
    assert [[c["turn"] for c in x] for x in E.chunk_groups({"turns": stop}, OPTS["multiturn"])] == [[0]]


def test_expand_trim_longest_prefix():
    c = conv("m", [turn(k, 40.0 + 10 * k) for k in range(6)], kind="multi")
    group = {"conversation_id": "m", "status": "ok", "chunks": [
        {"turn": k, "clip": f"/c/{k}.mp4", "start_s": 0.0, "end_s": 1.0, "question_start_s": 40.0 + 10 * k,
         "question_end_s": 42.0 + 10 * k, "status": "ok"} for k in range(6)]}
    sample = E.convqa_sample(c, group)
    assert sample["messages"][1]["content"] == "<video> [t=42s] Answer the spoken question in the video."
    rows = E.interleaved_rows(c, {"groups": [group]}, 4)
    assert len(rows) == 6 and all(len(r["videos"]) <= 4 for r in rows)
    assert rows[5]["videos"] == ["/c/2.mp4", "/c/3.mp4", "/c/4.mp4", "/c/5.mp4"]
    assert rows[5]["interleaved_window_start"] == 2 and rows[5]["supervise_last_assistant_only"]
    assert rows[5]["messages"][0]["role"] == "system" and rows[5]["messages"][-1]["content"] == "A knife."
    best = E.longest_prefix(rows)
    assert len(best) == 1 and best[0]["interleaved_turn_index"] == 3        # first row reaching 4 turns


def test_heldout_keys():
    assert "cc4d_12_26" in E.video_keys(conv("c", [], dataset="captaincook4d", native="12_26"))
    ee = conv("c", [], dataset="egoexo4d", native="t-uid", view="exo")
    ee["source"]["meta"]["take_uid"] = "t-uid"
    assert "t-uid" in E.video_keys(ee)
    assert HELDOUT_UID in E.load_heldout(OPTS) and len(E.load_heldout(OPTS)) == 306


# --------------------------------------------------------------------------------------------------------------
# Decontamination, collection, census
# --------------------------------------------------------------------------------------------------------------

def test_decontaminate():
    idx = LeakIndex.build({"qivd": [{"question": "What color is the mug on my desk?", "video": "/b/clip9.mp4"}]})
    keep = conv("a", [turn(0, 50.0), turn(1, 70.0, q="What color is the mug on my desk?"), turn(2, 90.0)])
    drop = conv("b", [turn(0, 50.0, q="What color is the mug on my desk?")])
    media = conv("c", [turn(0, 50.0)], mixed_media="/m/clip9.mp4")
    kept, stats = E.decontaminate([keep, drop, media], {}, idx)
    assert [c["conv_id"] for c in kept] == ["a"] and len(kept[0]["turns"]) == 1
    assert stats == {"leak_question": 2, "conversations_truncated": 1, "conversations_dropped": 1,
                     "leak_basename": 1}


def test_collection_record_and_census():
    single = conv("s", [turn(0, 50.0, a="Yes, it is.")])
    multi = conv("m", [turn(0, 50.0), turn(1, 70.0, q="And then?", written="What did I do next?",
                                          facts="  -1.0s (visual) knife")], kind="multi",
                 dataset="egoexo4d", native="t1", view="exo")
    multi["source"]["meta"]["take_uid"] = "t1"
    audio = {"conv_id": "a", "source_id": "audio_only:d1", "kind": "audio_only", "meta": {"type": "voice_repair",
             "spec": {"x": 1}}, "turns": [{"question": "Book a table.", "answer": "Done.", "tts_wav": "/w/a0.wav",
                                           "skill": "voice_repair", "task_family": "ao_corrections",
                                           "mode": "reactive", "final_intent": "a table"}],
             "source": {"source_id": "audio_only:d1", "dataset": "audio_only", "view": "audio_only", "meta": {}}}
    rec = {"windows": [{"turn": 0, "status": "ok", "clip": "/c/w0.mp4", "start_s": 0.0, "end_s": 52.5}],
           "groups": [{"status": "ok", "chunks": [{"turn": 0, "clip": "/c/g0.mp4", "start_s": 22.4, "end_s": 52.4},
                                                  {"turn": 1, "clip": "/c/g1.mp4", "start_s": 52.4, "end_s": 72.4}]}]}
    s = E.collection_record(single, rec)
    t = s["turns"][0]
    assert t["question"] == "Hey, what did i pick up?" and t["question_text"] == "What did I pick up?"
    assert t["window_video"] == "/c/w0.mp4" and t["polarity"] == "yes" and t["typed"] is False and t["keep"]
    assert s["dataset"] == "ego4d" and s["source_name"] == "Ego4D" and s["census_view"] == "E"
    m = E.collection_record(multi, rec)
    assert m["turns"][1]["segment_video"] == "/c/g1.mp4" and m["turns"][1]["facts"].endswith("knife")
    a = E.collection_record(audio, {})
    assert a["type"] == "voice_repair" and a["spec"] == {"x": 1} and a["turns"][0]["audio"] == "/w/a0.wav"
    assert a["turns"][0]["final_intent"] == "a table" and a["domain"] == "audio_only"
    tables = E.census([s, m, a], {"single_turn": 3})
    assert tables["totals"]["turns"] == 4 and tables["totals"]["audio_only_turns"] == 1
    rows = {(r["source"], r["view"]): r for r in tables["sources"]}
    assert rows[("Ego-Exo4D", "X")] == {"source": "Ego-Exo4D", "view": "X", "videos": 1, "conversations": 1,
                                        "turns": 2}
    assert rows[("Synthetic spoken dialogues", "A")]["videos"] == 0
    fams = {r["family"]: r["turns"] for r in tables["task_families"]}
    assert fams["Spatial and object reasoning"] == 3 and fams["Corrections and edits"] == 1
    assert {r["mode"]: r["turns"] for r in tables["interaction_modes"]} == {"reactive": 4, "proactive": 0,
                                                                              "silent": 0}


def test_render_reuse_and_truncation():
    with tempfile.TemporaryDirectory() as tmp:
        durations = {}
        fake = types.SimpleNamespace(
            probe=lambda p: {"duration_s": durations.get(p, 0.0)},
            render_mix=lambda video, bg, reqs, s, e, out, **kw: (Path(out).write_bytes(b"x" * 4096),
                                                                  durations.__setitem__(out, e - s - 1.0))[1])
        import omnistream
        old = sys.modules.get("omnistream.media"), getattr(omnistream, "media", None)
        sys.modules["omnistream.media"], omnistream.media = fake, fake
        try:
            c = conv("c", [turn(0, 50.0)])
            out = Path(tmp) / "w.mp4"
            r = E.render(c, 0.0, 52.5, 52.0, out, {"fps": 2, "width": 640, "height": 360, "crf": 28,
                                                   "preset": "fast"}, 0.3)
            assert r["status"] == "truncated"                       # clip 51.5 s does not cover the request end
            durations[str(out)] = 52.4
            r = E.render(c, 0.0, 52.5, 52.0, out, {}, 0.3)
            assert r["status"] == "ok" and r["clip_dur"] == 52.4    # reused, not re-rendered
        finally:
            if old[0] is None:
                sys.modules.pop("omnistream.media", None)
            else:
                sys.modules["omnistream.media"] = old[0]
            if old[1] is None:
                delattr(omnistream, "media")
            else:
                omnistream.media = old[1]


# --------------------------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------------------------

def test_export_end_to_end():
    with workspace() as tmp:
        leak_q = "What color is the mug on my desk?"
        convs = [
            conv("held_single", [turn(0, 120.0, a="Yes, it is.")], native=HELDOUT_UID),
            conv("held_multi", [turn(k, 100.0 + 20 * k, q=f"Question {k}?" if k % 2 == 0 else "And then?",
                                     written=f"Question {k}?") for k in range(5)], kind="multi",
                 native=HELDOUT_UID),
            conv("train_multi", [turn(k, 60.0 + 15 * k, q=f"Where did I put the bowl number {k}?") for k in range(3)],
                 kind="multi", native="vid2"),   # (a question equal to a benchmark question would be dropped)
            conv("train_leak", [turn(0, 60.0, q=leak_q)], native="vid3"),
            conv("valid_split", [turn(0, 60.0)], dataset="perception_test", native="video_1", split="valid",
                 view="third_person"),
            {"conv_id": "audio", "source_id": "audio_only:d1", "kind": "audio_only", "meta": {"type": "retention"},
             "source": {"source_id": "audio_only:d1", "dataset": "audio_only", "view": "audio_only", "meta": {}},
             "turns": [{"question": "Keep it short.", "answer": "Sure.", "tts_wav": "/w/a0.wav", "mode": "reactive",
                        "skill": "retention", "task_family": "ao_recall"},
                       {"question": "A fruit?", "answer": "Apple.", "tts_wav": "/w/a1.wav", "mode": "reactive",
                        "skill": "retention", "task_family": "ao_recall"}]},
        ]
        io.write_jsonl(os.path.join(tmp, "ws", "data", "step6_verification", "verified.jsonl"), convs)
        manifest = os.path.join(tmp, "qivd.jsonl")
        io.write_jsonl(manifest, [{"question": leak_q, "answer": "Blue."}])
        cfg = {"export": {"leakindex": {"benchmarks": {"qivd": manifest}}, "workers": 2}}
        calls = []

        def fake_render(c, start, end, covered, out, enc, slack):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x" * 2048)
            calls.append(out.name)
            return {"clip": str(out), "start_s": start, "end_s": end, "status": "ok", "clip_dur": end - start}

        old = E.render
        E.render = fake_render
        try:
            plan = E.run(cfg, argparse.Namespace(limit=0, dry_run=True, shard=0, num_shards=1))
            assert plan["heldout_conversations"] == 2 and plan["chunk_groups"] == 2 and not calls
            assert not os.path.exists(os.path.join(tmp, "ws", "data", "export"))
            for shard in (0, 1):
                E.run(cfg, argparse.Namespace(limit=0, dry_run=False, shard=shard, num_shards=2))
            rendered = len(calls)
            report = E.run(cfg, argparse.Namespace(limit=0, dry_run=False, shard=0, num_shards=1))
            assert len(calls) == rendered                       # the assemble run reuses the shard renders
        finally:
            E.render = old
        out = Path(tmp) / "ws" / "data" / "export"
        coll = {c["conv_id"]: c for c in io.read_jsonl(out / "omnistream_instruct.jsonl")}
        assert sorted(coll) == ["audio", "train_multi"]
        assert report["split"] == {"excluded_non_train_split": 1, "train": 3, "heldout": 2, "heldout_videos": 1}
        assert report["leakindex"]["gate"] == {"leak_question": 1, "conversations_dropped": 1}
        single = list(io.read_jsonl(out / "bench" / "omnistream_bench_single_turn.jsonl"))
        assert len(single) == 4                                 # 1 + the 3 not-rewritten turns of held_multi
        assert single[0]["messages"][0]["content"] == E.REPEAT_SYSTEM and single[0]["video_uid"] == HELDOUT_UID
        multi = list(io.read_jsonl(out / "bench" / "omnistream_bench_multi_turn.jsonl"))
        assert len(multi) == 1 and sum(m["role"] == "assistant" for m in multi[0]["messages"]) == 4
        assert len(list(io.read_jsonl(out / "views" / "single_turn.jsonl"))) == 3
        assert len(list(io.read_jsonl(out / "views" / "interleaved.jsonl"))) == 3
        ao = list(io.read_jsonl(out / "views" / "audio_only.jsonl"))
        assert len(ao) == 2 and ao[1]["audios"] == ["/w/a0.wav", "/w/a1.wav"]
        spec = json.loads((out / "leakindex.json").read_text())
        assert set(spec["benchmarks"]) == {"qivd", "heldout", "heldout_multiturn"}
        census = json.loads((out / "census.json").read_text())
        assert census["totals"]["conversations"] == 2 and census["totals"]["turns"] == 5
        assert coll["train_multi"]["turns"][2]["segment_video"] and coll["train_multi"]["turns"][2]["window_video"]


def test_settings_reject_unknown_keys():
    try:
        E.settings({"export": {"multiturn": {"max_chunk": 4}}})
    except KeyError as error:
        assert "max_chunk" in str(error)
    else:
        raise AssertionError("unknown key accepted")
    assert E.settings({"export": {"leakindex": {"benchmarks": {"anything": "/x.jsonl"}}}})   # free-form names


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
