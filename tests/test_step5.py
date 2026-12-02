# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/step5_speech_mixing.py and data_gen/tts.py with synthetic WAVs and fake TTS / ASR models.

Run: python3 -m pytest -q tests/test_step5.py   or   python3 tests/test_step5.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from data_gen import step5_speech_mixing as s5
from tests.test_media import write_tone

from data_gen import tts
from omnistream import media


def make_bank(tmp):
    refs = []
    for rank, (f0, lang) in enumerate([(120.0, "english"), (210.0, "english"), (170.0, "english"),
                                       (220.0, "chinese")], start=1):
        wav = os.path.join(tmp, f"ref_{rank:03d}.wav")
        write_tone(wav, 2.0)
        refs.append({"bank_rank": rank, "bank_wav": wav, "f0_median_hz": f0, "reference_language": lang})
    refs[2]["source_id"] = "hd_epic:v9"  # recorded in video v9
    path = os.path.join(tmp, "voice_bank.json")
    json.dump({"policy": {"real_audio_only": True, "voice_design_allowed": False}, "references": refs}, open(path, "w"))
    return path


def test_voice_bank_labels_and_assignment():
    with tempfile.TemporaryDirectory() as tmp:
        bank = tts.load_bank(make_bank(tmp))
        assert [r["reference_gender"] for r in bank] == ["male", "female", "unknown", "female"]
        assert bank[0]["reference_gender_source"] == "acoustic_f0_le_155hz"
        same_video = tts.same_video_references(bank, ["hd_epic:v9"])
        assert [r["bank_rank"] for r in same_video] == [3]
        ref, pool, policy = tts.assign_voice(bank, "video:hd_epic:v9", same_video=same_video)
        assert ref["bank_rank"] == 3 and policy.startswith("same_video_reference")
        ref, _, policy = tts.assign_voice(bank, "video:x", visual_gender="female", gender_labelled=True)
        assert ref["bank_rank"] == 2 and policy == "visual_gender_female_reference_language_english_pool"
        ref, _, policy = tts.assign_voice(bank, "video:x", visual_gender="female", gender_labelled=False)
        assert policy == "reference_language_english_pool" and ref["reference_language"] == "english"
        speaker = {"bank_wav": "/rec/wearer.wav", "reference_gender": "unknown", "reference_language": "unknown"}
        assert tts.assign_voice(bank, "video:x", same_speaker=speaker)[2] == "same_speaker_reference_audio"
        assert tts.voice_id(bank[1]) == "bank_002" and tts.voice_id(speaker) == "speaker_wearer"
        a = tts.assign_voice(bank, "video:y")[0]
        assert a is tts.assign_voice(bank, "video:y")[0]  # stable


def test_balanced_shards_keep_a_voice_together():
    rows = [{"voice_key": k, "i": i} for i, k in enumerate("aaabbc")]
    shards = tts.balanced_shards(rows, 2, "voice_key")
    assert [sorted({r["voice_key"] for r in s}) for s in shards] == [["a"], ["b", "c"]]


def test_wer_normalization():
    assert tts.wer("Where's the 2 hair dryers?", "where is the two hairdryers") == 0.0
    assert tts.wer("Hmm, did I close it?", "did I close it") == 0.0
    assert abs(tts.wer("did I close the door", "did I close the the window") - 0.4) < 1e-9
    assert tts.count_words("Don't move it, okay?") == 4


def conv_video(anchor="start", times=(5.0, 12.0), texts=("Where did I put the cup?", "And the lid?"), video="",
               audio=None):
    turns = [{"qa_id": f"q{j}", "question": t, "spoken_text": t, "answer": "There.", "question_time_s": times[j],
              "mode": "reactive", "meta": {}, "rewrite": {"fallback_texts": ["Where is the cup?"]}}
             for j, t in enumerate(texts)]
    return {"conv_id": "c1", "source_id": "hd_epic:v1", "kind": "multi", "turns": turns,
            "meta": {"builder": "chronological", "dataset": "hd_epic", "video_path": video, "audio_path": audio,
                     "duration_s": 20.0, "question_anchor": anchor, "clip_start_s": 0.0 if anchor == "end" else None}}


def test_gates_slots_and_fallback_wording():
    st, _ = s5.settings({"step5": {"asr": {"enabled": True}}})
    assert s5.gate_reasons(0.3, "Where is it?", None, st) == ["tts_missing_or_short"]
    assert s5.gate_reasons(3.0, "Where is it?", "where is it", st) == ["tts_duration_outlier"]
    assert s5.gate_reasons(1.5, "Where is it?", "where was it", st) == ["asr_wer"]
    assert s5.gate_reasons(1.5, "Where is it?", None, st) == ["asr_missing"]
    conv = conv_video()
    req = s5.requests_of(conv)[0]
    assert s5.slot_room(conv, req, 20.0, 0.25) == 12.0 - 0.25 - 5.0
    end_conv = conv_video("end")
    assert s5.slot_room(end_conv, s5.requests_of(end_conv)[1], 20.0, 0.25) == 12.0 - 5.25
    assert req["texts"] == ["Where did I put the cup?", "Where is the cup?"]
    assert s5.fallback_text(req, 6.0, 4.0, st) == "Where is the cup?"
    assert s5.sample_times([3.0, 1.0, 2.0, 1.0, 9.0, 7.0], 4) == [1.0, 2.0, 7.0, 9.0]


class FakeSynth:
    """Writes a tone per row: 0.35 s per word (a TTS babble tail for texts containing 'babble')."""

    def __init__(self):
        self.texts = {}

    def synthesize(self, rows, batch_size=16, max_new_tokens=300):
        out = []
        for r in rows:
            seconds = 0.35 * max(1, tts.count_words(r["text"])) * (4 if "babble" in r["text"] else 1)
            os.makedirs(os.path.dirname(r["wav"]), exist_ok=True)
            write_tone(r["wav"], seconds, amp=0.3)
            self.texts[r["wav"]] = r["text"]
            out.append({"wav": r["wav"], "status": "ok", "duration_s": seconds})
        return out


class FakeASR:
    def __init__(self, synth, wrong=()):
        self.synth, self.wrong = synth, set(wrong)

    def transcribe(self, wavs, batch_size=32, max_new_tokens=96):
        return ["completely different words here" if self.synth.texts[w] in self.wrong else self.synth.texts[w]
                for w in wavs]


def run_until_mix(tmp, convs, wrong=(), stages_cfg=None):
    os.environ["OMNISTREAM_WORKSPACE"] = tmp
    cfg = {"tts": {"voice_bank": make_bank(tmp)}, "step5": {"visual_gender": {"enabled": False}, **(stages_cfg or {})}}
    st, tcfg = s5.settings(cfg)
    work = s5.paths.data_dir(s5.STEP)
    s5.run_voices(st, tcfg, convs, work, False)
    voices = s5.load_voices(work)
    synth = FakeSynth()
    asr = FakeASR(synth, wrong)
    for _ in range(2):  # pass 1, transcripts, pass 2 (fallback wordings), transcripts
        plan = s5.Plan(convs, work, st)
        s5.run_tts(st, tcfg, plan, voices, work, 0, 1, False, synthesizer=synth)
        s5.run_asr(st, s5.Plan(convs, work, st), voices, work, 0, 1, False, transcriber=asr)
    return st, work, voices, s5.Plan(convs, work, st)


def test_variants_and_placement_without_media():
    with tempfile.TemporaryDirectory() as tmp:
        conv = conv_video(texts=("Where did I put the cup?", "And the lid babble?"), times=(5.0, 9.0))
        st, work, voices, plan = run_until_mix(tmp, [conv], wrong={"Where did I put the cup?"})
        req0, req1 = plan.requests
        v0 = plan.variants(req0)
        assert [v for v, _, _ in v0] == [0, 1] and v0[1][1] == "Where is the cup?"  # ASR mismatch -> fallback
        placed, kept, reason = s5.place(plan, conv, 20.0)
        assert placed[0]["variant"] == 1 and placed[0]["start_s"] == 5.0
        # second request: babble tail on the first wording; its fallback ("Where is the cup?") then fits
        assert kept == 2 and placed[1]["variant"] == 1, (kept, reason, placed)
        end_conv = conv_video("end", times=(1.0, 12.0))
        placed, kept, reason = s5.place(s5.Plan([end_conv], work, st), end_conv, 20.0)
        assert kept == 0 and reason in ("starts_before_clip", "tts_missing_or_short", "asr_missing")


def test_context_requests_are_spoken_before_the_answered_request():
    with tempfile.TemporaryDirectory() as tmp:
        conv = conv_video(times=(30.0,), texts=("Let me know once I pick up the knife.",))
        conv["kind"] = "single"
        conv["turns"][0].update({"mode": "proactive", "request_time_s": 6.0, "rewrite": {},
                                 "context_requests": [{"time_s": 2.0, "question": "What am I holding?"}]})
        reqs = s5.requests_of(conv)
        assert [(r["kind"], r["time_s"]) for r in reqs] == [("context", 2.0), ("main", 6.0)]
        st, work, voices, plan = run_until_mix(tmp, [conv])
        placed, kept, reason = s5.place(plan, conv, 40.0)
        assert kept == 1 and [(p["kind"], p["start_s"]) for p in placed] == [("context", 2.0), ("main", 6.0)]
        clash = conv_video(times=(30.0,), texts=("Let me know once I pick up the knife.",))
        clash["turns"][0].update({"request_time_s": 3.0, "rewrite": {},
                                  "context_requests": [{"time_s": 2.0, "question": "What am I holding?"}]})
        assert s5.place(s5.Plan([clash], work, st), clash, 40.0)[1:] == (0, "overlaps_previous_request")


def test_audio_only_conversation_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        conv = {"conv_id": "audio:d1", "source_id": "audio_only:d1", "kind": "audio_only",
                "meta": {"builder": "audio_dialogue"},
                "turns": [{"qa_id": "a0", "question": "Please add milk to my list.", "answer": "Added.",
                           "spoken_text": "Please add milk to my list.", "question_time_s": 0.0, "meta": {}},
                          {"qa_id": "a1", "question": "What is on the list now?", "answer": "Milk.",
                           "spoken_text": "What is on the list now?", "question_time_s": 1.0, "meta": {}}]}
        st, work, voices, plan = run_until_mix(tmp, [conv])
        assert list(voices) == ["dialogue:audio:d1"]
        s5.run_mix(st, plan, voices, work, 0, 1, False)
        report = s5.finalize([conv], work)
        assert report["conversations_out"] == 1
        out = json.loads(open(work / "conversations.jsonl").readline())
        assert out["voice_id"].startswith("bank_") and all(os.path.isfile(t["tts_wav"]) for t in out["turns"])
        assert out["mixed_media"] is None


def test_video_conversation_end_to_end_with_ffmpeg():
    if not shutil.which(media.ffmpeg()):
        print("skip: ffmpeg not available")
        return
    with tempfile.TemporaryDirectory() as tmp:
        video = os.path.join(tmp, "v1.mp4")
        cmd = [media.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=20",
               "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.1:duration=20:sample_rate=48000", "-shortest",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", video]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            print("skip: ffmpeg cannot synthesize test media")
            return
        conv = conv_video(video=video, times=(5.0, 12.0))
        st, work, voices, plan = run_until_mix(tmp, [conv], stages_cfg={"placement": {"context_s": 3.0}})
        s5.run_mix(st, plan, voices, work, 0, 1, False)
        s5.finalize([conv], work, st["mixing"])
        out = json.loads(open(work / "conversations.jsonl").readline())
        assert os.path.isfile(out["mixed_media"]) and out["mixed_media_start_s"] == 2.0
        assert out["mix_params"]["fade_ms"] == 15.0
        t0, t1 = out["turns"]
        assert t0["mix"]["start_s"] == 5.0 and t1["mix"]["start_s"] == 12.0 and t0["gain_db"] is not None
        assert t0["speech"]["calibration"] == "ok" and t0["speech"]["audible_margin_db"] >= 1.0
        info = media.probe(out["mixed_media"])
        assert info["has_audio"] and abs(info["duration_s"] - (12.0 + 0.35 * 3 + 1.0 - 2.0)) < 0.5


def test_settings_reject_unknown_keys():
    try:
        s5.settings({"step5": {"mixing": {"fade": 10}}})
    except KeyError as error:
        assert "fade" in str(error)
    else:
        raise AssertionError("unknown key accepted")


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
