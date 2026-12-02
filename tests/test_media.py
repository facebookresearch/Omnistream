# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for omnistream/media.py: loudness, calibration bounds, the mixing filter graph and (with ffmpeg) rendering.

Run: python3 -m pytest -q tests/test_media.py   or   python3 tests/test_media.py
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from array import array


from omnistream import media


def write_tone(path: str, seconds: float, amp: float = 0.5, freq: float = 440.0, sr: int = 16000,
               silence_s: float = 0.0) -> None:
    """Mono PCM16 sine (optionally preceded by silence)."""
    n_sil, n = int(silence_s * sr), int(seconds * sr)
    data = array("h", [0] * n_sil + [int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)) for i in range(n)])
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def test_active_rms_of_a_tone_ignores_silence():
    sr = 16000
    tone = [0.5 * math.sin(2 * math.pi * 440 * i / sr) for i in range(sr)]
    level, details = media.active_rms_dbfs([0.0] * sr + tone, sr)
    assert abs(level - 20 * math.log10(0.5 / math.sqrt(2))) < 0.2  # about -9 dBFS
    assert abs(details["active_ratio"] - 0.5) < 0.02
    assert media.active_rms_dbfs([0.0] * sr, sr) == (None, {"reason": "no_active_frames", "peak": 0.0})
    assert media.active_rms_dbfs([], sr)[0] is None


def test_wav_round_trip_and_info():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.wav")
        write_tone(path, 0.5, amp=0.25)
        samples, sr = media.read_wav(path)
        assert sr == 16000 and len(samples) == 8000
        duration, rms = media.wav_info(path)
        assert abs(duration - 0.5) < 1e-6 and abs(rms - 0.25 / math.sqrt(2)) < 0.01
        out = os.path.join(tmp, "b.wav")
        media.write_wav(out, samples, sr)
        again, _ = media.read_wav(out)
        assert max(abs(x - y) for x, y in zip(samples, again)) < 1e-3
        assert media.wav_info(os.path.join(tmp, "missing.wav")) == (0.0, 0.0)


def test_request_volume_targets_three_db_over_scene_within_bounds():
    volume, status, gain = media.request_volume(-30.0, -25.0)  # needs -2 dB
    assert status == "ok" and abs(gain + 2.0) < 1e-9 and abs(volume - 10 ** (-2 / 20)) < 1e-9
    volume, _, gain = media.request_volume(-10.0, -40.0)  # +33 dB wanted -> clamped to +7.5 dB (volume 2.37)
    assert gain == 7.5 and abs(volume - 10 ** (7.5 / 20)) < 1e-9
    volume, _, _ = media.request_volume(-10.0, -40.0, gain_db_bounds=(-6.0, 12.0))  # volume ceiling 2.4
    assert volume == 2.4
    volume, _, gain = media.request_volume(-50.0, -10.0)  # -37 dB -> -6 dB -> 0.501 but volume floor 0.65
    assert gain == -6.0 and volume == 0.65
    assert media.request_volume(None, -20.0) == (1.4, "missing_source_level", None)
    assert media.request_volume(-20.0, None) == (1.4, "missing_tts_level", None)


def test_fade_filter():
    assert media.fade_filter(0.0, 2.0) == ""
    assert media.fade_filter(15.0, 2.0) == ",afade=t=in:st=0:d=0.015000,afade=t=out:st=1.985000:d=0.015000"
    assert media.fade_filter(15.0, 0.04) == ",afade=t=in:st=0:d=0.010000,afade=t=out:st=0.030000:d=0.010000"


def test_mix_filter_graph():
    graph = media.mix_filter([(1.0, 2.0, 1.4), (4.0, 1.0, 0.8)], 6.0, True, fade_ms=15.0, background_input=1,
                             first_request_input=2)
    parts = graph.split(";")
    assert parts[0] == "anullsrc=r=48000:cl=stereo,atrim=duration=1.000000[gap1]"
    assert parts[1].startswith("[2:a]aresample=48000,aformat=channel_layouts=stereo,volume=1.400000,afade=t=in")
    assert parts[2] == "anullsrc=r=48000:cl=stereo,atrim=duration=1.000000[gap2]"
    assert parts[3].startswith("[3:a]") and "volume=0.800000" in parts[3]
    assert parts[4] == "anullsrc=r=48000:cl=stereo,atrim=duration=1.000000[tail]"
    assert parts[5] == "[gap1][q1][gap2][q2][tail]concat=n=5:v=0:a=1,atrim=duration=6.000000[queries]"
    assert "[1:a]aresample=48000,aformat=channel_layouts=stereo,volume=1.000000[background]" in parts
    assert ("[background][query_sidechain]sidechaincompress=threshold=0.010000:ratio=10.000000:attack=5.000:"
            "release=250.000[ducked]") in parts
    assert parts[-1] == "[ducked][query_mix]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.950000[a]"
    silent = media.mix_filter([(0.0, 1.0, 1.0)], 1.0, False)
    assert silent.endswith("[queries]alimiter=limit=0.950000[a]") and "sidechaincompress" not in silent


def test_rms_db():
    assert abs(media.rms_db([0.0] * 100) + 120.0) < 1e-3
    assert abs(media.rms_db([0.5, -0.5]) - 20 * math.log10(0.5)) < 1e-4


def test_render_and_audibility_with_ffmpeg():
    if not shutil.which(media.ffmpeg()):
        print("skip: ffmpeg not available")
        return
    with tempfile.TemporaryDirectory() as tmp:
        video = os.path.join(tmp, "scene.mp4")
        cmd = [media.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=6",
               "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.2:duration=6:sample_rate=48000",
               "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", video]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            print("skip: ffmpeg cannot synthesize test media")
            return
        wav = os.path.join(tmp, "q.wav")
        write_tone(wav, 1.0, amp=0.3)
        level, _ = media.scene_level_dbfs(video, 3.0, 4.0)
        assert level is not None and -60.0 < level < -20.0
        out = os.path.join(tmp, "mixed.mp4")
        err = media.render_mix(video, video, [(wav, 2.0, 1.0, 1.4)], 1.0, 5.0, out, mix={"fade_ms": 15.0})
        assert err is None, err
        info = media.probe(out)
        assert info["has_video"] and info["has_audio"] and abs(info["duration_s"] - 4.0) < 0.3
        margins = media.audibility_margins(out, [(1.0, 2.0)], None)
        assert margins[0] > 1.0


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
