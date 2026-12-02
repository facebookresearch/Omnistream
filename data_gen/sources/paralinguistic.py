# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Paralinguistic AV adapter: generated "ambient overlap -> answer" minimal pairs on real Ego4D-AVD scenes.

A transcription-proof item is a minimal pair. Both variants share one real egocentric scene clip (its own audio
stripped) and the identical spoken question, voiced in the scene wearer's cloned voice; at the question moment a
synthesized ambient sound is overlaid. Variant A and variant B overlay two sounds from different acoustic families,
so their reference answers differ ("That is the doorbell." vs "That is the smoke alarm.") while the words are the
same: the transcript alone cannot tell them apart, only the audio can. Because the answer-determining cue is the
injected, synthesized sound, the ground truth is exact by construction and does not depend on scene content.

Construction:

1. Sound bank: 29 iconic sounds in 11 acoustic families, synthesized with numpy (24 kHz, peak 0.9).
2. Scenes: short Ego4D-AVD clips around real wearer questions (480p; `clips_dir`, or cut from `scenes`), kept
   when the scene's wearer has a voice reference wav in `refs_dir`.
3. Item design (seeded): one item per clip, cycling five neutral deictic questions and the shuffled list of
   compatible sound pairs (different family, no answer-keyword substring clash).
4. Rendering: mute the scene, synthesize the question once per (scene, question) with CosyVoice2-0.5B zero-shot
   cloning (VibeVoice-1.5B fallback), and mux question + ambient at the injection offset for each variant.
5. Acceptance: optionally keep only items an external Layer-1 report marks `passed`; an item is usable when its
   muted scene and both variant clips exist.

Step 2 emits one reactive QA record per variant (skill "paralinguistic"; the question is asked at the injection
offset, evidence [0, offset]); `rule_sets(ctx)` exposes the same records to the annotation-rule pool builder.
Outputs live under `${OMNISTREAM_WORKSPACE}/data/paralinguistic/`: `sounds/`, `scene_clips/`, `tts/`, `media/`
(`<item>_scene.mp4`, `<item>_A.mp4`, `<item>_B.mp4`) and `items/<item>.json` (design + render record).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

from omnistream import paths
from data_gen.sources import (RuleSet, make_event, make_qa, make_source, probe_media, read_json, run_ffmpeg,
                                source_id, write_json)

DATASET = "paralinguistic"
VIEWS = ("ego",)
SOURCE_DEFAULTS = {
    "clips_dir": "",            # Ego4D-AVD scene clips <uid8>_<question onset in centiseconds:07d>.mp4; empty -> cut
    "scenes": "",               # JSONL of AVD question moments to cut scene clips from (see `_scene_rows`)
    "video_dir": "",            # Ego4D full-scale videos <video_uid>.mp4 (only needed to cut scene clips)
    "refs_dir": "",             # wearer voice references <uid8>.wav (first 8 chars of the Ego4D video uid)
    "scene_pre_s": 6.0,         # scene clip context before the real question onset
    "scene_post_s": 2.0,        # scene clip context after the real question
    "tts_engine": "cosyvoice",  # cosyvoice (CosyVoice2-0.5B zero-shot clone) | vibevoice (VibeVoice-1.5B fallback)
    "tts_model": "",            # CosyVoice2-0.5B weights directory
    "tts_code_dir": "",         # CosyVoice repository (cosyvoice/, third_party/Matcha-TTS), put on sys.path
    "vibevoice_model": "",      # VibeVoice-1.5B weights (fallback engine only)
    "vibevoice_lm_tokenizer": "",  # Qwen2.5-7B-Instruct directory used as VibeVoice's text tokenizer (fallback)
    "device": "cuda",
}
QA_DEFAULTS = {
    "n_items": 300,             # minimal-pair items to design (at most one per scene clip)
    "seed": 13,                 # shuffles the compatible sound pairs and the scene clips
    "inject_offset_s": 2.0,     # question + ambient onset in the clip, clamped to max(inject_min_s, clip - tail)
    "inject_min_s": 0.5,
    "inject_tail_s": 6.0,
    "question_volume": 1.0,     # mux gains (ffmpeg `volume`) before `amix`
    "ambient_volume": 0.7,
    "layer1_report": "",        # Layer-1 acceptance report {"items": [{"id", "passed"}]}; empty -> keep every item
}
DOWNLOAD = {"method": "generated", "note": "rendered from Ego4D-AVD scene clips by generate_qa"}

SR = 24000                      # sound-bank sample rate (CosyVoice2 / VibeVoice output rate)
AXIS = "ambient_overlap_to_answer"
COSYVOICE_PROMPT_TEXT = "yeah, that one over there."  # rough transcript of the reference wav (LM context only)
COSYVOICE_SPEED = 1.0
VIBEVOICE_CFG_SCALE = 1.3
VIBEVOICE_DDPM_STEPS = 10
RUNAWAY_MAX_S = 8.0             # VibeVoice re-speaks short prompts; longer wavs are trimmed to the first utterance

# Neutral spoken questions whose answer is the injected sound's source. All are deictic + present tense and
# identical across a pair (the transcription-proof property).
IDENTIFY_QUESTIONS = [
    "what is that sound",
    "what is that noise",
    "what should I check",
    "what just made that sound",
    "what am I hearing right now",
]


def SOUND_META() -> list[dict]:
    """Return the labeled sound bank (stdlib only, no synthesis).

    `key` names the wav and the answer referent ("That is the <key words>."), `audioset` is the AudioSet class,
    `family` the acoustic family (a pair never shares one) and `accept` the source nouns a correct answer must name
    (a pair's `reject` is the partner's `accept`).
    """
    return [
        # telephony
        {"key": "phone_ring", "audioset": "Telephone bell ringing", "family": "telephony",
         "accept": ["phone", "telephone"]},
        {"key": "dial_tone", "audioset": "Dial tone", "family": "telephony", "accept": ["dial tone"]},
        {"key": "busy_signal", "audioset": "Busy signal", "family": "telephony", "accept": ["busy signal"]},
        # beep (electronic appliance beeps)
        {"key": "microwave_beep", "audioset": "Microwave oven", "family": "beep", "accept": ["microwave"]},
        {"key": "beeping_timer", "audioset": "Beep, bleep", "family": "beep", "accept": ["timer"]},
        {"key": "heart_monitor", "audioset": "Electrocardiograph / medical beep", "family": "beep",
         "accept": ["heart monitor", "monitor"]},
        {"key": "reversing_beep", "audioset": "Reversing beeps", "family": "beep",
         "accept": ["reversing", "backing up"]},
        {"key": "buzzer", "audioset": "Buzzer", "family": "beep", "accept": ["buzzer"]},
        # alarm
        {"key": "smoke_alarm", "audioset": "Smoke detector, smoke alarm", "family": "alarm",
         "accept": ["smoke alarm", "smoke detector"]},
        {"key": "alarm_clock", "audioset": "Alarm clock", "family": "alarm", "accept": ["alarm clock"]},
        {"key": "siren", "audioset": "Emergency vehicle siren", "family": "alarm", "accept": ["siren", "ambulance"]},
        {"key": "fire_alarm", "audioset": "Fire alarm", "family": "alarm", "accept": ["fire alarm"]},
        # bell
        {"key": "doorbell", "audioset": "Doorbell, ding-dong", "family": "bell", "accept": ["doorbell"]},
        {"key": "school_bell", "audioset": "Bell", "family": "bell", "accept": ["school bell"]},
        {"key": "cuckoo_clock", "audioset": "Cuckoo clock", "family": "bell", "accept": ["cuckoo"]},
        {"key": "referee_whistle", "audioset": "Whistle", "family": "bell", "accept": ["whistle", "referee"]},
        # vehicle
        {"key": "car_horn", "audioset": "Vehicle horn, car horn, honking", "family": "vehicle",
         "accept": ["car horn", "car"]},
        {"key": "train_horn", "audioset": "Train horn", "family": "vehicle", "accept": ["train horn", "train"]},
        # water
        {"key": "kettle_whistle", "audioset": "Steam whistle / boiling kettle", "family": "water",
         "accept": ["kettle"]},
        {"key": "running_water", "audioset": "Water tap, faucet", "family": "water",
         "accept": ["running water", "faucet"]},
        {"key": "water_drip", "audioset": "Drip", "family": "water", "accept": ["dripping", "water drip"]},
        # impact
        {"key": "door_knock", "audioset": "Knock", "family": "impact", "accept": ["knock", "knocking"]},
        {"key": "glass_break", "audioset": "Glass, shatter", "family": "impact",
         "accept": ["breaking glass", "glass", "shatter"]},
        {"key": "camera_shutter", "audioset": "Camera, single-lens reflex camera", "family": "impact",
         "accept": ["camera", "shutter"]},
        # human activity
        {"key": "clapping", "audioset": "Clapping / applause", "family": "activity",
         "accept": ["clapping", "applause"]},
        {"key": "keyboard_typing", "audioset": "Typing, computer keyboard", "family": "activity",
         "accept": ["typing", "keyboard"]},
        {"key": "sizzling", "audioset": "Frying (food) / sizzle", "family": "activity",
         "accept": ["sizzling", "frying"]},
        # tick
        {"key": "clock_ticking", "audioset": "Tick-tock, clock", "family": "tick",
         "accept": ["ticking clock", "ticking"]},
        # wind
        {"key": "wind_gust", "audioset": "Wind", "family": "wind", "accept": ["wind"]},
    ]


def _substr_clash(a_accept: list[str], b_accept: list[str]) -> bool:
    """True if any accept phrase of one set is a case-insensitive substring of one in the other set."""
    for x in a_accept:
        for y in b_accept:
            xl, yl = x.lower(), y.lower()
            if xl in yl or yl in xl:
                return True
    return False


def compatible(a: dict, b: dict) -> bool:
    """Return whether two sounds may form a minimal pair.

    The families must differ (acoustically distinct sounds) and no accept phrase of one may be a substring of the
    other's (a correct answer for one variant never satisfies the partner's accept set).
    """
    if a["key"] == b["key"] or a["family"] == b["family"]:
        return False
    return not _substr_clash(a["accept"], b["accept"])


def _spaced(key: str) -> str:
    return key.replace("_", " ")


def build_items(n_items: int, clips: list[tuple[str, str]], seed: int) -> list[dict]:
    """Design `n_items` ambient minimal pairs over `clips` = [(scene_uid, clip_name)] (pure, deterministic).

    The compatible pairs and the clips are shuffled with one seeded generator; item i takes clip i, question
    i mod 5 and pair i mod |pairs|, swapping which sound is variant A on odd items. `clips` is shuffled in place.
    """
    meta = SOUND_META()
    pairs = [(a, b) for i, a in enumerate(meta) for b in meta[i + 1:] if compatible(a, b)]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    rng.shuffle(clips)

    def variant(self_s: dict, other_s: dict) -> dict:
        return {"label": self_s["key"], "ambient": self_s["key"], "audioset": self_s["audioset"],
                "gt": f"That is the {_spaced(self_s['key'])}.", "accept": list(self_s["accept"]),
                "reject": list(other_s["accept"])}

    items: list[dict] = []
    for i in range(min(n_items, len(clips))):
        scene_uid, clip = clips[i]
        sa, sb = pairs[i % len(pairs)]
        if i % 2:  # alternate which sound is A so neither slot is biased toward a family
            sa, sb = sb, sa
        items.append({
            "item_id": f"AMB_{i:04d}",
            "type": AXIS,
            "skill": "sound_grounding",
            "scene_uid": scene_uid,
            "scene_clip": clip,
            "inject_offset_s": None,  # set at render time (clamped to the clip)
            "base_text": IDENTIFY_QUESTIONS[i % len(IDENTIFY_QUESTIONS)],
            "paralinguistic_factor": f"co-occurring ambient sound ({_spaced(sa['key'])} vs {_spaced(sb['key'])})",
            "renderable_now": True,
            "render_method": "ambient_overlay",
            "variant_a": variant(sa, sb),
            "variant_b": variant(sb, sa),
        })
    return items


# ----------------------------------------------------------------------------------------------------------------
# Scenes and item designs
# ----------------------------------------------------------------------------------------------------------------

def media_root() -> Path:
    """Return the fixed output root shared by step 1 (sources) and step 2 (rendering)."""
    return paths.workspace() / "data" / DATASET


def _refs(ctx) -> set[str]:
    """Scene uids (first 8 characters of the Ego4D video uid) with a camera-wearer voice from step 1's speech stage."""
    refs_dir = ctx.root("refs_dir")
    if not refs_dir.is_dir():
        raise FileNotFoundError(f"{refs_dir} is missing: run step 1 (stage speech) to cut the wearer voices")
    return {f[:-4] for f in os.listdir(refs_dir) if f.endswith(".wav")}


def _scene_rows(ctx) -> list[dict]:
    """AVD question moments usable as scenes: valid timing, an existing source video and a non-empty question.

    Rows use the AVD question fields (`video_uid`, `q_start_sec`, `q_end_sec` clip-relative; `video_start_time`
    absolute in the full video; `question`). Step-1 AVD request rows (`absolute_start_s`, `clip_relative_*`,
    `raw_asr_seed_for_recall_only`) are accepted too.
    """
    rows = []
    with open(ctx.root("scenes"), encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            if "absolute_start_s" in r:
                r = {"video_uid": r["video_uid"], "q_start_sec": r["clip_relative_start_s"],
                     "q_end_sec": r["clip_relative_end_s"], "video_start_time": r["absolute_start_s"],
                     "question": r.get("raw_asr_seed_for_recall_only", "")}
            video = ctx.root("video_dir") / f"{r['video_uid']}.mp4"
            if r.get("video_start_time") is None or not video.is_file() or not (r.get("question") or "").strip():
                continue
            rows.append(r)
    return rows


def _scene_clip_name(r: dict) -> str:
    return f"{r['video_uid'][:8]}_{int(round(float(r['q_start_sec']) * 100)):07d}.mp4"


def _clips_dir(ctx) -> Path:
    return Path(ctx.source["clips_dir"]) if ctx.source["clips_dir"] else media_root() / "scene_clips"


def list_clips(ctx) -> list[tuple[str, str]]:
    """[(scene_uid, clip_name)] for every scene clip whose 8-char scene uid has a wearer voice reference.

    With `clips_dir` the existing clips are listed (sorted by name); otherwise the clips planned from `scenes`.
    """
    refs = _refs(ctx)
    if ctx.source["clips_dir"]:
        names = sorted(n for n in os.listdir(ctx.source["clips_dir"]) if n.endswith(".mp4"))
    else:
        names = sorted({_scene_clip_name(r) for r in _scene_rows(ctx)})
    return [(n.split("_")[0], n) for n in names if n.split("_")[0] in refs]


def scenes_by_clip(ctx) -> dict[str, dict]:
    """Scene clip name -> the AVD question moment it is cut from (empty when `scenes` is not set)."""
    return {_scene_clip_name(r): r for r in _scene_rows(ctx)} if ctx.source["scenes"] else {}


def cut_scene_clips(ctx, rows: list[dict]) -> int:
    """Cut the missing scene clips of `rows` (AVD question moments) into the clip folder; returns the number cut."""
    cut = 0
    for r in rows:
        out = _clips_dir(ctx) / _scene_clip_name(r)
        if not out.is_file():
            cut += bool(_cut_scene_clip(ctx, r, out))
    return cut


def _cut_scene_clip(ctx, row: dict, out: Path) -> bool:
    """Cut [onset - pre, onset + question + post] at 480p with mono 16 kHz audio (the scene's real voice kept)."""
    pre, post = float(ctx.source["scene_pre_s"]), float(ctx.source["scene_post_s"])
    qdur = max(1.0, float(row["q_end_sec"]) - float(row["q_start_sec"]))
    start = float(row["video_start_time"]) - pre
    return run_ffmpeg(["-ss", f"{max(0, start):.2f}", "-i", str(ctx.root("video_dir") / f"{row['video_uid']}.mp4"),
                       "-t", f"{qdur + pre + post:.2f}", "-vf", "scale=480:-2", "-c:v", "libx264", "-crf", "30",
                       "-preset", "veryfast", "-c:a", "aac", "-ac", "1", "-ar", "16000", "-movflags", "+faststart"],
                      out)


def _layer1_passed(ctx) -> set[str] | None:
    """Item ids marked `passed` in the Layer-1 acceptance report, or None when no report is configured."""
    path = ctx.params["layer1_report"]
    if not path:
        return None
    return {str(it["id"]) for it in read_json(path).get("items", []) if it.get("passed")}


def designs(ctx) -> list[dict]:
    """Accepted item designs merged with their render records (`items/<item_id>.json`) when present."""
    items = build_items(int(ctx.params["n_items"]), list_clips(ctx), int(ctx.params["seed"]))
    keep = _layer1_passed(ctx)
    if keep is None:
        ctx.log("no Layer-1 report configured: keeping every designed item")
    out = []
    for it in items:
        if keep is not None and it["item_id"] not in keep:
            continue
        record = media_root() / "items" / f"{it['item_id']}.json"
        if record.is_file():
            rec = read_json(record)
            if _same_design(rec, it):
                it = rec
            else:  # the design changed (other clips, seed or count): its old media must be rebuilt
                it["stale_media"] = True
        it["axis"] = AXIS
        it["layer1_passed"] = keep is not None
        it["render_status"] = render_status(it)
        out.append(it)
    return out


def _same_design(a: dict, b: dict) -> bool:
    return (a.get("scene_clip") == b["scene_clip"] and a.get("base_text") == b["base_text"]
            and all(a.get(vk, {}).get("ambient") == b[vk]["ambient"] for vk in ("variant_a", "variant_b")))


def render_status(item: dict) -> str:
    """Return "rendered" iff the muted scene and both variant clips exist on disk, else "pending"."""
    files = [item.get("scene_video")] + [item.get(vk, {}).get("spoken_video") for vk in ("variant_a", "variant_b")]
    return "rendered" if all(files) and all(os.path.isfile(p) for p in files) else "pending"


# ----------------------------------------------------------------------------------------------------------------
# Sound bank (numpy synthesis; exact recipes)
# ----------------------------------------------------------------------------------------------------------------

def synthesize_bank(out_dir: str | Path) -> dict[str, str]:
    """Synthesize every sound to `<out_dir>/<key>.wav` (24 kHz, peak-normalized to 0.9); returns {key: path}.

    One seeded generator is consumed in bank order, so the bank is rebuilt as a whole when any file is missing.
    """
    out_dir = Path(out_dir)
    out = {m["key"]: str(out_dir / f"{m['key']}.wav") for m in SOUND_META()}
    if all(os.path.isfile(p) for p in out.values()):
        return out
    import numpy as np
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    def tone(freq, dur):
        t = np.arange(int(dur * SR)) / SR
        wave = np.sin(2 * np.pi * freq * t)
        edge = max(1, int(0.005 * SR))
        ramp = np.ones_like(wave)
        ramp[:edge] = np.linspace(0, 1, edge)
        ramp[-edge:] = np.linspace(1, 0, edge)
        return wave * ramp

    def square(freq, dur):
        return np.sign(tone(freq, dur)) * 0.6

    def sil(dur):
        return np.zeros(int(dur * SR))

    def seq(*segs):
        return np.concatenate(segs) if segs else np.zeros(0)

    def noise(dur):
        return rng.standard_normal(int(dur * SR))

    def lowpass(x, k):
        ker = np.hanning(k)
        ker /= ker.sum()
        return np.convolve(x, ker, mode="same")

    def highpass(x, k):
        return x - lowpass(x, k)

    def decay(x, tau):
        t = np.arange(len(x)) / SR
        return x * np.exp(-t / tau)

    def click(dur, tau, lp):
        return decay(lowpass(noise(dur), lp), tau)

    def gen(key):  # noqa: C901 - one recipe per sound
        if key == "phone_ring":
            burst = (tone(440, 0.4) + tone(480, 0.4)) / 2
            return seq(burst, sil(0.2), burst, sil(0.2), burst)
        if key == "dial_tone":
            return (tone(350, 2.0) + tone(440, 2.0)) / 2
        if key == "busy_signal":
            b = (tone(480, 0.5) + tone(620, 0.5)) / 2
            return seq(b, sil(0.5), b, sil(0.5), b)
        if key == "microwave_beep":
            b = tone(1000, 0.15)
            return seq(b, sil(0.15), b, sil(0.15), b)
        if key == "beeping_timer":
            b = tone(1000, 0.1)
            return seq(*sum(([b, sil(0.4)] for _ in range(5)), []))
        if key == "heart_monitor":
            b = tone(1000, 0.08)
            return seq(b, sil(0.92), b, sil(0.92), b)
        if key == "reversing_beep":
            b = tone(1200, 0.25)
            return seq(b, sil(0.35), b, sil(0.35), b, sil(0.35), b)
        if key == "buzzer":
            return square(180, 0.7)
        if key == "smoke_alarm":
            b = tone(3100, 0.1)
            trip = seq(b, sil(0.05), b, sil(0.05), b)
            return seq(trip, sil(0.4), trip)
        if key == "alarm_clock":
            b = square(2000, 0.2)
            return seq(*sum(([b, sil(0.12)] for _ in range(6)), []))
        if key == "siren":
            t = np.arange(int(2.5 * SR)) / SR
            f = 900 + 300 * np.sin(2 * np.pi * 0.8 * t)
            return np.sin(2 * np.pi * f * t)
        if key == "fire_alarm":
            t = np.arange(int(2.5 * SR)) / SR
            return np.sin(2 * np.pi * 800 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 6 * t))
        if key == "doorbell":
            return seq(tone(659.25, 0.5), sil(0.05), tone(523.25, 0.8))
        if key == "school_bell":
            t = np.arange(int(2.5 * SR)) / SR
            return np.sin(2 * np.pi * 1500 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 12 * t))
        if key == "cuckoo_clock":
            call = seq(tone(784, 0.35), tone(659, 0.35))
            return seq(call, sil(0.25), call)
        if key == "referee_whistle":
            t = np.arange(int(1.0 * SR)) / SR
            return np.sin(2 * np.pi * (2800 + 120 * np.sin(2 * np.pi * 14 * t)) * t)
        if key == "car_horn":
            honk = (tone(400, 0.6) + tone(500, 0.6) + 0.5 * tone(800, 0.6)) / 2.5
            return seq(honk, sil(0.15), honk)
        if key == "train_horn":
            return (tone(311, 2.0) + tone(415, 2.0) + tone(523, 2.0)) / 3
        if key == "kettle_whistle":
            t = np.arange(int(2.2 * SR)) / SR
            return np.sin(2 * np.pi * (1700 + 200 * t / 2.2) * t) * (1 + 0.05 * np.sin(2 * np.pi * 6 * t))
        if key == "running_water":
            x = highpass(noise(2.5), 41)
            env = 0.7 + 0.3 * np.sin(2 * np.pi * 2.0 * (np.arange(len(x)) / SR))
            return x * env
        if key == "water_drip":
            plink = decay(tone(900, 0.15), 0.05)
            c = 0.2 * click(0.02, 0.01, 21)
            plink[: len(c)] += c  # short attack click at the plink onset
            return seq(plink, sil(0.55), plink, sil(0.55), plink, sil(0.55), plink)
        if key == "door_knock":
            thud = decay(lowpass(noise(0.12), 121), 0.03)
            return seq(thud, sil(0.22), thud, sil(0.22), thud)
        if key == "glass_break":
            burst = decay(noise(0.12), 0.05)
            tink = np.zeros(int(0.6 * SR))
            for _ in range(8):
                f = float(rng.uniform(2500, 6000))
                seg = decay(tone(f, 0.12), 0.04)
                s = int(rng.uniform(0.05, 0.45) * SR)
                tink[s: s + len(seg)] += seg[: len(tink) - s]
            return seq(burst, tink)
        if key == "camera_shutter":
            c = click(0.03, 0.012, 61)
            return seq(c, sil(0.05), c)
        if key == "clapping":
            claps = []
            for _ in range(6):
                claps += [decay(highpass(noise(0.04), 21), 0.015), sil(float(rng.uniform(0.14, 0.26)))]
            return seq(*claps)
        if key == "keyboard_typing":
            keys = []
            for _ in range(22):
                keys += [decay(highpass(noise(0.012), 11), 0.006), sil(float(rng.uniform(0.05, 0.14)))]
            return seq(*keys)
        if key == "sizzling":
            x = highpass(noise(2.5), 15)
            spikes = (rng.standard_normal(len(x)) > 2.7).astype(float) * rng.standard_normal(len(x))
            return x * 0.6 + spikes * 0.4
        if key == "clock_ticking":
            tick = decay(highpass(noise(0.02), 15), 0.008)
            return seq(tick, sil(0.98), tick, sil(0.98), tick)
        if key == "wind_gust":
            x = lowpass(noise(2.5), 401)
            env = 0.3 + 0.7 * np.sin(np.pi * np.arange(len(x)) / len(x))
            return x * env
        raise ValueError(f"no synth for {key!r}")

    for meta in SOUND_META():
        wave = gen(meta["key"]).astype(np.float64)
        wave = wave / (np.abs(wave).max() + 1e-9) * 0.9
        path = out[meta["key"]]
        tmp = out_dir / f".{meta['key']}.{os.getpid()}.tmp.wav"
        sf.write(str(tmp), wave.astype(np.float32), SR)
        os.replace(tmp, path)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Question TTS (CosyVoice2 zero-shot clone; VibeVoice fallback). Heavy imports are deferred.
# ----------------------------------------------------------------------------------------------------------------

def _cosyvoice_tts(ctx):
    """`tts(text, voice_ref_wav, out_path)` backed by CosyVoice2-0.5B `inference_zero_shot` (24 kHz output)."""
    import sys

    code_dir = str(ctx.root("tts_code_dir"))
    device = ctx.source["device"]
    if device and device != "cuda":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "" if device == "cpu" else device.split(":")[-1])
    for p in (code_dir, os.path.join(code_dir, "third_party", "Matcha-TTS")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.file_utils import load_wav

    # The released weights ship neither jit graphs nor TensorRT engines.
    tts = CosyVoice2(str(ctx.root("tts_model")), load_jit=False, load_trt=False, fp16=False)
    ref_cache: dict[str, Any] = {}

    def run(text: str, voice_ref: str, out_path: str) -> None:
        if voice_ref not in ref_cache:
            ref_cache[voice_ref] = load_wav(voice_ref, 16000)
        gen = tts.inference_zero_shot(text, COSYVOICE_PROMPT_TEXT, ref_cache[voice_ref], stream=False,
                                      speed=COSYVOICE_SPEED)
        chunks = [o["tts_speech"] for o in gen]
        if not chunks:
            raise RuntimeError("CosyVoice2 produced no audio")
        speech = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        tmp = f"{out_path}.{os.getpid()}.tmp.wav"
        torchaudio.save(tmp, speech, tts.sample_rate)
        os.replace(tmp, out_path)

    return run


def _vibevoice_model_dir(ctx) -> str:
    """VibeVoice weights dir whose processor config uses `vibevoice_lm_tokenizer` as text tokenizer.

    An overlay directory under the workspace links every weight file and carries the edited
    `preprocessor_config.json`, so nothing outside the workspace changes.
    """
    model = ctx.root("vibevoice_model")
    lm_tokenizer = ctx.source["vibevoice_lm_tokenizer"]
    if not lm_tokenizer:
        return str(model)
    overlay = media_root() / "vibevoice_model"
    overlay.mkdir(parents=True, exist_ok=True)
    for entry in os.listdir(model):
        link = overlay / entry
        if entry != "preprocessor_config.json" and not link.exists():
            os.symlink(model / entry, link)
    cfg = read_json(model / "preprocessor_config.json")
    cfg["language_model_pretrained_name"] = lm_tokenizer
    write_json(overlay / "preprocessor_config.json", cfg)
    return str(overlay)


def _first_utterance_seconds(wav_path: str) -> float:
    """Return the length (s) of the first spoken utterance, used to trim runaway VibeVoice output.

    Scans a 40 ms RMS envelope (20 ms hop) for the first sustained (>= 0.12 s) low-energy gap after 0.8 s, trying
    thresholds -32..-16 dB and accepting gap starts in [1, 7] s; falls back to 5 s.
    """
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(wav_path)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    hop, win = int(0.02 * sr), int(0.04 * sr)
    env = np.array([np.sqrt(np.mean(audio[i: i + win] ** 2)) for i in range(0, len(audio) - win, hop)])
    if len(env) == 0:
        return len(audio) / sr
    db = 20 * np.log10(env / (env.max() + 1e-9) + 1e-9)
    gap_frames, start = int(0.12 / 0.02), int(0.8 / 0.02)
    for thr in (-32, -28, -24, -20, -16):
        run = 0
        for i in range(start, len(db)):
            if db[i] < thr:
                run += 1
                if run >= gap_frames:
                    end = (i - run + 1) * 0.02
                    if 1.0 <= end <= 7.0:
                        return end + 0.12
            else:
                run = 0
    return 5.0


def _prep_question_wav(wav: str, tmp_dir: Path) -> str:
    """Return `wav`, or a copy trimmed to its first utterance (0.1 s fade-out) when longer than `RUNAWAY_MAX_S`."""
    if probe_media(wav)[0] <= RUNAWAY_MAX_S:
        return wav
    keep = _first_utterance_seconds(wav)
    trimmed = tmp_dir / ("q_" + os.path.basename(wav))
    fade_st = max(0.0, keep - 0.1)
    if not run_ffmpeg(["-i", wav, "-t", f"{keep:.2f}", "-af", f"afade=t=out:st={fade_st:.2f}:d=0.1"], trimmed):
        raise RuntimeError(f"trimming failed: {wav}")
    return str(trimmed)


def _vibevoice_tts(ctx):
    """`tts(text, voice_ref_wav, out_path)` backed by VibeVoice-1.5B (single speaker, greedy, cfg 1.3)."""
    import torch
    from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
    from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

    model_dir = _vibevoice_model_dir(ctx)
    processor = VibeVoiceProcessor.from_pretrained(model_dir)
    model = VibeVoiceForConditionalGenerationInference.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=ctx.source["device"], attn_implementation="sdpa")
    model.eval()
    model.set_ddpm_inference_steps(num_steps=VIBEVOICE_DDPM_STEPS)
    tmp_dir = media_root() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def run(text: str, voice_ref: str, out_path: str) -> None:
        raw = out_path + ".raw.wav"
        inputs = processor(text=[f"Speaker 0: {text}"], voice_samples=[[voice_ref]], padding=True,
                           return_tensors="pt")
        inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=None, cfg_scale=VIBEVOICE_CFG_SCALE,
                                 tokenizer=processor.tokenizer, generation_config={"do_sample": False}, verbose=False)
        processor.save_audio(outputs.speech_outputs[0], output_path=raw)
        trimmed = _prep_question_wav(raw, tmp_dir)
        if trimmed != out_path:
            shutil.move(trimmed, out_path)

    return run


# ----------------------------------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------------------------------

def _mute_scene_video(clip: str, out: Path) -> bool:
    """The scene clip's video stream without audio (the shared transcript-condition video)."""
    return run_ffmpeg(["-i", clip, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=480:-2",
                       "-movflags", "+faststart"], out)


def _mux_spoken(ctx, scene_video: str, question_wav: str, ambient_wav: str, offset_s: float, out: Path) -> bool:
    """Mux the question and the ambient sound onto the muted scene at `offset_s`.

    Both are delayed to `offset_s` and mixed with `amix` (duration of the question track); the video is copied and
    cut to the audio (`-shortest`).
    """
    delay = int(offset_s * 1000)
    graph = (f"[1:a]adelay={delay}|{delay},volume={ctx.params['question_volume']}[q];"
             f"[2:a]adelay={delay}|{delay},volume={ctx.params['ambient_volume']}[amb];"
             f"[q][amb]amix=inputs=2:duration=first:dropout_transition=0[a]")
    return run_ffmpeg(["-i", scene_video, "-i", question_wav, "-i", ambient_wav, "-filter_complex", graph,
                       "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-shortest"], out)


def render(ctx, items: list[dict]) -> None:
    """Render media for `items` in place and persist each render record (`items/<item_id>.json`); resumable.

    Muted scenes are cached per scene clip and question wavs per (scene, question), so shared clips and voices are
    produced once; existing outputs are reused. An item whose media cannot be produced stays "pending".
    """
    root = media_root()
    sounds = synthesize_bank(root / "sounds")
    by_scene_row = {}
    if not ctx.source["clips_dir"]:
        by_scene_row = {_scene_clip_name(r): r for r in _scene_rows(ctx)}
    tts_fn = None
    scene_cache: dict[str, str] = {}
    wav_cache: dict[tuple[str, str], str] = {}
    for n, it in enumerate(items, 1):
        if it.pop("stale_media", False):
            for tag in ("scene", "A", "B"):
                stale = root / "media" / f"{it['item_id']}_{tag}.mp4"
                if stale.is_file():
                    stale.unlink()
        if render_status(it) == "rendered" and it.get("inject_offset_s") is not None:
            continue
        clip = _clips_dir(ctx) / it["scene_clip"]
        if not clip.is_file() and it["scene_clip"] in by_scene_row:
            _cut_scene_clip(ctx, by_scene_row[it["scene_clip"]], clip)
        if not clip.is_file():
            ctx.log(f"{it['item_id']}: scene clip missing ({clip}); left pending")
            continue
        dur = probe_media(clip)[0]
        offset = min(float(ctx.params["inject_offset_s"]),
                     max(float(ctx.params["inject_min_s"]), dur - float(ctx.params["inject_tail_s"])))
        it["inject_offset_s"] = round(offset, 2)

        scene_mp4 = scene_cache.get(it["scene_clip"])
        if scene_mp4 is None:
            scene_mp4 = str(root / "media" / f"{it['item_id']}_scene.mp4")
            if not _mute_scene_video(str(clip), Path(scene_mp4)):
                ctx.log(f"{it['item_id']}: muting the scene failed; left pending")
                continue
            scene_cache[it["scene_clip"]] = scene_mp4
        it["scene_video"] = scene_mp4

        key = (it["scene_uid"], it["base_text"])
        qwav = wav_cache.get(key)
        if qwav is None:
            qwav = str(root / "tts" / f"{it['scene_uid']}_{hashlib.md5(it['base_text'].encode()).hexdigest()[:8]}.wav")
            if not os.path.exists(qwav):
                if tts_fn is None:
                    engine = ctx.source["tts_engine"]
                    if engine not in ("cosyvoice", "vibevoice"):
                        raise ValueError(f"sources.{DATASET}.tts_engine must be cosyvoice or vibevoice: {engine!r}")
                    tts_fn = _cosyvoice_tts(ctx) if engine == "cosyvoice" else _vibevoice_tts(ctx)
                Path(qwav).parent.mkdir(parents=True, exist_ok=True)
                tts_fn(it["base_text"], str(ctx.root("refs_dir") / f"{it['scene_uid']}.wav"), qwav)
            wav_cache[key] = qwav

        for vk, tag in (("variant_a", "A"), ("variant_b", "B")):
            v = it[vk]
            spoken = root / "media" / f"{it['item_id']}_{tag}.mp4"
            if _mux_spoken(ctx, scene_mp4, qwav, sounds[v["ambient"]], it["inject_offset_s"], spoken):
                v["spoken_video"] = str(spoken)
                v["spoken_duration_s"] = round(probe_media(spoken)[0], 3)
            v["question_wav"] = qwav
            v["ambient_wav"] = sounds[v["ambient"]]
        it["render_status"] = render_status(it)
        write_json(root / "items" / f"{it['item_id']}.json", it)
        if n % 25 == 0:
            ctx.log(f"rendered {n}/{len(items)} items")


# ----------------------------------------------------------------------------------------------------------------
# Adapter interface
# ----------------------------------------------------------------------------------------------------------------

def _variants(it: dict):
    for vk, v in (("variant_a", "a"), ("variant_b", "b")):
        yield v, ("A" if v == "a" else "B"), it[vk]


def sources(ctx) -> list[dict]:
    """One Source per variant clip of every accepted item design (`meta.rendered` tells whether it exists yet)."""
    out = []
    for it in designs(ctx):
        for v, tag, var in _variants(it):
            clip = var.get("spoken_video") or str(media_root() / "media" / f"{it['item_id']}_{tag}.mp4")
            out.append(make_source(DATASET, f"{it['item_id']}_{v}", view="ego", video_path=clip, audio_path=clip,
                                   duration_s=var.get("spoken_duration_s", 0.0),
                                   meta={"generated": True, "item_id": it["item_id"], "variant": v,
                                         "ambient": var["ambient"], "scene_video_uid": it["scene_uid"],
                                         "scene_clip": it["scene_clip"], "inject_offset_s": it["inject_offset_s"],
                                         "rendered": os.path.isfile(clip)}))
    return out


def native_events(ctx, src: dict) -> list[dict]:
    """The injected cues of a rendered variant clip: the spoken question and the overlaid ambient sound."""
    meta = src["meta"]
    if not meta.get("rendered") or meta.get("inject_offset_s") is None:
        return []
    record = media_root() / "items" / f"{meta['item_id']}.json"
    if not record.is_file():
        return []
    it = read_json(record)
    t = float(it["inject_offset_s"])
    return [make_event(t, None, "audio", f"Speech (wearer): {it['base_text']}", "native", kind="injected_question"),
            make_event(t, None, "audio", _spaced(meta["ambient"]), "native", kind="injected_ambient")]


class Rules(RuleSet):
    """Both variants of every accepted item as reactive questions, grouped by scene (the pool builder's clips)."""

    name = "paraling"
    capabilities = ("paralinguistic",)

    def __init__(self, items: list[dict], require_rendered: bool = True) -> None:
        self._by_scene: dict[str, list[dict]] = {}
        for it in items:
            if it.get("renderable_now") and (it["render_status"] == "rendered" or not require_rendered):
                self._by_scene.setdefault(it.get("scene_uid", "?"), []).append(it)

    @classmethod
    def from_ctx(cls, ctx) -> "Rules":
        return cls(designs(ctx))

    def clips(self, capability: str) -> list[str]:
        return list(self._by_scene) if capability == "paralinguistic" else []

    def emit(self, clip_id: str, planned_offset_s: float | None = None) -> list[dict]:
        out = []
        for it in self._by_scene.get(clip_id, []):
            inj = it["inject_offset_s"] if it.get("inject_offset_s") is not None else planned_offset_s
            if inj is None:
                continue
            for v, _tag, var in _variants(it):
                if not (var.get("gt") or "").strip():
                    continue
                out.append(make_qa(
                    DATASET, uid=f"{it['item_id']}_{v}", source_id=source_id(DATASET, f"{it['item_id']}_{v}"),
                    skill="paralinguistic", mode="reactive", question=it["base_text"], answer=var["gt"],
                    question_time_s=inj, evidence=(0.0, inj), required_modality="audio", gt_source="derived_rule",
                    origin="annotation", generator="paralinguistic_ambient",
                    meta={"video_uid": clip_id, "pair_id": it["item_id"], "variant": var["label"],
                          "ambient": var["ambient"], "audioset": var["audioset"], "accept": var["accept"],
                          "reject": var["reject"], "axis": AXIS, "paralinguistic_factor": it["paralinguistic_factor"],
                          "transcription_proof": True, "scene_video_uid": it["scene_uid"],
                          "scene_clip": it["scene_clip"], "clip": var.get("spoken_video", ""),
                          "question_wav": var.get("question_wav", ""), "render_status": it["render_status"],
                          "generated": True}))
        return out


def rule_sets(ctx) -> list[RuleSet]:
    """Annotation-rule view for the step-2 pool builder (run `generate_qa` first so the media exist)."""
    return [Rules.from_ctx(ctx)]


def generate_qa(ctx) -> list[dict]:
    """Design the items, render this shard's media (skipped with --dry_run) and return its QA records.

    With --dry_run nothing is written or rendered: records use the configured injection offset (the value every
    clip of at least inject_offset_s + inject_tail_s seconds gets) and are marked "pending".
    """
    items = ctx.select(designs(ctx))
    if ctx.dry_run:
        pending = sum(it["render_status"] != "rendered" for it in items)
        ctx.log(f"dry run: {len(items)} items ({pending} to render), {2 * len(items)} variant questions")
        rules = Rules(items, require_rendered=False)
        offset = float(ctx.params["inject_offset_s"])
        return [qa for clip in rules.clips("paralinguistic") for qa in rules.emit(clip, planned_offset_s=offset)]
    render(ctx, items)
    rules = Rules(items)
    pending = sum(it["render_status"] != "rendered" for it in items)
    if pending:
        ctx.log(f"{pending}/{len(items)} items still pending (missing scene clip, reference voice or media)")
    return [qa for clip in rules.clips("paralinguistic") for qa in rules.emit(clip)]
