# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3-TTS synthesis, the real-speaker voice bank, voice assignment and synthesis checks (paper step 5).

Public API
    build_bank(candidates, out_dir, count=100, extra_banks=()) -> bank_path   k-center bank of real recordings
    cut_voice_bank(sources_jsonl, video_dirs, out_dir) -> bank_path   the released bank, cut from its source videos
    load_bank(path, labels=None) -> references        validated bank with gender/language labels (F0 fallback)
    same_video_references(references, keys) -> list   bank voices recorded in the conversation's own video
    assign_voice(references, voice_key, ...) -> (reference, pool, policy)
    label_visual_gender(client, frames, context) -> {"visual_gender", "confidence", "reason", "raw"}
    balanced_shards(rows, num_shards, key) -> list of row lists (all rows of one voice key on one shard)
    Synthesizer(model, device).synthesize(rows, batch_size, max_new_tokens) -> reports
    Transcriber(model).transcribe(wavs, batch_size, max_new_tokens) -> transcripts
    count_words(text), wer(reference, hypothesis)

Voice policy (one voice per source video): a recording of the same speaker (`same_speaker`), else a bank voice
recorded in the same video, else a bank voice whose gender matches the visible speaker's gender (labelled from video
frames by a VLM) in the target language, else a voice in the target language. Choices are stable hashes of the voice
key, so reruns assign the same voices. Heavy dependencies (torch, qwen_tts, transformers, librosa, numpy, soundfile)
are imported only by the functions that need them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import shutil
from typing import Any, Iterable, Sequence

from omnistream import media

MODEL_NAME = "Qwen3-TTS-12Hz-1.7B-Base"
UNKNOWN = "unknown"
MULTILINGUAL = "multilingual"
# Reference voices are bucketed by median F0 when no manual label exists.
MALE_F0_MAX_HZ, FEMALE_F0_MIN_HZ = 155.0, 185.0
BANK_FEATURES = ("f0_median_hz", "f0_range_octaves", "rms_dbfs", "spectral_centroid_hz", "zero_crossing_rate",
                 "active_ratio")

VISUAL_GENDER_SYSTEM = """You label a visually perceived speaker-gender bucket for TTS reference matching.

Look only at the provided chronological video frames. Return ONLY compact JSON:
{
  "visual_gender": "female" | "male" | "nonbinary" | "unknown",
  "confidence": 0.0-1.0,
  "reason": "one short sentence"
}

Use "unknown" if the person is not visible, only hands/objects are visible, the view is too unclear,
or the frames do not support a gender-presentation label. This label is used only to choose a
reference voice pool for synthetic QA speech.
"""
ASR_PROMPT = ("You are a speech recognizer. Write down exactly the words spoken in this audio, word for word. "
              "Do not answer or respond to what is said. Output only the transcript.")


# ----------------------------------------------------------------------------------------------------------------
# Voice bank
# ----------------------------------------------------------------------------------------------------------------

def measure_reference(path: str) -> dict[str, Any]:
    """Interpretable voice and recording features of one real recording (librosa YIN F0, active frames)."""
    import librosa
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = np.mean(wav, axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if not wav.size or not np.isfinite(wav).all():
        raise ValueError("empty or non-finite waveform")
    frame, hop = 1024, 256
    rms = librosa.feature.rms(y=wav, frame_length=frame, hop_length=hop, center=True)[0]
    active = rms >= max(10 ** (-45.0 / 20.0), (float(np.max(rms)) if rms.size else 0.0) * 0.1)
    f0 = librosa.yin(wav, fmin=65.0, fmax=400.0, sr=sr, frame_length=frame, hop_length=hop)
    centroid = librosa.feature.spectral_centroid(y=wav, sr=sr, n_fft=frame, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(wav, frame_length=frame, hop_length=hop)[0]
    n = min(len(active), len(f0), len(centroid), len(zcr))
    active = active[:n]

    def median(values: Any, default: float = 0.0) -> float:
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else default

    active_f0 = f0[:n][active]
    if active_f0.size:
        lo, hi = np.percentile(active_f0, (10, 90))
        f0_range = float(math.log2(max(hi, 1.0) / max(lo, 1.0)))
    else:
        f0_range = 0.0
    return {"source_wav": os.path.abspath(path), "duration_s": round(len(wav) / float(sr), 6), "sample_rate": int(sr),
            "peak": round(float(np.max(np.abs(wav))), 8),
            "clipping_ratio": round(float(np.mean(np.abs(wav) >= 0.999)), 8),
            "active_ratio": round(float(np.mean(active)) if active.size else 0.0, 8),
            "rms_dbfs": round(20.0 * math.log10(max(median(rms[:n][active], 1e-8), 1e-8)), 6),
            "f0_median_hz": round(median(active_f0), 6), "f0_range_octaves": round(f0_range, 6),
            "spectral_centroid_hz": round(median(centroid[:n][active]), 6),
            "zero_crossing_rate": round(median(zcr[:n][active]), 8)}


def bank_eligible(ref: dict[str, Any]) -> bool:
    """Quality gate for a cloning reference: 1.5-12 s, >= 15% active, <= 1% clipped, F0 65-400 Hz."""
    return (1.5 <= float(ref["duration_s"]) <= 12.0 and float(ref["active_ratio"]) >= 0.15
            and float(ref["clipping_ratio"]) <= 0.01 and 65.0 <= float(ref["f0_median_hz"]) <= 400.0)


def select_k_center(rows: Sequence[dict[str, Any]], count: int) -> list[int]:
    """Deterministic k-center cover of the standardized `BANK_FEATURES` (starts at the most central row)."""
    import numpy as np

    if count >= len(rows):
        return list(range(len(rows)))
    x = np.asarray([[float(r[k]) for k in BANK_FEATURES] for r in rows], dtype=np.float64)
    std = x.std(axis=0)
    x = (x - x.mean(axis=0)) / np.where(std > 0, std, 1.0)
    center = x.mean(axis=0)
    first = min(range(len(rows)), key=lambda i: (float(np.sum((x[i] - center) ** 2)), str(rows[i]["source_wav"])))
    selected = [first]
    dist = np.sum((x - x[first]) ** 2, axis=1)
    dist[first] = -1.0
    while len(selected) < count:
        best = np.flatnonzero(np.isclose(dist, float(np.max(dist))))
        choice = int(min(best, key=lambda i: str(rows[int(i)]["source_wav"])))
        selected.append(choice)
        dist = np.minimum(dist, np.sum((x - x[choice]) ** 2, axis=1))
        dist[selected] = -1.0
    return selected


def build_bank(candidates: Iterable[dict[str, Any]], out_dir: str, count: int = 100,
               extra_banks: Sequence[str] = ()) -> str:
    """Select `count` diverse real recordings (k-center on acoustic features), append `extra_banks`, write the bank.

    Each candidate is {"wav": path, ...provenance such as source_id, video_path, speaker_id, language, gender}.
    Writes `<out_dir>/wavs/ref_<rank>_<name>.wav` and `<out_dir>/voice_bank.json`; returns the JSON path.
    """
    measured, rejected = [], []
    for cand in candidates:
        try:
            row = {**{k: v for k, v in cand.items() if k != "wav"}, **measure_reference(cand["wav"])}
        except Exception as error:  # noqa: BLE001 - unreadable recordings are rejected, not fatal
            rejected.append({"source_wav": cand.get("wav"), "reject_reason": repr(error)})
            continue
        (measured if bank_eligible(row) else rejected).append(row)
    if len(measured) < count:
        raise RuntimeError(f"only {len(measured)} eligible recordings for a {count}-voice bank")
    wav_dir = os.path.join(out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    selected = []
    for rank, index in enumerate(select_k_center(measured, count), start=1):
        row = dict(measured[index])
        dest = os.path.join(wav_dir, f"ref_{rank:03d}_{os.path.basename(row['source_wav'])}")
        shutil.copy2(row["source_wav"], dest)
        selected.append({**row, "bank_rank": rank, "bank_wav": os.path.abspath(dest)})
    for path in extra_banks:
        for ref in json.load(open(path))["references"]:
            selected.append({**ref, "bank_rank": len(selected) + 1})
    return _write_bank(out_dir, selected, rejected, len(measured),
                       "deterministic_k_center_on_interpretable_acoustic_features")


def cut_voice_bank(sources_jsonl: str, video_dirs: dict[str, str], out_dir: str, dry_run: bool = False) -> str | None:
    """Cut the voice bank's reference clips from their source videos and write the bank with its fixed ranks.

    `sources_jsonl` has one clip per line: {"bank_rank", "name", "dataset", "video", "start_s", "end_s",
    "sample_rate"} plus an optional "language"; `video_dirs` maps each dataset to the folder holding its videos.
    Writes `<out_dir>/wavs/<name>.wav` and `<out_dir>/voice_bank.json`; clips that already exist are kept. Returns the
    bank path (None on a dry run).
    """
    with open(sources_jsonl, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        row["_video"] = os.path.join(str(video_dirs.get(row["dataset"]) or ""), row["video"])
    missing = [row["_video"] for row in rows if not os.path.isfile(row["_video"])]
    print(f"[bank] {len(rows)} reference clips from {len({r['_video'] for r in rows})} videos"
          + (f"; {len(missing)} videos missing, e.g. {missing[0]}" if missing else ""), flush=True)
    if dry_run:
        return None
    if missing:
        raise FileNotFoundError(f"{len(missing)} source videos of the voice bank are missing, e.g. {missing[0]}")
    clips = []
    for row in rows:
        wav = os.path.join(out_dir, "wavs", f"{row['name']}.wav")
        if not os.path.isfile(wav):
            samples = media.extract_audio(row["_video"], float(row["start_s"]),
                                          float(row["end_s"]) - float(row["start_s"]), int(row["sample_rate"]),
                                          accurate=True)
            if not samples:
                raise RuntimeError(f"could not cut {row['name']} from {row['_video']}")
            media.write_wav(wav, samples, int(row["sample_rate"]))
        clips.append({"wav": wav, **{k: v for k, v in row.items() if not k.startswith("_") and k != "name"}})
    return bank_from_clips(clips, out_dir)


def bank_from_clips(clips: Sequence[dict[str, Any]], out_dir: str) -> str:
    """Write `<out_dir>/voice_bank.json` from already chosen clips ({"wav", "bank_rank", ...}), keeping their ranks."""
    refs, rejected = [], []
    for clip in sorted(clips, key=lambda c: int(c["bank_rank"])):
        try:
            row = {**{k: v for k, v in clip.items() if k != "wav"}, **measure_reference(clip["wav"])}
        except Exception as error:  # noqa: BLE001 - unreadable recordings are rejected, not fatal
            rejected.append({"source_wav": clip.get("wav"), "reject_reason": repr(error)})
            continue
        refs.append({**row, "bank_wav": os.path.abspath(clip["wav"])})
    return _write_bank(out_dir, refs, rejected, len(refs), "fixed_list")


def _write_bank(out_dir: str, selected: list[dict[str, Any]], rejected: list[dict[str, Any]], eligible: int,
                selection: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "voice_bank.json")
    payload = {"policy": {"real_audio_only": True, "voice_design_allowed": False, "selection": selection,
                          "features": list(BANK_FEATURES)},
               "eligible_count": eligible, "selected_count": len(selected), "rejected_count": len(rejected),
               "references": selected, "rejected": rejected}
    tmp = out + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, out)
    return out


def normalize_gender(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"f", "female", "woman", "girl", "feminine"}:
        return "female"
    if text in {"m", "male", "man", "boy", "masculine"}:
        return "male"
    if text in {"nb", "non_binary", "nonbinary", "gender_nonconforming"}:
        return "nonbinary"
    return UNKNOWN


def normalize_language(value: Any) -> str:
    if isinstance(value, (list, tuple, set)):
        values = {normalize_language(v) for v in value if str(v or "").strip()} - {UNKNOWN}
        if not values:
            return UNKNOWN
        return MULTILINGUAL if MULTILINGUAL in values or len(values) > 1 else next(iter(values))
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text or text in {"unknown", "unk", "none", "n_a", "na"}:
        return UNKNOWN
    if text.startswith("en") or text in {"english", "eng"}:
        return "english"
    if text.startswith(("zh", "cmn")) or text in {"chinese", "mandarin", "putonghua", "cn", "yue", "cantonese"}:
        return "chinese"
    if text in {"multi", "multilingual", "bilingual", "mixed", "code_switch", "code_switching"}:
        return MULTILINGUAL
    return text


def target_language(lang: Any) -> str:
    """Reference-language bucket wanted for a row language (English when unknown)."""
    value = normalize_language(lang)
    return value if value != UNKNOWN else "english"


def load_bank(path: str, labels: dict[str, dict[str, Any]] | None = None, male_f0_max_hz: float = MALE_F0_MAX_HZ,
              female_f0_min_hz: float = FEMALE_F0_MIN_HZ) -> list[dict[str, Any]]:
    """Load a real-audio voice bank and attach `reference_gender` / `reference_language` (+ their sources).

    `labels` maps a bank wav path, its basename or "bank_rank:<n>" to {"gender", "language"} (manual review);
    unlabelled genders fall back to the median-F0 bucket (<= 155 Hz male, >= 185 Hz female).
    """
    bank = json.load(open(path))
    policy = bank.get("policy") or {}
    if policy.get("real_audio_only") is not True or policy.get("voice_design_allowed") is not False:
        raise ValueError(f"{path} must be a real-audio bank (real_audio_only, no voice design)")
    refs = bank.get("references") or []
    if not refs:
        raise ValueError(f"{path} has no references")
    labels = labels or {}
    out = []
    for index, ref in enumerate(refs, start=1):
        ref = dict(ref)
        ref.setdefault("bank_rank", index)
        wav = str(ref.get("bank_wav") or "")
        label = next((labels[k] for k in (wav, os.path.basename(wav), f"bank_rank:{ref['bank_rank']}") if k in labels),
                     {})
        gender = normalize_gender(label.get("gender") or ref.get("reference_gender") or ref.get("gender"))
        gender_source = "reference_labels" if gender != UNKNOWN else ""
        if gender == UNKNOWN:
            f0 = float(ref.get("f0_median_hz") or 0.0)
            if 0.0 < f0 <= male_f0_max_hz:
                gender, gender_source = "male", f"acoustic_f0_le_{male_f0_max_hz:g}hz"
            elif f0 >= female_f0_min_hz:
                gender, gender_source = "female", f"acoustic_f0_ge_{female_f0_min_hz:g}hz"
        language = normalize_language(label.get("language") or ref.get("reference_language") or ref.get("language"))
        ref.update({"reference_gender": gender, "reference_gender_source": gender_source or "unlabeled",
                    "reference_language": language,
                    "reference_language_source": "reference_labels" if language != UNKNOWN else "unlabeled"})
        out.append(ref)
    return out


def voice_id(ref: dict[str, Any]) -> str:
    """Stable public id of a voice (`bank_<rank>` for bank voices, else the recording's file stem)."""
    if str(ref.get("bank_rank", "")).isdigit():
        return f"bank_{int(ref['bank_rank']):03d}"
    return "speaker_" + os.path.splitext(os.path.basename(str(ref.get("bank_wav") or "")))[0]


def same_video_references(references: Sequence[dict[str, Any]], keys: Iterable[str]) -> list[dict[str, Any]]:
    """Bank voices recorded in the same source video (matched on source_id, video path or video uid)."""
    wanted = {str(k) for k in keys if k}
    wanted |= {os.path.realpath(k) for k in list(wanted) if os.sep in k}
    out = {}
    for ref in references:
        own = {str(ref.get(k) or "") for k in ("source_id", "video_uid", "original_video_path", "video_path")}
        own |= {os.path.realpath(p) for p in list(own) if os.sep in p}
        if (own - {""}) & wanted:
            out[str(ref.get("bank_wav"))] = ref
    return [out[k] for k in sorted(out)]


def _choose(pool: Sequence[dict[str, Any]], seed_parts: list[Any]) -> dict[str, Any]:
    pool = sorted(pool, key=lambda r: str(r.get("bank_wav") or r.get("bank_rank")))
    digest = hashlib.sha256(json.dumps(seed_parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return pool[int(digest, 16) % len(pool)]


def _pool_name(ref: dict[str, Any], prefix: str = "") -> str:
    return f"{prefix}{ref.get('reference_gender') or UNKNOWN}:{ref.get('reference_language') or UNKNOWN}"


def assign_voice(references: Sequence[dict[str, Any]], voice_key: str, language: str = "english",
                 visual_gender: str = UNKNOWN, gender_labelled: bool = False,
                 same_video: Sequence[dict[str, Any]] = (), same_speaker: dict[str, Any] | None = None,
                 own_voice: dict[str, Any] | None = None) -> tuple[dict[str, Any], str, str]:
    """Pick the voice for one source video (or one audio-only dialogue): (reference, pool, selection policy).

    Priority: the asking speaker's own recording, the camera wearer's voice cut from the same video, a bank voice
    recorded in the same video, a bank voice matching the visible speaker's gender, then a deterministic bank voice.
    """
    if same_speaker is not None:
        return same_speaker, _pool_name(same_speaker, "same_speaker:"), "same_speaker_reference_audio"
    if own_voice is not None:
        return own_voice, _pool_name(own_voice, "own_video:"), "own_video_wearer_voice"
    lang = target_language(language)
    preferred = [lang, MULTILINGUAL]
    if same_video:
        ref = _choose(same_video, ["same_video_reference", lang, voice_key])
        policy = "same_video_reference"
        if ref.get("reference_language") in preferred:
            policy += f"_language_{ref['reference_language']}"
        return ref, _pool_name(ref, "same_video:"), policy
    gender = normalize_gender(visual_gender)
    if gender != UNKNOWN and gender_labelled:
        for language_ in preferred:
            pool = [r for r in references if r.get("reference_gender") == gender
                    and r.get("reference_language") == language_]
            if pool:
                ref = _choose(pool, ["visual_gender_language_reference", gender, language_, voice_key])
                return ref, _pool_name(ref), f"visual_gender_{gender}_reference_language_{language_}_pool"
        if lang == "chinese":
            for language_ in preferred:
                pool = [r for r in references if r.get("reference_language") == language_]
                if pool:
                    ref = _choose(pool, ["reference_language_before_gender_fallback", language_, gender, voice_key])
                    return ref, _pool_name(ref), f"reference_language_{language_}_pool_before_gender_fallback"
        pool = [r for r in references if r.get("reference_gender") == gender]
        if pool:
            ref = _choose(pool, ["visual_gender_any_language_reference", gender, voice_key])
            return ref, _pool_name(ref), f"visual_gender_{gender}_any_language_pool"
    for language_ in preferred:
        pool = [r for r in references if r.get("reference_language") == language_]
        if pool:
            ref = _choose(pool, ["reference_language", language_, voice_key])
            return ref, _pool_name(ref), f"reference_language_{language_}_pool"
    pool = [r for r in references if r.get("reference_language") in {lang, MULTILINGUAL, UNKNOWN}] or list(references)
    ref = _choose(pool, ["round_robin_physical_video", lang, voice_key])
    return ref, _pool_name(ref), f"round_robin_physical_video_language_{lang}_compatible"


def label_visual_gender(client: Any, frames: Sequence[str], context: dict[str, Any],
                        max_tokens: int = 180) -> dict[str, Any]:
    """Ask a VLM (OpenAI-compatible `omnistream.llm.Client`) for the visible speaker's gender bucket."""
    from omnistream.llm import extract_json

    text = "\n".join(["Label the visually perceived gender bucket for this video.",
                      f"physical_video_key: {context.get('video_key')}", f"source: {context.get('source')}",
                      f"video_path: {context.get('video_path')}",
                      f"example_candidate_ids: {list(context.get('example_ids') or [])[:5]}",
                      f"row_count: {context.get('row_count')}",
                      "The attached frames are chronological samples from QA injection times."])
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path in frames:
        with open(path, "rb") as handle:
            data = base64.b64encode(handle.read()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    raw = client.chat([{"role": "system", "content": VISUAL_GENDER_SYSTEM}, {"role": "user", "content": content}],
                      temperature=0.0, max_tokens=max_tokens)
    payload = extract_json(raw)
    payload = payload if isinstance(payload, dict) else {}
    try:
        confidence = max(0.0, min(1.0, float(payload.get("confidence"))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {"visual_gender": normalize_gender(payload.get("visual_gender")), "confidence": confidence,
            "reason": str(payload.get("reason") or "")[:1000], "raw": raw[:4000]}


def balanced_shards(rows: Sequence[dict[str, Any]], num_shards: int, key: str = "voice_key") -> list[list[dict]]:
    """Greedy shards that keep every row of one `key` (one voice) together, largest groups first."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key)), []).append(row)
    loads, out = [0] * max(1, num_shards), [[] for _ in range(max(1, num_shards))]
    for _, members in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        shard = min(range(len(loads)), key=lambda i: (loads[i], i))
        loads[shard] += len(members)
        out[shard].extend(members)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Synthesis and transcription
# ----------------------------------------------------------------------------------------------------------------

class Synthesizer:
    """Qwen3-TTS-12Hz-1.7B-Base voice cloning (x-vector prompt of the reference recording).

    Example:
        tts = Synthesizer("/models/Qwen3-TTS-12Hz-1.7B-Base", device="cuda:0")
        reports = tts.synthesize([{"text": "Where did I put the lid?", "language": "english",
                                   "voice_wav": "bank/ref_001.wav", "wav": "out/q1.wav"}], batch_size=16)
    """

    def __init__(self, model_path: str, device: str = "cuda:0") -> None:
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel

        # Mixed cuDNN builds can fail in the reference encoder's conv1d; plain CUDA kernels are used instead.
        torch.backends.cudnn.enabled = False
        self.sf = sf
        self.model = Qwen3TTSModel.from_pretrained(model_path, device_map=device, dtype=torch.bfloat16)
        self._prompts: dict[str, Any] = {}

    def _prompt(self, voice_wav: str) -> Any:
        if voice_wav not in self._prompts:
            wav, sr = self.sf.read(voice_wav)
            self._prompts[voice_wav] = self.model.create_voice_clone_prompt(ref_audio=(wav, sr),
                                                                             x_vector_only_mode=True)[0]
        return self._prompts[voice_wav]

    def _write(self, path: str, wav: Any, sr: int) -> tuple[float, float]:
        import numpy as np

        wav = np.asarray(wav)
        if not wav.size or not np.isfinite(wav).all():
            raise ValueError("generated waveform is empty or contains non-finite samples")
        peak = float(np.max(np.abs(wav)))
        scale = 0.98 / peak if peak > 0.98 else 1.0  # keep below the WAV clipping boundary
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}.wav"
        self.sf.write(tmp, wav * scale, sr)
        os.replace(tmp, path)
        return len(wav) / float(sr), scale

    def _batch(self, batch: list[tuple[dict[str, Any], Any]], max_new_tokens: int) -> list[dict[str, Any]]:
        outs, sr = self.model.generate_voice_clone(text=[r["text"] for r, _ in batch],
                                                   language=[r.get("language") or "english" for r, _ in batch],
                                                   voice_clone_prompt=[p for _, p in batch],
                                                   max_new_tokens=max_new_tokens)
        if len(outs) != len(batch):
            raise RuntimeError(f"Qwen3-TTS returned {len(outs)} waveforms for {len(batch)} texts")
        reports = []
        for (row, _), wav in zip(batch, outs):
            duration, scale = self._write(row["wav"], wav, sr)
            reports.append({"wav": row["wav"], "status": "ok", "duration_s": round(duration, 3), "peak_scale": scale})
        return reports

    def synthesize(self, rows: Sequence[dict[str, Any]], batch_size: int = 16,
                   max_new_tokens: int = 300) -> list[dict[str, Any]]:
        """Write each row's `wav` from `text` in the voice of `voice_wav`; a failed batch is retried row by row."""
        reports: list[dict[str, Any]] = []
        for offset in range(0, len(rows), batch_size):
            prepared = []
            for row in rows[offset:offset + batch_size]:
                try:
                    prepared.append((row, self._prompt(row["voice_wav"])))
                except Exception as error:  # noqa: BLE001 - unreadable reference: report and continue
                    reports.append({"wav": row["wav"], "status": "failed", "error": repr(error)})
            if not prepared:
                continue
            try:
                reports += self._batch(prepared, max_new_tokens)
                continue
            except Exception:  # noqa: BLE001 - retry the batch one row at a time
                pass
            for item in prepared:
                try:
                    reports += self._batch([item], max_new_tokens)
                except Exception as error:  # noqa: BLE001
                    reports.append({"wav": item[0]["wav"], "status": "failed", "error": repr(error)})
        return reports


class Transcriber:
    """Speech recognition with the Qwen3-Omni thinker (greedy), used for the transcription check.

    Example:
        asr = Transcriber("/models/Qwen3-Omni-30B-A3B-Instruct")
        texts = asr.transcribe(["out/q1.wav"])
    """

    def __init__(self, model_path: str) -> None:
        import torch
        from transformers import Qwen3OmniMoeProcessor
        from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker

        self.torch = torch
        self.proc = Qwen3OmniMoeProcessor.from_pretrained(model_path)
        self.proc.tokenizer.padding_side = "left"
        self.eos = [self.proc.tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        Thinker._no_split_modules = ["Qwen3OmniMoeThinkerTextDecoderLayer", "Qwen3OmniMoeAudioEncoderLayer",
                                     "Qwen3OmniMoeVisionBlock", "Qwen3OmniMoeAudioEncoder",
                                     "Qwen3OmniMoeVisionEncoder"]
        self.model = Thinker.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto",
                                             attn_implementation="sdpa").eval()
        self.prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio", "audio": "x"}, {"type": "text", "text": ASR_PROMPT}]}],
            add_generation_prompt=True, tokenize=False)

    def transcribe(self, wavs: Sequence[str], batch_size: int = 32, max_new_tokens: int = 96) -> list[str]:
        import librosa

        texts: list[str] = []
        for offset in range(0, len(wavs), batch_size):
            audios = [librosa.load(w, sr=16000)[0] for w in wavs[offset:offset + batch_size]]
            inputs = self.proc(text=[self.prompt] * len(audios), audio=audios, return_tensors="pt", padding=True)
            inputs = inputs.to(self.model.device).to(self.torch.bfloat16)
            with self.torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                          eos_token_id=self.eos, pad_token_id=self.proc.tokenizer.pad_token_id)
            texts += [t.strip() for t in self.proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                                                skip_special_tokens=True)]
        return texts


# ----------------------------------------------------------------------------------------------------------------
# Text checks
# ----------------------------------------------------------------------------------------------------------------

def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text or ""))


# WER normalization: contractions, digits and compounds are folded ("where's" = "where is", "2" = "two",
# "hairdryer" = "hair dryer") and fillers dropped, so only real TTS errors (dropped, repeated or wrong words) count.
_CONTRACTIONS = [(r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"), (r"'m\b", " am"),
                 (r"'d\b", " would")]
_IS_HOSTS = {"where", "what", "who", "how", "that", "it", "there", "here", "he", "she", "which", "when", "why", "this",
             "everything", "something", "nothing"}
_NUMBERS = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
                                            "twenty".split())}
_FILLERS = {"um", "uh", "hmm", "hm", "mm", "mmm", "uhm", "erm", "oh", "ah", "so", "okay", "ok", "hey", "wait", "well"}


def _norm_words(text: str) -> list[str]:
    s = (text or "").lower().replace("’", "'").replace("-", " ")
    s = s.replace("can't", "can not").replace("won't", "will not")
    for pattern, repl in _CONTRACTIONS:
        s = re.sub(pattern, repl, s)
    s = re.sub(r"\b(\w+)'s\b", lambda m: m.group(1) + (" is" if m.group(1) in _IS_HOSTS else ""), s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return [_NUMBERS.get(w, w) for w in s.split() if w not in _FILLERS]


def _merge_compounds(a: list[str], b: list[str]) -> list[str]:
    vocab, out, i = set(b), [], 0
    while i < len(a):
        if i + 1 < len(a) and a[i] + a[i + 1] in vocab:
            out.append(a[i] + a[i + 1])
            i += 2
        else:
            out.append(a[i])
            i += 1
    return out


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate of `hypothesis` against `reference` after the normalization above."""
    r, h = _norm_words(reference), _norm_words(hypothesis)
    r, h = _merge_compounds(r, h), _merge_compounds(h, r)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))
