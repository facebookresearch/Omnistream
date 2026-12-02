#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training file: the full OmniStream-Instruct collection plus targets -> one backbone's training file.

Every backbone trains on the whole collection; only the targets (`sft/targets.py`) and the row
format differ per backbone. This module

1. turns every kept turn of every kept conversation into a training example (`build_examples`) and picks its target
   rule from how the conversation was built: `qa` = the turn on its own per-question clip (single-turn rows and the
   chronological streaming-QA conversations, whose turns are trained as single-turn rows), `dialogue` = a multi-turn
   video turn after the earlier turns as verified history (only the final answer is supervised), `audio` = an
   audio-only turn after its history;
2. keeps every example that has a target (targets.py drops only benchmark leaks and, for Gemma-4, clips without a
   soundtrack) and applies one seeded shuffle (`assemble`); a row whose media cannot be produced is skipped and
   counted;
3. renders each row in the backbone's input format (`render`, `training_row`). `targets.py` renders the generation
   prompt with the same function, so the model answers exactly the input it is trained on.

Row formats (`FORMATS`, the trainers' input conventions; all rows are ms-swift style `messages` + `videos`/`audios`):

* Qwen3-Omni (ms-swift, `use_audio_in_video`): the clip's own soundtrack carries the spoken question; multi-turn
  rows interleave one clip segment per user turn (the streaming input format); history answers carry `"loss": false`
  (swift's default loss scale would train them); audio-only rows put a 2 s blank clip on the first user turn so the
  vision tower runs on every row (ZeRO-3 rank symmetry).
* Gemma-4 (ms-swift): no audio-in-video path, so each clip's soundtrack is handed over as explicit <= 30 s `audios`
  blocks after its `<video>` (the cut the evaluation makes); one video per row, so multi-turn rows use the causal
  prefix clip; audio-only rows as for Qwen.
* Nemotron (HF + PEFT trainer): reads `videos[0]` with native audio in video and trains the final assistant turn
  only; multi-turn rows use the causal prefix clip with empty later user turns (their questions are spoken in that
  clip); audio-only rows have no video.

Collection records (`omnistream_instruct.jsonl`, one conversation per line, written by data_gen/export.py). Fields read
here; source-specific extras may also sit under `meta`, relative media paths are resolved against `data.media_root`:

    conv_id                        unique id
    kind                           single | multi | audio_only
    dataset (or source)            adapter name (data_gen/sources), e.g. ego4d, ami, perception_test, audio_only
    view, task_family              reported per row (task_family is also a turn field)
    system                         system prompt (default: the streaming prompt for video rows, none for audio-only)
    perspective                    multi-turn video: first | observer (selects the hint's perspective sentence)
    type (or skill)                audio-only conversation type: retention, voice_repair, implicit_memory, ...
    spec, ambient, answer_key, must_account_for, requirements, category    audio-only judge context
    keep                           export keep flag (false -> skipped)
    meta.builder                   chronological = a streaming-QA conversation whose turns are trained as
                                   single-turn rows on their own clips (rule qa, see `rule_for`)
    turns[k].question              transcript of the user turn (judge, hints, style checks); empty = proactive turn
    turns[k].answer                verified reference answer
    turns[k].typed                 true when the question is typed text instead of spoken inside the media
    turns[k].window_video          single-turn input clip ending right after the spoken question (fallback: video)
    turns[k].segment_video         multi-turn interleaved clip since the previous turn (fallback: video)
    turns[k].prefix_video          multi-turn causal prefix through turn k (optional; else the segments are joined)
    turns[k].audio                 audio-only: the user turn's speech (fallback: tts_wav)
    turns[k].facts                 multi-turn video: verified stream facts up to the question (judge context)
    turns[k].polarity              yes | no for yes/no questions (recorded on the example)
    turns[k].skill, task_family, keep, checks, current_text, final_intent

Recipe (`mixture:` section, shared by every backbone; see configs/sft/recipe.yaml):

    mixture:
      seed: 20261030        # the one shuffle of the training rows

Usage:
    python -m sft.mixture --config configs/sft/vsft_qwen3_omni.yaml [--limit N] [--dry_run] [--allow_missing]

Writes ${OMNISTREAM_WORKSPACE}/training/<recipe>/<backbone>/train.jsonl (the trainer input; `data.train_file`
overrides the path), train.provenance.jsonl (line-aligned example ids and target sources) and mixture.report.json.
The build is deterministic; derived media (explicit audio blocks, prefix clips, the blank clip) are cached under
${OMNISTREAM_WORKSPACE}/training/media_cache, so a rerun resumes where it stopped.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Iterable

from omnistream import config as config_lib
from omnistream import io, paths

SILENT = "<no need to response>"
# System prompt of the spoken single-turn rows (streaming-QA clip builder; also used when a record has none).
STREAMING_SYSTEM_PROMPT = (
    "You are a proactive real-time assistant watching and listening to a video stream. At each "
    "moment decide whether to speak. Answer the user's spoken question when there is one."
)
RULES = ("qa", "dialogue", "audio")

FORMATS: dict[str, dict[str, Any]] = {
    "qwen3_omni": {"audio": "in_video", "dialogue_video": "interleaved", "history_loss_false": True,
                   "audio_only_video": "blank"},
    "gemma4": {"audio": "explicit", "dialogue_video": "prefix", "history_loss_false": True,
               "audio_only_video": "blank"},
    "nemotron": {"audio": "in_video", "dialogue_video": "prefix", "history_loss_false": False,
                 "audio_only_video": "none"},
}
FORMAT_KEYS = {"audio", "dialogue_video", "history_loss_false", "audio_only_video", "blank_video"}
# Gemma-4's audio processor keeps only the first 30 s of one audio input, so a clip's track is cut into <= 30 s
# blocks (the spoken question sits at the end of the clip); the evaluation cuts the same way.
AUDIO_BLOCK_S = 30.0

DATA_KEYS = {"collection", "media_root", "train_file"}
MIXTURE_KEYS = {"seed"}
# `targets:` keys that do not change any target (left out of the example fingerprints).
TARGET_RUNTIME_KEYS = {"workers"}


class MediaError(RuntimeError):
    """A derived media file (audio blocks, prefix clip, blank clip) could not be produced."""


class NoAudioTrack(MediaError):
    """A clip without a soundtrack in the explicit-audio format (its spoken question cannot be heard)."""


"""
Config and paths
"""


def check_keys(section: dict[str, Any] | None, allowed: Iterable[str], where: str) -> None:
    """Unknown keys are an error (catches typos in recipe configs)."""
    unknown = set(section or {}) - set(allowed)
    if unknown:
        raise ValueError(f"unknown keys in {where}: {', '.join(sorted(unknown))}")


def out_dir(cfg: dict[str, Any], backbone: str | None = None) -> Path:
    """Targets and training files of one (recipe, backbone): ${OMNISTREAM_WORKSPACE}/training/<recipe>/<backbone>."""
    return paths.workspace() / "training" / str(cfg.get("recipe") or "vsft") / str(backbone or cfg["backbone"])


def train_file(cfg: dict[str, Any]) -> Path:
    data = cfg.get("data") or {}
    return Path(data["train_file"]) if data.get("train_file") else out_dir(cfg) / "train.jsonl"


def collection_path(cfg: dict[str, Any]) -> Path:
    data = cfg.get("data") or {}
    if data.get("collection"):
        return Path(data["collection"])
    return paths.workspace() / "data" / "export" / "omnistream_instruct.jsonl"


def media_root(cfg: dict[str, Any]) -> Path:
    data = cfg.get("data") or {}
    return Path(data.get("media_root") or paths.workspace())


def backbone_format(cfg: dict[str, Any]) -> dict[str, Any]:
    """Row format of the config's backbone (`FORMATS`), with optional `format:` overrides."""
    backbone = cfg["backbone"]
    if backbone not in FORMATS and not cfg.get("format"):
        raise ValueError(f"no row format for backbone {backbone!r}; set `format:` ({', '.join(sorted(FORMAT_KEYS))})")
    fmt = {**FORMATS.get(backbone, {}), **(cfg.get("format") or {})}
    check_keys(fmt, FORMAT_KEYS, "format")
    for key, allowed in (("audio", {"in_video", "explicit"}), ("dialogue_video", {"interleaved", "prefix"}),
                         ("audio_only_video", {"blank", "none"})):
        if fmt.get(key) not in allowed:
            raise ValueError(f"format.{key} must be one of {sorted(allowed)}, got {fmt.get(key)!r}")
    return fmt


"""
Collection records -> training examples
"""


def field(obj: dict[str, Any], key: str, default: Any = None) -> Any:
    """`obj[key]`, else `obj["meta"][key]` (source-specific fields may sit under `meta`)."""
    if obj.get(key) is not None:
        return obj[key]
    return (obj.get("meta") or {}).get(key, default)


def conv_dataset(conv: dict[str, Any]) -> str:
    return str(conv.get("dataset") or conv.get("source") or field(conv, "dataset") or "")


def turn_skill(conv: dict[str, Any], turn: dict[str, Any]) -> str:
    return str(turn.get("skill") or field(conv, "type") or field(conv, "skill") or "")


def turn_question(turn: dict[str, Any]) -> str:
    return str(turn.get("question") or turn.get("user") or "").strip()


def turn_reference(turn: dict[str, Any]) -> str | None:
    ref = turn.get("answer") if turn.get("answer") is not None else turn.get("assistant")
    return None if ref is None else str(ref).strip()


def _facts_text(turn: dict[str, Any]) -> str | None:
    facts = turn.get("facts") or turn.get("evidence_text")
    if facts is None and isinstance(turn.get("evidence"), str):
        facts = turn["evidence"]
    if isinstance(facts, (list, tuple)):
        facts = "\n".join(str(f) for f in facts)
    return facts or None


def make_example(conv: dict[str, Any], k: int, component: str, rule: str) -> tuple[dict[str, Any] | None, str]:
    """One training example (turn `k` of `conv` under `rule`), or (None, why it cannot be built)."""
    turns = conv["turns"]
    turn = turns[k]
    reference = turn_reference(turn)
    if not reference:
        return None, "no_reference"
    system = conv.get("system")
    if not isinstance(system, str):
        system = "" if rule == "audio" else STREAMING_SYSTEM_PROMPT
    ex: dict[str, Any] = {
        "example_id": f"{conv['conv_id']}:{k}", "conv_id": conv["conv_id"], "turn": k, "component": component,
        "rule": rule, "dataset": conv_dataset(conv), "view": conv.get("view"),
        "task_family": turn.get("task_family") or conv.get("task_family"), "skill": turn_skill(conv, turn),
        "system": system, "question": turn_question(turn), "reference": reference,
    }

    def typed(t: dict[str, Any]) -> str:
        return turn_question(t) if t.get("typed") else ""

    if rule == "qa":
        video = turn.get("window_video") or turn.get("video") or (conv.get("video") if len(turns) == 1 else None)
        if not video:
            return None, "no_media"
        ex.update(users=[{"video": video, "text": typed(turn)}], history=[], questions=[])
        return ex, ""
    earlier = turns[:k]
    ex["history"] = [turn_reference(t) or "" for t in earlier]
    ex["questions"] = [turn_question(t) for t in earlier]
    if rule == "dialogue":
        segments = [t.get("segment_video") or t.get("video") for t in turns[:k + 1]]
        prefix = turn.get("prefix_video")
        if not prefix and not all(segments):
            return None, "no_media"
        ex.update(users=[{"video": seg, "text": typed(t)} for seg, t in zip(segments, turns[:k + 1])],
                  prefix_video=prefix, facts=_facts_text(turn), perspective=field(conv, "perspective"),
                  polarity=str(turn.get("polarity") or "").lower() or None)
        return ex, ""
    speech = [t.get("audio") or t.get("tts_wav") for t in turns[:k + 1]]
    if not all(speech):
        return None, "no_media"
    ex["users"] = [{"audio": wav, "text": ""} for wav in speech]
    ex["audio"] = {
        "type": str(field(conv, "type") or field(conv, "skill") or turn.get("skill") or ""),
        "category": field(conv, "category"), "spec": field(conv, "spec") or {}, "ambient": field(conv, "ambient"),
        "answer_key": field(conv, "answer_key"), "must_account_for": field(conv, "must_account_for"),
        "requirements": field(conv, "requirements"), "n_user_turns": len(turns),
        "checks": list(field(turn, "checks") or []), "current_text": field(turn, "current_text"),
        "final_intent": field(turn, "final_intent"),
    }
    return ex, ""


def rule_for(conv: dict[str, Any]) -> str:
    """Target rule of a conversation: audio-only -> audio; single-turn and chronological streaming-QA conversations ->
    qa (every turn is a single-turn row on its own clip); other multi-turn conversations -> dialogue."""
    kind = conv.get("kind") or "single"
    if kind == "audio_only":
        return "audio"
    if kind == "single" or (conv.get("meta") or {}).get("builder") == "chronological":
        return "qa"
    return "dialogue"


def build_examples(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """One training example per kept turn of every kept conversation, in collection order, plus skip counts."""
    out: list[dict[str, Any]] = []
    skipped: collections.Counter = collections.Counter()
    seen: set[str] = set()
    for conv in rows:
        if conv.get("keep") is False:
            skipped["conversation_not_kept"] += 1
            continue
        rule = rule_for(conv)
        for k, turn in enumerate(conv.get("turns") or []):
            if turn.get("keep") is False:
                skipped[f"{rule}:turn_not_kept"] += 1
                continue
            ex, why = make_example(conv, k, rule, rule)
            if ex is None:
                skipped[f"{rule}:{why}"] += 1
                continue
            if ex["example_id"] in seen:
                raise ValueError(f"duplicate example id {ex['example_id']} (conv_id must be unique)")
            seen.add(ex["example_id"])
            out.append(ex)
    return out, dict(skipped)


def fingerprint(example: dict[str, Any], targets_cfg: dict[str, Any] | None) -> str:
    """Hash of everything a target depends on: the example content and the `targets:` settings."""
    core = {k: v for k, v in example.items() if k != "component"}
    params = {k: v for k, v in (targets_cfg or {}).items() if k not in TARGET_RUNTIME_KEYS}
    blob = json.dumps([core, params], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Records of a jsonl file; a line cut by a killed writer is skipped."""
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def load_targets(directory: str | Path, examples: list[dict[str, Any]],
                 targets_cfg: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """{example_id: target record} from every `targets*.jsonl` in `directory` whose fingerprint is current."""
    want = {ex["example_id"]: fingerprint(ex, targets_cfg) for ex in examples}
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(directory).glob("targets*.jsonl")):
        for rec in read_records(path):
            eid = rec.get("example_id")
            if eid in want and rec.get("fingerprint") == want[eid]:
                out[eid] = rec
    return out


def assemble(examples: list[dict[str, Any]], targets: dict[str, dict[str, Any]], mixture: dict[str, Any], *,
             allow_missing: bool = False,
             render_ok: Callable[[tuple[dict, dict]], bool] | None = None) -> tuple[list[tuple[dict, dict]], dict]:
    """Every (example, target record) pair that has a target, in one seeded shuffle; returns the rows and a report.

    `render_ok` (optional) renders a row and says whether its media could be produced (a failing row is skipped).
    """
    seed = mixture.get("seed", 0)
    missing = sum(ex["example_id"] not in targets for ex in examples)
    if missing and not allow_missing:
        raise SystemExit(f"{missing} examples have no target yet: run sft/targets.py with the same config first "
                         "(or pass --allow_missing)")
    order = [(ex, targets[ex["example_id"]]) for ex in examples if targets.get(ex["example_id"], {}).get("target")]
    random.Random(seed).shuffle(order)
    picked, render_failed = [], 0
    for item in order:
        if render_ok is not None and not render_ok(item):
            render_failed += 1
            continue
        picked.append(item)
    report: dict[str, Any] = {"seed": seed, "rows": len(picked), "missing_targets": missing,
                              "render_failed": render_failed, "rules": {}}
    for rule in RULES:
        exs = [ex for ex in examples if ex["rule"] == rule]
        if not exs:
            continue
        rows = [(ex, rec) for ex, rec in picked if ex["rule"] == rule]
        drops = collections.Counter(targets[ex["example_id"]].get("drop") for ex in exs
                                    if ex["example_id"] in targets and not targets[ex["example_id"]].get("target"))
        report["rules"][rule] = {
            "examples": len(exs), "rows": len(rows), "dropped": dict(drops),
            "target_sources": dict(collections.Counter(rec.get("target_source") for _, rec in rows)),
            "datasets": dict(collections.Counter(ex["dataset"] for ex, _ in rows))}
    return picked, report


"""
Backbone row formats
"""


class Media:
    """Media the row formats derive from collection clips, cached under the workspace (ffmpeg via omnistream.media).

    Example:
        media = Media(root=media_root(cfg))
        media.audio_blocks("/abs/clip.mp4")   # ["<cache>/clip__ab12__seg00.wav", ...] (Gemma-4 explicit audio)
        media.prefix(["/abs/seg0.mp4", "/abs/seg1.mp4"])   # one causal prefix clip (Gemma-4, Nemotron)
        media.blank()   # 2 s black clip with a silent track (audio-only rows of Qwen3-Omni and Gemma-4)
    """

    def __init__(self, root: str | Path | None = None, cache_dir: str | Path | None = None,
                 blank_video: str | None = None, block_s: float = AUDIO_BLOCK_S) -> None:
        self.root = Path(root) if root else None
        self._cache = Path(cache_dir) if cache_dir else None
        self.blank_video = blank_video
        self.block_s = block_s

    @property
    def cache(self) -> Path:
        return self._cache or paths.workspace() / "training" / "media_cache"

    def path(self, p: str) -> str:
        """Absolute path of a collection media reference (relative paths resolve against the media root)."""
        p = str(p)
        if p.startswith("file://"):
            p = p[len("file://"):]
        if os.path.isabs(p) or self.root is None:
            return p
        return str(self.root / p)

    @staticmethod
    def _ffmpeg(args: list[str], out: Path, min_bytes: int = 1) -> bool:
        """Run ffmpeg into a private temp file and move it to `out` (cached: an existing `out` is kept)."""
        from omnistream import media as media_lib  # stdlib only; imported here so this module loads without it

        if out.exists() and out.stat().st_size >= min_bytes:
            return True
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f"{out.stem}.tmp{os.getpid()}_{threading.get_ident()}{out.suffix}")
        subprocess.run([media_lib.ffmpeg(), "-y", "-loglevel", "error", *args, str(tmp)], capture_output=True,
                       check=False)
        if tmp.exists() and tmp.stat().st_size >= min_bytes:
            os.replace(tmp, out)
            return True
        if tmp.exists():
            tmp.unlink()
        return False

    @staticmethod
    def _stem(path: str) -> str:
        """Collision-resistant cache stem of one source file (path, size, mtime)."""
        real = os.path.realpath(path)
        try:
            st = os.stat(real)
            identity = f"{real}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            identity = real
        return f"{Path(path).stem}__{hashlib.sha256(identity.encode()).hexdigest()[:12]}"

    @staticmethod
    def _duration(wav: str) -> float:
        try:
            with wave.open(wav) as handle:
                return handle.getnframes() / float(handle.getframerate())
        except Exception:  # noqa: BLE001 - unreadable wav counts as empty
            return 0.0

    def audio_blocks(self, clip: str) -> list[str]:
        """The clip's soundtrack as mono 16 kHz wav blocks of <= `block_s` seconds ([] for a silent clip)."""
        from omnistream import media as media_lib

        cache = self.cache / "explicit_audio"
        stem = self._stem(clip)
        wav = cache / f"{stem}.wav"
        if not (wav.exists() and wav.stat().st_size > 0):
            info = media_lib.probe(clip)
            if info.get("ok") and not info.get("has_audio"):
                return []
            if not self._ffmpeg(["-i", clip, "-ac", "1", "-ar", "16000", "-vn"], wav):
                if info.get("ok"):
                    raise MediaError(f"could not extract the audio track of {clip}")
                return []
        duration = self._duration(str(wav))
        if duration <= 0:
            return []
        if duration <= self.block_s + 0.5:
            return [str(wav)]
        blocks = []
        for i in range(math.ceil(duration / self.block_s)):
            seg = cache / f"{stem}__seg{i:02d}.wav"
            if self._ffmpeg(["-ss", f"{i * self.block_s:.3f}", "-t", f"{self.block_s:.3f}", "-i", str(wav), "-ac", "1",
                             "-ar", "16000"], seg, min_bytes=1001):
                blocks.append(str(seg))
        return blocks or [str(wav)]

    def prefix(self, segments: list[str]) -> str:
        """One clip from the start of the conversation through the last segment (the segments joined in order)."""
        if len(segments) == 1:
            return segments[0]
        out = self.cache / "prefix" / f"{hashlib.sha256('|'.join(segments).encode()).hexdigest()[:20]}.mp4"
        if not (out.exists() and out.stat().st_size > 0):
            out.parent.mkdir(parents=True, exist_ok=True)
            listing = out.with_name(f"{out.stem}.{os.getpid()}_{threading.get_ident()}.txt")
            listing.write_text("".join(f"file '{s}'\n" for s in segments))
            ok = self._ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy"], out)
            listing.unlink()
            if not ok:
                raise MediaError(f"could not join {len(segments)} segments into {out}")
        return str(out)

    def blank(self) -> str:
        """2 s black 320x240 2 fps clip with a silent 16 kHz track."""
        if self.blank_video:
            return self.blank_video
        out = self.cache / "blank_2s.mp4"
        args = ["-f", "lavfi", "-i", "color=c=black:s=320x240:r=2:d=2", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-t", "2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-ar", "16000", "-ac", "1", "-b:a", "64k"]
        if not self._ffmpeg(args, out):
            raise MediaError(f"could not write {out}")
        return str(out)


def render(ex: dict[str, Any], fmt: dict[str, Any], media: Media, training: bool = False) -> dict[str, Any]:
    """Backbone input of one example without its target: `messages` (+ `videos` / `audios`).

    The audio-only blank clip is a training-row device only; generation sees the audio turns alone.
    """
    users = [dict(u) for u in ex["users"]]
    if ex["rule"] == "dialogue" and fmt["dialogue_video"] == "prefix":
        prefix = media.path(ex["prefix_video"]) if ex.get("prefix_video") else media.prefix(
            [media.path(u["video"]) for u in users])
        users = [dict(u, video=prefix if j == 0 else None) for j, u in enumerate(users)]
    else:
        if ex["rule"] == "dialogue" and not all(u.get("video") for u in users):
            raise MediaError(f"{ex['example_id']}: interleaved rows need every segment clip")
        users = [dict(u, video=media.path(u["video"]) if u.get("video") else None) for u in users]
    if ex["rule"] == "audio" and training and fmt["audio_only_video"] == "blank":
        users[0] = dict(users[0], video=media.blank(), blank=True)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": ex["system"]}] if ex.get("system") else []
    videos: list[str] = []
    audios: list[str] = []
    for j, user in enumerate(users):
        tags = ""
        if user.get("video"):
            tags += "<video>"
            videos.append(user["video"])
            if fmt["audio"] == "explicit" and not user.get("blank"):
                blocks = media.audio_blocks(user["video"])
                if not blocks:
                    raise NoAudioTrack(f"no audio track in {user['video']} (the explicit-audio format needs one)")
                tags += "<audio>" * len(blocks)
                audios.extend(blocks)
        if user.get("audio"):
            tags += "<audio>"
            audios.append(media.path(user["audio"]))
        msgs.append({"role": "user", "content": tags + (user.get("text") or "")})
        if j < len(users) - 1:
            hist: dict[str, Any] = {"role": "assistant", "content": ex["history"][j]}
            if fmt["history_loss_false"]:
                hist["loss"] = False
            msgs.append(hist)
    row: dict[str, Any] = {"messages": msgs}
    if videos:
        row["videos"] = videos
    if audios:
        row["audios"] = audios
    return row


def training_row(ex: dict[str, Any], target: str, fmt: dict[str, Any], media: Media) -> dict[str, Any]:
    """The trainer row: the rendered input plus the target as the final (supervised) assistant turn."""
    row = render(ex, fmt, media, training=True)
    row["messages"].append({"role": "assistant", "content": target})
    return row


_TAG = re.compile(r"(<video>|<audio>)")


def _url(path: str) -> str:
    return path if re.match(r"^[a-z]+://", path) else "file://" + os.path.abspath(path)


def openai_messages(row: dict[str, Any], system_suffix: str = "") -> list[dict[str, Any]]:
    """OpenAI chat messages (vLLM `video_url` / `audio_url` parts) for a rendered row.

    `system_suffix` is appended to the system prompt (the hidden reference note of a hinted regeneration).
    """
    videos, audios = list(row.get("videos") or []), list(row.get("audios") or [])
    out: list[dict[str, Any]] = []
    for msg in row["messages"]:
        if msg["role"] != "user":
            out.append({"role": msg["role"], "content": msg["content"]})
            continue
        parts: list[dict[str, Any]] = []
        for piece in _TAG.split(msg["content"]):
            if piece == "<video>":
                parts.append({"type": "video_url", "video_url": {"url": _url(videos.pop(0))}})
            elif piece == "<audio>":
                parts.append({"type": "audio_url", "audio_url": {"url": _url(audios.pop(0))}})
            elif piece:
                parts.append({"type": "text", "text": piece})
        out.append({"role": "user", "content": parts or ""})
    if system_suffix:
        if out and out[0]["role"] == "system":
            out[0] = {"role": "system", "content": out[0]["content"] + system_suffix}
        else:
            out.insert(0, {"role": "system", "content": system_suffix})
    return out


"""
Build
"""


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(cfg: dict[str, Any], *, limit: int = 0, dry_run: bool = False, allow_missing: bool = False,
          media: Media | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write the backbone's training file for `cfg`; returns the report."""
    mix = cfg.get("mixture") or {}
    check_keys(mix, MIXTURE_KEYS, "mixture")
    check_keys(cfg.get("data"), DATA_KEYS, "data")
    fmt = backbone_format(cfg)
    targets_cfg = cfg.get("targets") or {}
    rows = list(io.read_jsonl(collection_path(cfg)))
    examples, skipped = build_examples(rows)
    targets = load_targets(out_dir(cfg), examples, targets_cfg)
    media = media or Media(root=media_root(cfg), blank_video=fmt.get("blank_video"))
    rendered: dict[str, dict[str, Any]] = {}

    def render_ok(item: tuple[dict, dict]) -> bool:
        ex, rec = item
        try:
            rendered[ex["example_id"]] = training_row(ex, rec["target"], fmt, media)
            return True
        except (MediaError, OSError) as exc:
            log(f"[mixture] skip {ex['example_id']}: {exc}")
            return False

    lazy = dry_run or limit > 0
    picked, report = assemble(examples, targets, mix, allow_missing=allow_missing,
                              render_ok=None if lazy else render_ok)
    if limit:
        picked = picked[:limit]
    report.update(backbone=cfg["backbone"], recipe=cfg.get("recipe"), collection=str(collection_path(cfg)),
                  conversations=len(rows), examples=len(examples), skipped=skipped, format=fmt)
    if dry_run:
        log(json.dumps(report, indent=1, ensure_ascii=False))
        return report
    if lazy:
        picked = [item for item in picked if render_ok(item)]
    out_rows = [rendered[ex["example_id"]] for ex, _ in picked]
    provenance = [{"example_id": ex["example_id"], "conv_id": ex["conv_id"], "turn": ex["turn"],
                   "rule": ex["rule"], "dataset": ex["dataset"], "task_family": ex["task_family"],
                   "target_source": rec.get("target_source")} for ex, rec in picked]
    path = train_file(cfg)
    io.write_jsonl(path, out_rows)
    io.write_jsonl(path.with_name(path.stem + ".provenance.jsonl"), provenance)
    missing = sum(not os.path.isfile(p) for row in out_rows for p in row.get("videos", []) + row.get("audios", []))
    report.update(rows=len(out_rows), train_file=str(path), md5=_md5(path), missing_media_files=missing)
    if missing:
        log(f"[mixture] warning: {missing} media files referenced by {path} do not exist")
    report_path = path.with_name("mixture.report.json")
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, report_path)
    log(f"[mixture] {cfg['backbone']}: {len(out_rows)} rows -> {path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="configs/sft/{sft,vsft}/<backbone>.yaml")
    parser.add_argument("--limit", type=int, default=0, help="write only the first N rows (smoke test)")
    parser.add_argument("--dry_run", action="store_true", help="print the row counts; write nothing")
    parser.add_argument("--allow_missing", action="store_true",
                        help="build from the targets finished so far (default: every example needs a target)")
    args = parser.parse_args(argv)
    cfg = config_lib.load(args.config)
    build(cfg, limit=args.limit, dry_run=args.dry_run, allow_missing=args.allow_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
