# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset adapters for the released OmniStream-Instruct collection (paper step 1 inputs).

One module per dataset. Every adapter module defines

    DATASET          key under `sources:` in the data config (also the prefix of every source_id)
    VIEWS            camera views it provides (ego | exo | third_person | audio_only)
    SOURCE_DEFAULTS  allowed keys of `sources.<DATASET>` with their defaults (unknown keys are an error)
    QA_DEFAULTS      allowed keys of `step2.<DATASET>` with their defaults (only adapters with own generators)
    sources(ctx) -> list[Source]           index of source recordings (training split only)
    native_events(ctx, src) -> list[Event] native timestamped annotations (keysteps, narrations, speaker turns, ...)
    rule_sets(ctx) -> list[RuleSet]        annotation rules feeding the step-2 streaming-QA pool (optional)
    generate_qa(ctx) -> list[QA]           step-2 generators that need this dataset's annotation structure (optional)

`sources()` and `native_events()` are used by `data_gen/step1_annotation.py`; `rule_sets()` and `generate_qa()` by
`data_gen/step2_qa.py`.
Records follow `omnistream/schema.py`; `make_source`, `make_event` and `make_qa` build them so every adapter writes
the same fields. Times are absolute seconds on the source recording's timeline.

Usage:
    from data_gen import sources
    ctx = sources.Context(cfg, "hd_epic", work_dir)
    rows = sources.adapter("hd_epic").sources(ctx)
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

from omnistream import paths, schema

# Datasets in the released collection (the paper's source table). Order = step-1 indexing order.
ADAPTERS = (
    "captaincook4d",
    "ego4d",
    "egoexo4d",
    "hd_epic",
    "holoassist",
    "paralinguistic",
    "perception_test",
    "ami",
    "audio_only",
)

# Reference answer type per interaction mode (the deterministic gates check this pairing).
ANSWER_TYPE = {"reactive": "answer", "proactive": "proactive_alert", "silent": "no_response"}
SILENT = schema.SILENT  # assistant target for silent turns in rendered training rows


def adapter(name: str) -> ModuleType:
    """Import one adapter module (lazily, so heavy dataset readers load only when used)."""
    if name not in ADAPTERS:
        raise KeyError(f"unknown dataset adapter {name!r}; known: {', '.join(ADAPTERS)}")
    return importlib.import_module(f"data_gen.sources.{name}")


def enabled(cfg: dict[str, Any]) -> list[str]:
    """Datasets switched on in `cfg["sources"]`, in `ADAPTERS` order; unknown dataset keys are an error."""
    section = cfg.get("sources") or {}
    unknown = sorted(set(section) - set(ADAPTERS))
    if unknown:
        raise KeyError(f"unknown datasets under sources: {unknown}")
    return [name for name in ADAPTERS if name in section and (section[name] or {}).get("enabled", True)]


def merged(defaults: dict[str, Any], given: dict[str, Any] | None, where: str) -> dict[str, Any]:
    """`defaults` updated with `given`; any key not in `defaults` is a typo and raises."""
    given = dict(given or {})
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise KeyError(f"unknown keys under {where}: {unknown} (allowed: {sorted(defaults)})")
    return {**defaults, **given}


class Context:
    """Everything an adapter needs for one run: config sections, working directory, sharding, LLM clients.

    Example:
        ctx = Context(cfg, "perception_test", paths.data_dir("step2_qa") / "perception_test", shard=0, num_shards=4)
        for video in ctx.select(videos): ...
        reply = ctx.llm("generator").chat([{"role": "user", "content": prompt}], temperature=0.7)
    """

    def __init__(self, cfg: dict[str, Any], dataset: str, work_dir: str | Path, *, shard: int = 0,
                 num_shards: int = 1, limit: int = 0, dry_run: bool = False) -> None:
        mod = adapter(dataset)
        self.cfg = cfg
        self.dataset = dataset
        self.module = mod
        self.source = merged({"enabled": True, **getattr(mod, "SOURCE_DEFAULTS", {})},
                             (cfg.get("sources") or {}).get(dataset), f"sources.{dataset}")
        self.params = merged(getattr(mod, "QA_DEFAULTS", {}), (cfg.get("step2") or {}).get(dataset),
                             f"step2.{dataset}")
        self.work = Path(work_dir)
        self.shard, self.num_shards, self.limit, self.dry_run = shard, max(1, num_shards), limit, dry_run
        self._clients: dict[str, Any] = {}

    def root(self, key: str = "root") -> Path:
        """A dataset path from `sources.<dataset>` (e.g. the annotation or media root)."""
        value = self.source.get(key)
        if not value:
            raise KeyError(f"set sources.{self.dataset}.{key}")
        return Path(value)

    def llm(self, role: str) -> Any:
        """OpenAI-compatible client for `cfg["llm"][role]` (one per role, created on first use)."""
        if role not in self._clients:
            from omnistream import llm

            spec = (self.cfg.get("llm") or {}).get(role)
            if not spec:
                raise KeyError(f"set llm.{role} (base_url + model) in the data config")
            self._clients[role] = llm.client(spec)
        return self._clients[role]

    def select(self, items: list[Any]) -> list[Any]:
        """This run's shard of `items` (round-robin), truncated to `--limit` for smoke tests."""
        out = items[self.shard::self.num_shards] if self.num_shards > 1 else list(items)
        return out[: self.limit] if self.limit else out

    def log(self, message: str) -> None:
        print(f"[{self.dataset}] {message}", flush=True)


class RuleSet:
    """Annotation-rule QA generator over one dataset's native labels (paper step 2, "reuse existing annotations").

    The step-2 pool builder asks `clips(capability)` for recordings that can produce a capability (a skill, or
    "when_to_answer" for silent decisions) and `emit(clip)` for every candidate of one recording; candidates are
    then gated, scored and balanced per (rule set, capability) by `data_gen/step2_qa.py`. Adapters emit every
    plausible candidate with an honest `gt_source` and never judge quality themselves.
    """

    name = ""
    capabilities: tuple[str, ...] = ()

    def clips(self, capability: str) -> list[str]:
        raise NotImplementedError

    def emit(self, clip_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError


class RecordRules(RuleSet):
    """RuleSet over precomputed QA records (LLM-generated or regenerated rows) grouped per recording.

    `capabilities` lists the skills offered to the pool builder; with `silent_gaps=True`, `emit` also adds silent
    decisions in the quiet gaps between the recording's question times (`silent_from_injects`), as the adapters
    of prebuilt question sets do.
    """

    def __init__(self, name: str, dataset: str, records: Iterable[dict[str, Any]], capabilities: Iterable[str],
                 silent_gaps: bool = False) -> None:
        self.name, self.dataset, self.capabilities = name, dataset, tuple(capabilities)
        self.silent_gaps = silent_gaps
        self._by_clip: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            self._by_clip.setdefault(rec["meta"].get("video_uid") or rec["source_id"], []).append(rec)

    def _silent_times(self, clip_id: str) -> list[float]:
        recs = self._by_clip.get(clip_id, [])
        return silent_from_injects([r["question_time_s"] for r in recs]) if self.silent_gaps else []

    def clips(self, capability: str) -> list[str]:
        if capability == "when_to_answer":
            return [c for c, rs in self._by_clip.items()
                    if any(r["mode"] == "silent" for r in rs) or self._silent_times(c)]
        return [c for c, rs in self._by_clip.items() if any(r["skill"] == capability for r in rs)]

    def emit(self, clip_id: str) -> list[dict[str, Any]]:
        recs = list(self._by_clip.get(clip_id, []))
        if recs:
            sid = recs[0]["source_id"]
            for i, t in enumerate(self._silent_times(clip_id)):
                recs.append(make_qa(self.dataset, uid=f"{self.name}_{clip_id}_silent_{i}", source_id=sid,
                                    skill="none", mode="silent", question="", answer="", question_time_s=t,
                                    evidence=(0.0, t), required_modality="", gt_source="sampled_negative",
                                    generator="annotation_rules", meta={"video_uid": clip_id, "sampled": "silent_gap"}))
        return recs


def silent_from_injects(injects: Iterable[float], buffer_s: float = 10.0, cap: int = 12) -> list[float]:
    """Silent-decision times between positive events: midpoints of gaps >= 2 * buffer_s (first gap from 0)."""
    pts = sorted(injects)
    if not pts:
        return []
    out: list[float] = []
    if pts[0] >= 2 * buffer_s:
        out.append(pts[0] / 2.0)
    for a, b in zip(pts, pts[1:]):
        if b - a >= 2 * buffer_s:
            out.append((a + b) / 2.0)
    return out[:cap]


def source_id(dataset: str, native_id: str, view: str | None = None) -> str:
    """Globally unique source id, e.g. `egoexo4d:<take_uid>:exo` or `hd_epic:P01-20240202-110250`."""
    return f"{dataset}:{native_id}" + (f":{view}" if view else "")


def make_source(dataset: str, native_id: str, *, view: str, video_path: str | None = None,
                audio_path: str | None = None, duration_s: float = 0.0, split: str = "train",
                sid_view: bool = False, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """A `Source` row; `sid_view=True` appends the view to the id (datasets with several cameras per take)."""
    return {
        "source_id": source_id(dataset, native_id, view if sid_view else None),
        "dataset": dataset,
        "video_path": video_path or None,
        "audio_path": audio_path or None,
        "duration_s": round(float(duration_s or 0.0), 3),
        "view": view,
        "split": split,
        "meta": {"native_id": native_id, **(meta or {})},
    }


def make_event(t0: float, t1: float | None, modality: str, text: str, origin: str, **extra: Any) -> dict[str, Any]:
    """A timeline `Event`. `modality` is the evidence channel (visual | audio); `kind` refines it."""
    t0 = float(t0)
    return {"t0": t0, "t1": float(t1) if t1 is not None else t0, "modality": modality, "text": text,
            "origin": origin, **extra}


def make_qa(dataset: str, *, uid: str, source_id: str, skill: str, mode: str, question: str, answer: str,
            question_time_s: float, evidence: Iterable[float], generator: str, gt_source: str,
            required_modality: str = "visual", answer_window: Iterable[float] | None = None,
            origin: str = "annotation", task_family: str | None = None,
            meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """A step-2 `QA` record (fields in omnistream/schema.py).

    `skill` is the fine question type, `mode` the interaction mode
    (reactive / proactive / silent), `required_modality` one of visual | audio | audio_visual | "" (none).
    The task family is derived with `data_gen.tasks.family_of` unless given.
    """
    from data_gen import tasks

    meta = dict(meta or {})
    rec = {
        "qa_id": f"{dataset}:{uid}",
        "source_id": source_id,
        "dataset": dataset,
        "skill": skill,
        "mode": mode,
        "question": question,
        "answer": answer,
        "answer_type": ANSWER_TYPE[mode],
        "question_time_s": round(float(question_time_s), 3),
        "evidence": [round(float(x), 3) for x in evidence],
        "answer_window": [round(float(x), 3) for x in (answer_window or (0.0, 0.0))],
        "required_modality": required_modality,
        "gt_source": gt_source,
        "origin": origin,
        "generator": generator,
        "meta": meta,
    }
    rec["task_family"] = task_family or tasks.family_of(rec)
    return rec


def modality_of(required: Iterable[str]) -> str:
    """Modality lists (["vision"], ["audio", "vision"], []) -> the schema string."""
    have = {str(m) for m in required}
    if {"audio", "vision"} <= have:
        return "audio_visual"
    if "audio" in have:
        return "audio"
    if "vision" in have:
        return "visual"
    return ""


def parallel_resumable(rows: list[dict[str, Any]], key: str, out_path: str | Path, fn: Any,
                       workers: int = 16) -> list[dict[str, Any]]:
    """Thread-pool version of `omnistream.io.resumable_map` for I/O-bound LLM calls.

    Rows whose `key` already appears in `out_path` are skipped; each new result (a dict carrying `key`, or None to
    skip) is appended as soon as it finishes. Returns all results (old and new) in input order.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from omnistream import io

    out_path = Path(out_path)
    done: dict[Any, dict[str, Any]] = {}
    if out_path.exists():
        for row in io.read_jsonl(out_path):
            done[row[key]] = row
    todo = [r for r in rows if r[key] not in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with open(out_path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(max(1, workers)) as pool:
        for result in pool.map(fn, todo):
            if result is None:
                continue
            with lock:
                done[result[key]] = result
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
    return [done[r[key]] for r in rows if r[key] in done]


def load_timelines(dataset: str) -> list[dict[str, Any]]:
    """Step-1 timelines (`timelines.jsonl`: verified captions + native events) of one dataset."""
    from omnistream import io

    path = paths.workspace() / "data" / "step1_annotation" / "timelines.jsonl"
    return [row for row in io.read_jsonl(path) if row.get("dataset") == dataset] if path.is_file() else []


def track_events(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Timeline events in the generators' track form {t, end_t, channel, text, kind}, sorted by time."""
    out = [{"t": float(e["t0"]), "end_t": float(e.get("t1", e["t0"])), "channel": e["modality"], "text": e["text"],
            "kind": e.get("kind")} for e in row.get("events") or []]
    return sorted(out, key=lambda e: e["t"])



# Spoken-question text gate shared by the templated and LLM-written generators (Ego-Exo4D, Perception Test).
META_RE = re.compile(r"\b(facts?|captions?|timestamps?|annotations?|segments?|footage|in the video|the video)\b", re.I)
THIRD_Q_RE = re.compile(r"\bthe (person|man|woman|guy|girl|climber|player|cook|chef|dancer|wearer|user|camera wearer)\b"
                        r"|\b(he|she|his|her|him)\b", re.I)
YOU_Q_RE = re.compile(r"\b(are|were|did|have) you\b|\byour\b|\byou're\b", re.I)
ASSIST_AS_USER_RE = re.compile(r"\bI('m| am| was|'ve| have)\b|\bmy\b", re.I)
SECONDS_RE = re.compile(r"\d+(\.\d+)?\s*(s|sec|secs|seconds)\b")


def text_ok(questions: list[str], answer: str) -> str:
    """Text gate: English, no meta/timestamp words, the user speaks as "I", the assistant not as the user.

    Returns the failure reason ("" when the text passes).
    """
    for q in questions:
        letters = [ch for ch in q if ch.isalpha()]
        if not letters or sum(ch.isascii() for ch in letters) / len(letters) < 0.95 or "\u00bf" in q:
            return "non_english"
        if META_RE.search(q) or SECONDS_RE.search(q):
            return "meta_in_question"
        if YOU_Q_RE.search(q) or THIRD_Q_RE.search(q):
            return "question_perspective"
    if answer:
        letters = [ch for ch in answer if ch.isalpha()]
        if letters and sum(ch.isascii() for ch in letters) / len(letters) < 0.95:
            return "non_english"
        if META_RE.search(answer) or SECONDS_RE.search(answer):
            return "meta_in_answer"
        if ASSIST_AS_USER_RE.search(answer):
            return "answer_perspective"
    return ""


def stable_hash(*parts: Any, n: int = 12) -> str:
    """Short deterministic id component (sha1 over the `|`-joined parts)."""
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:n]


def load_prompt(name: str) -> str:
    """Prompt text from `data_gen/prompts/<name>.txt`.

    Prompt files carry one trailing newline added for the file format; it is removed here. Files whose text
    contains `{field}` placeholders are `str.format` templates (literal braces are doubled).
    """
    path = paths.repo() / "data_gen" / "prompts" / f"{name}.txt"
    text = path.read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, value: Any) -> None:
    """Atomic JSON write (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def ffmpeg_bin() -> str:
    from omnistream import media

    return media.ffmpeg()


def run_ffmpeg(args: list[str], out: str | Path, timeout: int = 1800) -> bool:
    """Run `ffmpeg <args> <tmp>` and atomically move the result to `out`; skip when `out` already exists.

    Returns False when ffmpeg fails (the caller decides whether that drops an item or aborts).
    """
    out = Path(out)
    if out.is_file() and out.stat().st_size > 0:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.{os.getpid()}.tmp{out.suffix}")
    proc = subprocess.run([ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args, str(tmp)],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
        if tmp.exists():
            tmp.unlink()
        return False
    os.replace(tmp, out)
    return True


def probe_media(path: str | Path) -> tuple[float, bool, bool]:
    """(duration_s, has_video, has_audio) of a media file (`omnistream.media.probe`)."""
    from omnistream import media

    info = media.probe(str(path))
    return float(info["duration_s"]), bool(info["has_video"]), bool(info["has_audio"])
