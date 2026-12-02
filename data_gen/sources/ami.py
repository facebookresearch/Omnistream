# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""AMI Meeting Corpus adapter: meeting sources, speaker turns and speaker-attribution ("who spoke") QA.

AMI meetings are filmed by fixed room cameras (third-person view) with a headset-mix soundtrack. The official
full-corpus ASR partition (Hugging Face `edinburghcstr/ami`, read from `<root>/ihm/*.parquet`; only the text columns
are loaded) holds out 18 dev and 16 test meetings. They are excluded from OmniStream-Instruct: `sources()` never
lists them and `generate_qa()` returns no item from them (`AMI_HELDOUT`, `heldout_meetings`, `filter_rows`).

Generation (paper step 2, audio reasoning / speaker attribution):

1. Name binding: self-introduction candidates ("I'M X", "MY NAME IS X", "THIS IS X", ...) in the first 600 s of a
   meeting are confirmed by the LLM as the speaker's own first name (the regex alone is noisy: "I'M GUESSING"); a
   second pass reads all early lines of speakers the regex missed, and the name must literally appear in the cited
   line so the binding is audible. Speakers with more than one confirmed name, and names shared by two speakers,
   are dropped.
2. Candidates: positives are utterances by a named speaker after their introduction carrying at least two content
   words no other speaker says inside the clip (the clip spans from just before the introduction to the question,
   so the name is audible before it is asked; at most 240 s); role positives ask "What's the name of the <role>?"
   from the introduction line (at most one per speaker); negatives are utterances spoken before the speaker
   introduces themselves, with no known name said in the 90 s window (answer: the name was not mentioned).
3. QC: the LLM writes a paraphrased "Who ...?" question that names nobody; a transcript-only LLM answerer must return
   the same first name from the clip transcript, and negatives must come back "UNKNOWN".
4. Answers: full sentences ("That was {name}.", "The {role} is {name}.", or a not-mentioned answer for negatives).

Held-out meetings and sampling: one random stream samples candidates over all meetings in transcript order. With
`generate_on_heldout: true` (the default) generation runs on the full partition exactly like the released build,
so the sampled train-meeting items match it; items from dev/test meetings are then dropped. With false, held-out
meetings are skipped from the start (cleaner, but the sampled items differ).

Outputs: QA records with the clip window, meeting id, speaker id, bound name and media paths in `meta` (export cuts
the clip and mixes the spoken question; step 5 voices it). LLM verdicts are cached in `<work>/llm_calls.jsonl`, so
an interrupted run resumes without repeating calls; generation is small and uses shared sampling streams, so it
runs in one process (with --num_shards > 1 only shard 0 generates).

Usage:
    ctx = sources.Context(cfg, "ami", work_dir)
    qas = sources.adapter("ami").generate_qa(ctx)
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from data_gen.sources import load_prompt, make_event, make_qa, make_source, source_id, write_json

DATASET = "ami"
VIEWS = ("third_person",)
GENERATOR = "ami_who_spoke"
LLM_ROLE = "generator"  # gpt-oss-20b in the released build (name binding, question writing and the QC answerer)

SOURCE_DEFAULTS = {
    # AMI root; `<root>/ihm/*.parquet` is the official full-corpus ASR partition (train/validation/test shards).
    "root": "",
    # Raw meeting media: <meeting>.video.avi (wide view) and <meeting>.mix.wav (headset mix). "" -> <root>/raw.
    "media_dir": "",
    # Optional JSON {meeting: [{t0, t1, spk, text, split}]} used instead of reading the parquet text columns.
    "timelines": "",
}
QA_DEFAULTS = {
    # Seed of the candidate sampler; the negative-answer phrasing uses seed + 1.
    "seed": 0,
    # Self-introductions are searched in the first this-many seconds of a meeting.
    "intro_window_s": 600.0,
    # Longest clip (from just before the introduction to the question).
    "max_clip_s": 240.0,
    # The clip starts this many seconds before the speaker's introduction.
    "pre_intro_s": 5.0,
    # Negatives: no known name may be said in this window before the question.
    "neg_window_s": 90.0,
    # At most this many positives and negatives are sampled per named speaker.
    "per_speaker": 16,
    "negatives_per_speaker": 3,
    # Minimum spacing between two positives of the same speaker.
    "min_gap_s": 5.0,
    # Decoding of every LLM call.
    "max_tokens": 1024,
    "temperature": 0.0,
    # Concurrent LLM requests in the binding and QC passes.
    "bind_workers": 16,
    "qa_workers": 24,
    # Run generation on the full partition (released build) and drop dev/test items afterwards.
    "generate_on_heldout": True,
}

"""
Official partition (AMI full-corpus ASR split, as shipped in `edinburghcstr/ami`)
"""
PARTITION_SOURCE = "Hugging Face edinburghcstr/ami (AMI full-corpus ASR partition), <root>/ihm"
AMI_DEV = frozenset("ES2011a ES2011b ES2011c ES2011d IB4001 IB4002 IB4003 IB4004 IB4010 IB4011 "
                    "IS1008a IS1008b IS1008c IS1008d TS3004a TS3004b TS3004c TS3004d".split())
AMI_TEST = frozenset("EN2002a EN2002b EN2002c EN2002d ES2004a ES2004b ES2004c ES2004d "
                     "IS1009a IS1009b IS1009c IS1009d TS3003a TS3003b TS3003c TS3003d".split())
AMI_HELDOUT = AMI_DEV | AMI_TEST
_MEETING = re.compile(r"(?<![A-Za-z0-9])((?:ES|IS|TS|EN|IB|IN)\d{4}[a-e]?)(?![A-Za-z0-9])")
MEDIA_KEYS = ("videos", "audios", "images")

"""
Name binding and who-spoke generation rules
"""
INTRO_RE = re.compile(r"\b(?:MY NAME(?:'S| IS)|I'M|I AM|THIS IS|CALL ME)\s+([A-Z]+)\b")
STOP = set("""THAT THIS WITH HAVE FROM THEY THEM THERE THEIR WHAT WHEN WHERE WHICH WOULD COULD SHOULD ABOUT
JUST LIKE REALLY THINK KNOW YEAH OKAY RIGHT WELL SORT KIND MEAN GONNA GOING BEEN WILL THEN THAN SOME ALSO
MAYBE PROBABLY ACTUALLY BECAUSE THINGS THING SOMETHING EVERYTHING ANYTHING MUCH MORE VERY QUITE PRETTY
WANT NEED MAKE MADE GOOD YOUR YOU'RE WE'RE THAT'S IT'S DON'T CAN'T I'M WE'LL THERE'S LET'S HERE OTHER
BASICALLY STILL EVEN ONLY INTO OVER BACK DOES DOING DONE SAID SAYS SAYING GUESS HMM UMM""".split())
ROLES = {"PROJECT MANAGER": "project manager", "MARKETING": "marketing expert",
         "INDUSTRIAL DESIGNER": "industrial designer", "USER INTERFACE": "user interface designer"}
NEG_ANSWERS = ["I didn't hear their name mentioned.", "Their name hasn't been mentioned yet.",
               "I don't know their name; they haven't introduced themselves."]
POS_TEMPLATES = ["That was {n}.", "{n} said that.", "It was {n}.", "That was {n} speaking."]
ROLE_TEMPLATE = "The {role} is {n}."

# Prompt files (data_gen/prompts/): str.format templates, literal braces doubled.
PROMPT_BIND = "step2_ami_bind_name"          # is the candidate the speaker's own first name?
PROMPT_BIND_PASS2 = "step2_ami_bind_name_pass2"  # speakers the regex missed, from all their early lines
PROMPT_QUESTION = "step2_ami_question"       # paraphrased "Who ...?" question for one utterance
PROMPT_QA_CHECK = "step2_ami_qa_check"       # transcript-only answerer used for QC


def heldout_meetings(row: dict[str, Any]) -> list[str]:
    """Return the sorted AMI dev/test meeting ids referenced by a row's media paths (empty if none)."""
    hits = set()
    for k in MEDIA_KEYS:
        for p in row.get(k) or []:
            if isinstance(p, str):
                hits.update(m for m in _MEETING.findall(p) if m in AMI_HELDOUT)
    return sorted(hits)


def filter_rows(rows, enabled: bool = True):
    """Drop rows whose media paths reference AMI dev/test meetings (ids matched as whole tokens).

    Args:
        rows: iterable of training rows (`messages` + media lists).
        enabled: when False, keep everything but still count what would have been excluded.

    Returns:
        (kept_rows, report) where report records the partition source and the excluded counts.
    """
    kept, by_meeting, by_split, n = [], collections.Counter(), collections.Counter(), 0
    for r in rows:
        hits = heldout_meetings(r)
        if hits:
            n += 1
            by_meeting.update(hits)
            by_split["test" if any(h in AMI_TEST for h in hits) else "validation"] += 1
            if enabled:
                continue
        kept.append(r)
    return kept, {"ami_heldout_filter": "on" if enabled else "off (count only)", "partition": PARTITION_SOURCE,
                  "ami_heldout_rows_excluded" if enabled else "ami_heldout_rows_present": n,
                  "by_split": dict(by_split), "by_meeting": dict(sorted(by_meeting.items()))}


def verify_against_parquet(ihm_dir: str | Path) -> dict[str, int]:
    """Assert the hard-coded dev/test lists equal the parquet shard partition (needs pyarrow)."""
    import pyarrow.parquet as pq  # optional dependency, only for this check

    split = {}
    for f in sorted(glob.glob(os.path.join(str(ihm_dir), "*.parquet"))):
        s = os.path.basename(f).split("-")[0]
        for m in set(pq.read_table(f, columns=["meeting_id"]).column(0).to_pylist()):
            assert split.get(m, s) == s, (m, s)
            split[m] = s
    dev = {m for m, s in split.items() if s == "validation"}
    test = {m for m, s in split.items() if s == "test"}
    assert dev == AMI_DEV and test == AMI_TEST, (sorted(dev ^ AMI_DEV), sorted(test ^ AMI_TEST))
    return {"train": sum(s == "train" for s in split.values()), "validation": len(dev), "test": len(test)}


"""
Meeting timelines (utterances with speaker ids, absolute seconds)
"""
_TIMELINES: dict[str, dict[str, list[dict[str, Any]]]] = {}


def _media_dir(ctx) -> Path | None:
    """Directory of the raw meeting media (None when neither `media_dir` nor `root` is configured)."""
    if ctx.source["media_dir"]:
        return Path(ctx.source["media_dir"])
    return Path(ctx.source["root"]) / "raw" if ctx.source["root"] else None


def load_timelines(ctx) -> dict[str, list[dict[str, Any]]]:
    """{meeting: utterances sorted by start} over the whole partition (each utterance carries its split)."""
    given = ctx.source["timelines"]
    key = given or str(ctx.root())
    if key in _TIMELINES:
        return _TIMELINES[key]
    if given:
        with open(given, encoding="utf-8") as handle:
            meetings = json.load(handle)
    else:
        import pyarrow.parquet as pq  # lazy: only the text columns are read, never the audio bytes

        meetings = collections.defaultdict(list)
        for f in sorted(glob.glob(os.path.join(str(ctx.root() / "ihm"), "*.parquet"))):
            split = os.path.basename(f).split("-")[0]
            for r in pq.read_table(f, columns=["meeting_id", "text", "speaker_id", "begin_time",
                                               "end_time"]).to_pylist():
                meetings[r["meeting_id"]].append({"t0": round(r["begin_time"], 2), "t1": round(r["end_time"], 2),
                                                  "spk": r["speaker_id"], "text": r["text"], "split": split})
        meetings = dict(meetings)
    for m in meetings.values():
        m.sort(key=lambda u: u["t0"])
    _TIMELINES[key] = meetings
    return meetings


def sources(ctx) -> list[dict[str, Any]]:
    """One third-person `Source` per train meeting (dev/test meetings of the official partition are excluded)."""
    media = _media_dir(ctx)
    out = []
    for mid, utts in load_timelines(ctx).items():
        if mid in AMI_HELDOUT:
            continue
        assert all(u.get("split", "train") == "train" for u in utts), f"{mid}: train meeting outside the train shards"
        video = media / f"{mid}.video.avi" if media else None
        mix = media / f"{mid}.mix.wav" if media else None
        has_video, has_mix = bool(video and video.exists()), bool(mix and mix.exists())
        out.append(make_source(DATASET, mid, view="third_person",
                               video_path=str(video) if has_video else None,
                               audio_path=str(mix) if has_mix else None,
                               duration_s=max((u["t1"] for u in utts), default=0.0),
                               meta={"has_media": has_video and has_mix,
                                     "speakers": sorted({u["spk"] for u in utts})}))
    return ctx.select(out)


def native_events(ctx, src: dict[str, Any]) -> list[dict[str, Any]]:
    """Speaker turns of one meeting (ASR transcript text with the anonymous speaker id)."""
    utts = load_timelines(ctx).get(src["meta"]["native_id"]) or []
    return [make_event(u["t0"], u["t1"], "audio", u["text"], "native", kind="speaker_turn", speaker=u["spk"])
            for u in utts]


"""
LLM calls (cached verdicts) and the three generation stages
"""


class _CallCache:
    """JSONL cache of LLM verdicts keyed by the prompt and decoding, so interrupted runs resume without re-calling.

    Example:
        cache = _CallCache(work / "llm_calls.jsonl")
        verdict = cache.get(key, lambda: ask(prompt))   # computed once, then read back on later runs
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.done: dict[str, Any] = {}
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        self.done[row["key"]] = row["value"]
        self._lock = threading.Lock()

    def get(self, key: str, fn: Callable[[], Any]) -> Any:
        if key in self.done:
            return self.done[key]
        value = fn()  # an exception propagates and is not cached (a rerun retries the call)
        with self._lock:
            self.done[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value


def _parse(text: str) -> dict[str, Any]:
    """The reply's outermost `{...}` span parsed as JSON ({} when there is none; invalid JSON raises)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0)) if m else {}


def bind_names(meetings: dict[str, list[dict[str, Any]]], ask: Callable[[str], dict[str, Any]],
               p: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """{meeting: {speaker: {name, intro_t0, intro_t1}}} for speakers with exactly one confirmed, unshared name.

    `ask(prompt)` returns the parsed JSON verdict ({"error": ...} when the call failed).
    """
    intro_window_s = p["intro_window_s"]
    prompt1, prompt2 = load_prompt(PROMPT_BIND), load_prompt(PROMPT_BIND_PASS2)

    """
    Step 1: regex candidates in the first minutes, confirmed by the LLM
    """
    cands = []
    for mid, utts in meetings.items():
        for i, u in enumerate(utts):
            if u["t0"] > intro_window_s:
                break
            for m in INTRO_RE.finditer(u["text"]):
                if len(m.group(1)) >= 3:
                    ctx = " | ".join(x["text"] for x in utts[max(0, i - 3):i])
                    cands.append((mid, u, m.group(1), ctx))

    def check(c):
        mid, u, cand, ctx = c
        return mid, u, cand, ask(prompt1.format(ctx=ctx, spk=u["spk"], text=u["text"], cand=cand))

    with ThreadPoolExecutor(p["bind_workers"]) as ex:
        results = list(ex.map(check, cands))
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for mid, u, cand, v in results:
        if v.get("is_own_name") and str(v.get("name") or "").upper() == cand:
            per[mid][u["spk"]].append((v["name"].capitalize(), u["t0"], u["t1"]))

    """
    Step 2: speakers the regex missed ("AND UH MY UM NAME IS ..."), given all their early lines
    """
    def check2(job):
        mid, spk, lines = job
        text = "\n".join(f"[{u['t0']:.1f}] {u['text']}" for u in lines)
        v = ask(prompt2.format(spk=spk, lines=text))
        name = str(v.get("name") or "").strip()
        try:
            cited = float(v.get("t0", -1) or -1)
        except (TypeError, ValueError):
            return None
        # The name must literally appear in the cited line, so the binding is audible.
        line = next((u for u in lines if abs(u["t0"] - cited) < 0.05), None)
        if name and line and re.search(rf"\b{re.escape(name.upper())}\b", line["text"]):
            return mid, spk, (name.capitalize(), line["t0"], line["t1"])
        return None

    jobs = []
    for mid, utts in meetings.items():
        early = [u for u in utts if u["t0"] <= intro_window_s]
        for spk in sorted({u["spk"] for u in early} - set(per[mid])):
            jobs.append((mid, spk, [u for u in early if u["spk"] == spk][:40]))
    with ThreadPoolExecutor(p["bind_workers"]) as ex:
        for r in ex.map(check2, jobs):
            if r:
                per[r[0]][r[1]].append(r[2])

    """
    Step 3: keep speakers with exactly one confirmed name, drop names shared by two speakers
    """
    bindings = {}
    for mid, spks in per.items():
        b = {}
        for spk, hits in spks.items():
            names = {h[0] for h in hits}
            if len(names) == 1:
                first = min(hits, key=lambda h: h[1])
                b[spk] = {"name": first[0], "intro_t0": first[1], "intro_t1": first[2]}
        counts = collections.Counter(x["name"] for x in b.values())
        b = {s: x for s, x in b.items() if counts[x["name"]] == 1}
        if b:
            bindings[mid] = b
    return bindings


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[A-Z']+", text) if len(w) >= 4 and w not in STOP}


def build_candidates(meetings, bindings, rng, p) -> list[dict[str, Any]]:
    """Return raw (pre-LLM) candidates: positives, role positives and negatives."""
    MAX_CLIP_S, PRE_INTRO_S, NEG_WINDOW_S = p["max_clip_s"], p["pre_intro_s"], p["neg_window_s"]  # noqa: N806
    PER_SPEAKER, MIN_GAP_S = p["per_speaker"], p["min_gap_s"]  # noqa: N806
    cands = []
    for mid, bind in bindings.items():
        utts = meetings[mid]
        names = {b["name"].upper() for b in bind.values()}
        for spk, b in bind.items():
            # Positives: after the speaker's own intro, within the clip cap.
            start = max(0.0, b["intro_t0"] - PRE_INTRO_S)
            pos, last_t = [], -1e9
            for i, u in enumerate(utts):
                if u["spk"] != spk or u["t0"] <= b["intro_t1"] or u["t1"] + 1 - start > MAX_CLIP_S:
                    continue
                words = u["text"].split()
                if not 5 <= len(words) <= 30 or u["t0"] - last_t < MIN_GAP_S:
                    continue
                others = set()
                for x in utts:
                    if x["spk"] != spk and start <= x["t0"] <= u["t1"] + 1:
                        others |= content_words(x["text"])
                if len(content_words(u["text"]) - others) < 2:
                    continue
                ctx = " | ".join(x["text"] for x in utts[max(0, i - 3):i])
                pos.append({"kind": "pos", "mid": mid, "spk": spk, "answer": b["name"], "utt": u, "ctx": ctx,
                            "clip_start": start, "inject_abs": u["t1"] + 1.0})
                last_t = u["t0"]
            cands += rng.sample(pos, min(PER_SPEAKER, len(pos)))
            # Role positive: the intro line names the role.
            intro = next(x for x in utts if x["spk"] == spk and x["t0"] == b["intro_t0"])
            role = next((v for k, v in ROLES.items() if k in intro["text"]), None)
            if role:
                inj = b["intro_t1"] + rng.uniform(3, 20)
                cands.append({"kind": "role", "mid": mid, "spk": spk, "answer": b["name"], "utt": intro,
                              "question": f"What's the name of the {role}?", "clip_start": start,
                              "inject_abs": inj})
            # Negatives: spoken before the speaker's intro and no known name is said in the window.
            neg = []
            for u in utts:
                if u["spk"] != spk or u["t1"] + 1 >= b["intro_t0"] or not 5 <= len(u["text"].split()) <= 30:
                    continue
                ns = max(0.0, u["t1"] + 1 - NEG_WINDOW_S)
                window_text = " ".join(x["text"] for x in utts if ns <= x["t0"] <= u["t1"] + 1)
                if any(re.search(rf"\b{n}\b", window_text) for n in names):
                    continue
                others = set()
                for x in utts:
                    if x["spk"] != spk and ns <= x["t0"] <= u["t1"] + 1:
                        others |= content_words(x["text"])
                if len(content_words(u["text"]) - others) >= 2:
                    neg.append({"kind": "neg", "mid": mid, "spk": spk, "answer": "", "utt": u, "ctx": "",
                                "clip_start": ns, "inject_abs": u["t1"] + 1.0})
            cands += rng.sample(neg, min(p["negatives_per_speaker"], len(neg)))
    return cands


def transcript(utts, start, end) -> str:
    return "\n".join(f"[{x['t0'] - start:6.1f}s] {x['spk']}: {x['text']}" for x in utts if start <= x["t0"] < end)


def quality_check(cands, meetings, bindings, ask, workers: int) -> list[dict[str, Any]]:
    """LLM-written question (positives, negatives) + transcript-only answerer agreement; keeps candidate order."""
    qgen, qa_check = load_prompt(PROMPT_QUESTION), load_prompt(PROMPT_QA_CHECK)

    def process(c):
        try:
            if "question" not in c:
                q = ask(qgen.format(text=c["utt"]["text"], ctx=c["ctx"] or "(start)"))
                if not q.get("ok") or not q.get("question"):
                    return None
                c["question"] = q["question"].strip()
            if any(re.search(rf"\b{re.escape(b['name'])}\b", c["question"], re.I)
                   for b in bindings[c["mid"]].values()):
                return None
            tr = transcript(meetings[c["mid"]], c["clip_start"], c["inject_abs"])
            a = str(ask(qa_check.format(transcript=tr, question=c["question"])).get("answer", ""))
        except Exception as e:  # noqa: BLE001 - one failed call drops one candidate
            print("ERR", e)
            return None
        want = c["answer"].upper() if c["kind"] != "neg" else "UNKNOWN"
        c["qc_answer"] = a
        return c if a.strip().upper() == want else None

    with ThreadPoolExecutor(workers) as ex:
        return [c for c in ex.map(process, cands) if c]


def answer_for(kind: str, question: str, raw_answer: str, item_id: str) -> str:
    """Full-sentence reference answer: a name template, the role sentence, or the not-mentioned answer."""
    if kind == "neg":
        return raw_answer
    if kind == "role":
        role = question.removeprefix("What's the name of the ").rstrip("?")
        return ROLE_TEMPLATE.format(role=role, n=raw_answer)
    return random.Random(item_id).choice(POS_TEMPLATES).format(n=raw_answer)


def _record(c: dict[str, Any], raw_answer: str, media: Path | None) -> dict[str, Any]:
    mid, kind = c["mid"], c["kind"]
    rid = f"ami_whosp_{mid}_{c['spk']}_{int(c['inject_abs'] * 10)}_{kind}"
    meta = {
        "item_id": rid, "kind": kind, "meeting_id": mid, "speaker_id": c["spk"], "name": c["answer"],
        "utterance": c["utt"]["text"], "qc_answer": c["qc_answer"], "ami_split": c["utt"].get("split", "train"),
        "clip_start_s": round(c["clip_start"], 2), "clip_end_abs_s": round(c["inject_abs"], 2),
        "inject_time_rel_s": round(c["inject_abs"] - c["clip_start"], 2), "raw_answer": raw_answer,
        "video_path": str(media / f"{mid}.video.avi") if media else "",
        "audio_path": str(media / f"{mid}.mix.wav") if media else "",
        "turns": [{"t": round(c["inject_abs"], 2), "question": c["question"]}],
        "emotion": "matter_of_fact", "wearer_gender": "unknown", "rewrite": False,
    }
    return make_qa(DATASET, uid=rid, source_id=source_id(DATASET, mid), skill="who_speaks", mode="reactive",
                   question=c["question"], answer=answer_for(kind, c["question"], raw_answer, rid),
                   question_time_s=c["inject_abs"], evidence=[c["clip_start"], c["utt"]["t1"]],
                   generator=GENERATOR, gt_source="derived_rule", required_modality="audio",
                   origin="annotation" if kind == "role" else "llm", meta=meta)


def generate_qa(ctx) -> list[dict[str, Any]]:
    """Who-spoke QA from train meetings whose speakers introduced themselves by name."""
    p = ctx.params
    if ctx.num_shards > 1 and ctx.shard != 0:
        ctx.log("generation runs in one process (shared sampling streams); shard 0 generates every item")
        return []
    meetings = load_timelines(ctx)
    if not p["generate_on_heldout"]:
        meetings = {m: u for m, u in meetings.items() if m not in AMI_HELDOUT}
    if ctx.limit:
        meetings = dict(list(meetings.items())[: ctx.limit])
    if ctx.dry_run:
        n_intro = sum(1 for utts in meetings.values() for u in utts
                      if u["t0"] <= p["intro_window_s"] and INTRO_RE.search(u["text"]))
        ctx.log(f"dry run: {len(meetings)} meetings, {n_intro} lines with a self-introduction pattern; "
                "name binding and question QC need the LLM")
        return []

    client = ctx.llm(LLM_ROLE)
    cache = _CallCache(ctx.work / "llm_calls.jsonl")

    def ask(prompt: str) -> dict[str, Any]:
        key = hashlib.sha1(f"{p['max_tokens']}|{p['temperature']}|{prompt}".encode()).hexdigest()
        try:
            return cache.get(key, lambda: _parse(client.chat([{"role": "user", "content": prompt}],
                                                             max_tokens=p["max_tokens"],
                                                             temperature=p["temperature"])))
        except Exception as e:  # noqa: BLE001 - a failed call drops its candidate (not cached, retried on rerun)
            return {"error": str(e)}

    bindings = bind_names(meetings, ask, p)
    write_json(ctx.work / "bindings.json", bindings)
    cands = build_candidates(meetings, bindings, random.Random(p["seed"]), p)
    kept = quality_check(cands, meetings, bindings, ask, p["qa_workers"])

    rng = random.Random(p["seed"] + 1)  # negative-answer phrasing, drawn over all kept items in order
    media = _media_dir(ctx)
    records, heldout = [], 0
    for c in kept:
        raw = rng.choice(NEG_ANSWERS) if c["kind"] == "neg" else c["answer"]
        if c["mid"] in AMI_HELDOUT:
            heldout += 1
            continue
        records.append(_record(c, raw, media))
    report = {
        "meetings": len(meetings), "named_speakers": sum(len(b) for b in bindings.values()),
        "meetings_with_names": len(bindings),
        "candidates": dict(collections.Counter(c["kind"] for c in cands)),
        "kept_after_qc": dict(collections.Counter(c["kind"] for c in kept)),
        "heldout_items_dropped": heldout, "items": len(records),
        "meetings_with_items": len({r["source_id"] for r in records}), "partition": PARTITION_SOURCE}
    write_json(ctx.work / "items.report.json", report)
    ctx.log(f"{len(records)} who-spoke items ({heldout} from dev/test meetings dropped)")
    return records
