# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Audio-only spoken conversations (paper step 2, the audio-interaction domain of the task-family table).

The audio-only part of OmniStream-Instruct has no source recordings: conversations are written by an LLM from
sampled specs, checked, and later voiced with Qwen3-TTS (step 5). Two generators produce them:

1. Instruction conversations (2-6 user turns). A spec fixes the conversation type, turn count, topic, user name,
   an optional voice-assistant system prompt (40 %) and a type plan; the writer (Qwen3-30B-A3B-Instruct-2507)
   returns spoken user turns, reference assistant turns and 1-4 checks per turn. Types and task families:
   * `retention` (recall): standing rules stated early (`RULES`, mechanically checkable where possible), maybe
     added or revoked mid-way; later turns tempt a violation.
   * `voice_editing` (corrections and edits): the user dictates a draft, then asks for spoken edits / read-backs.
   * `voice_repair` (corrections and edits): self-corrections and backtracking while speaking, cross-turn edits.
   * `inference_memory` (recall): facts mentioned in passing; the last turn combines two or three of them.
   * `implicit_memory` (recall): personal details mentioned in passing must shape the final recommendation.
   * `ambient_memory` (ambient-sound memory): a background sound (Clotho clip) is mixed under one user turn and
     never mentioned; the final advice should take it into account.
   The released collection drops `self_coherence` conversations (excluded at assembly; no task family), so this
   module does not generate them.
2. Authored dialogues (3-8 user turns), each with a requirement checklist for the final reply. Categories:
   retention, editing, state and correction (written from scratch), and open-ended requests extending real
   OASST2 (Apache-2.0) conversations along their rank-0 path by 1-2 turns. The author is
   Qwen3-30B-A3B-Instruct-2507; gpt-oss-20b then checks every dialogue (history correct, final request
   substantive, reference final reply correct and complete, requirements consistent); only "ok" dialogues are kept.

Later steps: the schema / mechanical-rule / judge gate of instruction conversations is step 6 (`check_rule`,
`active_rules` and `RULES` here are its rule library); TTS and the ambient mix (`mix_ambient`) are step 5; every
record is turned into an audio-only conversation in step 3. Each QA record carries the whole conversation in
`meta["turns"]`; `question` / `answer` are its last user turn and reference reply.

Outputs (under the step-2 working directory of this dataset): instruction_specs.jsonl, dialogue_specs.jsonl,
ambient/ambient_bank.jsonl (+ wavs), written*.jsonl, authored*.jsonl, checked*.jsonl; all resumable per
conversation id.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import io
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Callable

from omnistream.io import read_jsonl, resumable_map, write_jsonl
from data_gen.sources import load_prompt, make_qa, stable_hash

DATASET = "audio_only"
VIEWS = ("audio_only",)

SOURCE_DEFAULTS: dict[str, Any] = {
    # OASST2 parquet shards (train split), e.g. ${OMNISTREAM_STORAGE}/oasst2/data/train-*.parquet; seeds the
    # open-ended dialogues. Empty -> no open-ended dialogues.
    "oasst2_glob": "",
    # Clotho parquet directory (train-*.parquet, train split only) for the ambient-sound bank.
    "clotho_dir": "",
    # Optional file (JSON list or one name per line) of evaluation media basenames that must not enter the
    # ambient bank (written by the decontamination index).
    "ambient_exclude_basenames": "",
}

QA_DEFAULTS: dict[str, Any] = {
    # LLM roles (keys of the `llm:` config section). The writer / author must serve Qwen3-30B-A3B-Instruct-2507,
    # the dialogue checker gpt-oss-20b (a different model family from the author).
    "writer_role": "verifier",
    "checker_role": "generator",
    # Instruction-conversation specs, one entry per sampling round (each round has its own random stream per type;
    # rounds >= extra_lists_from_round also draw from the extended topic / draft lists). These are the rounds
    # behind the released collection (self_coherence counts omitted).
    "instruction_rounds": [
        {"round": 1, "counts": {"retention": 40, "voice_editing": 40, "inference_memory": 40}},
        {"round": 2, "counts": {"retention": 80, "voice_editing": 40, "inference_memory": 60}},
        {"round": 3, "counts": {"retention": 7000, "voice_editing": 2400, "inference_memory": 4600}},
        {"round": 5, "counts": {"voice_repair": 1800, "implicit_memory": 500, "ambient_memory": 350}},
        {"round": 6, "counts": {"voice_repair": 1500, "implicit_memory": 600}},
    ],
    "extra_lists_from_round": 3,
    "instruction_seed": 20261026,
    # Authored dialogues per category at scale 1.0.
    "dialogue_counts": {"retention": 650, "editing": 650, "state": 550, "correction": 450, "oasst2": 600},
    "dialogue_scale": 1.0,
    "dialogue_seed": 20261008,
    # Authoring sampling seeds follow the original four-way split: seed = 1000 * attempt + (spec index % 4).
    "dialogue_seed_shards": 4,
    # Ambient bank: clips per sound category.
    "ambient_per_category": 30,
}

# Decoding.
WRITER_TEMPERATURES = (0.8, 1.0)  # first attempt, retry on an unparseable / invalid conversation
WRITER_MAX_TOKENS = 4096
AUTHOR_TEMPERATURES = (0.8, 0.9)
AUTHOR_TOP_P = 0.95
AUTHOR_MAX_TOKENS = 3500
CHECK_MAX_TOKENS = 3000

# --------------------------------------------------------------------------------------------------------------
# Shared lists (topics, names, drafts, system prompts)
# --------------------------------------------------------------------------------------------------------------

# Training system prompts (about 25 % of authored dialogues and 60 % of instruction conversations get none).
SYSTEM_PROMPTS = [
    "You are a helpful voice assistant. The user talks to you out loud. Reply to the user's latest request, "
    "keeping track of everything said earlier in the conversation.",
    "You are a friendly spoken-dialogue assistant. Follow every instruction the user has given during the "
    "conversation and answer the latest turn completely.",
    "You are a voice assistant having a multi-turn conversation. Remember the user's earlier requests, "
    "preferences and corrections, and use them in every answer.",
]
NO_SYSTEM_SHARE = 0.25  # authored dialogues
SYSTEM_SHARE = 0.4  # instruction conversations

DOMAINS = [
    "planning a weekend trip to the mountains", "cooking dinner for friends", "training for a first 10k run",
    "setting up a home office", "planning a child's birthday party", "budgeting for a new apartment",
    "learning to play the guitar", "starting a vegetable garden on a balcony", "preparing for a job interview",
    "organizing a garage sale", "planning a road trip across several towns", "meal prepping for a busy week",
    "choosing a used car", "planning a wedding anniversary dinner", "getting a puppy ready to come home",
    "decorating a small bedroom", "organizing a team offsite", "studying for a chemistry exam",
    "planning a camping trip", "writing a short speech for a retirement party", "fixing a leaky faucet",
    "picking a laptop for college", "hosting a board game night", "reducing a monthly phone bill",
    "planning a vacation in a coastal city", "baking bread at home", "running a book club",
    "moving to a new city", "keeping a houseplant collection alive", "planning a family reunion",
    "planning a bike commute", "preparing a presentation for work", "organizing a charity bake sale",
    "planning a ski holiday", "learning basic Spanish phrases for travel", "setting up a fish tank",
    "planning a hiking route", "renovating a bathroom on a budget", "getting better sleep",
    "planning a picnic in the park", "starting a small online shop", "planning a holiday gift list",
    "training a dog to walk on a leash", "planning a beach day with kids", "choosing a gym membership",
    "planning a surprise party", "making a monthly household chore schedule", "planning a museum visit",
    "writing a cover letter", "packing for a business trip", "comparing two apartments",
    "planning a Thanksgiving menu", "repainting a fence", "planning a study schedule for finals",
    "booking a dentist and doctor visits", "learning to make sushi", "planning a garden party",
    "tracking spending on groceries", "planning a school science fair project", "organizing a closet",
    "building a simple bookshelf", "planning a long flight with a toddler", "choosing a new phone plan",
    "planning a volunteering day", "starting a podcast", "planning a cycling tour",
    "preparing for a marathon nutrition plan", "planning a farmers market stall", "writing a toast for a wedding",
    "planning a staycation", "setting savings goals for the year", "planning a backyard barbecue",
    "teaching a teenager to drive", "planning a first date", "preparing for a camping cook-off",
    "organizing digital photos", "planning a weekly family dinner rotation", "planning a city walking tour",
    "choosing paint colors for a living room", "preparing an emergency kit", "planning a pottery class schedule",
]

USER_NAMES = ["Maya", "Jonas", "Priya", "Luis", "Hannah", "Kenji", "Amara", "Tom", "Sofia", "Daniel", "Leila",
              "Marcus", "Ines", "Oliver", "Chloe", "Ravi", "Grace", "Mateo", "Zoe", "Ben", "Nadia", "Sam"]

DRAFT_TYPES = [
    "a text message to a friend", "an email to a landlord", "a birthday card note", "a short wedding toast",
    "a product review", "a short professional bio", "the opening paragraph of a cover letter", "an apology note",
    "an event invitation", "a social media post", "a voicemail greeting", "a meeting reminder for coworkers",
    "a thank-you note to a teacher", "a note to a neighbor", "a short complaint to a customer service team",
    "a lost-pet flyer", "an out-of-office message", "a toast for a retirement party",
    "a message to a group chat about weekend plans", "a short description for a used item listing",
]

# More topics / drafts for diversity at full scale (instruction rounds >= extra_lists_from_round).
EXTRA_DOMAINS = [
    "choosing a first car", "training a new puppy", "planning a wedding shower", "fixing a slow home wifi",
    "learning basic Spanish for a trip", "organizing a closet", "setting up a fish tank", "picking a running shoe",
    "planning a camping trip with kids", "writing a speech for a school event", "budgeting for groceries",
    "choosing a gym membership", "planning a surprise anniversary dinner", "repainting a bedroom",
    "starting a podcast", "preparing for a driving test", "decluttering before a move", "hosting a board game night",
    "choosing houseplants for low light", "planning a family reunion", "learning to bake bread",
    "getting ready for a marathon", "planning a beach vacation", "buying a used bike", "setting up a home gym",
    "studying for a history exam", "planning a kid's science fair project", "organizing a book club",
    "renting a first apartment", "planning a hiking route", "choosing a laptop for work", "making a holiday card list",
    "caring for an elderly parent's schedule", "planning a garden for summer vegetables", "booking a dentist visit",
    "learning to swim as an adult", "planning a picnic", "throwing a retirement party", "fixing a squeaky door",
    "planning a ski weekend", "choosing a daycare", "organizing a charity bake sale", "planning a home office move",
    "learning photography basics", "preparing a resume for a career change", "planning meals for a diabetic relative",
    "choosing a phone plan for a family", "planning a road trip with a dog", "training for a cycling event",
    "redecorating a living room on a budget", "planning a karaoke night", "choosing a winter coat",
    "planning a first trip abroad", "setting a monthly savings plan", "organizing a team offsite",
    "learning to play chess", "planning a kid's soccer carpool", "cooking for a vegan guest",
    "preparing an emergency kit", "planning a museum day", "choosing a mattress", "setting up a smart home",
]
EXTRA_DRAFTS = [
    "a text to a babysitter with instructions", "a short note to a coworker covering a shift",
    "a reminder message for a book club", "a short speech opening for a school event", "a caption for a photo album",
    "a message to a landlord about a repair", "a note for a pet sitter", "a short toast for a birthday dinner",
    "a message to cancel an appointment", "a short welcome message for new neighbors",
]

# --------------------------------------------------------------------------------------------------------------
# Standing rules of `retention` conversations, with mechanical checkers
# --------------------------------------------------------------------------------------------------------------
# Each rule is a user instruction that stays in force for every later reply until revoked, authored from general
# instruction-following practice for voice assistants. A rule with a checker is verified in code on every reply it
# governs (reference turns at the gate, student answers before the judge), because LLM judges are lenient on
# counting and word bans; the others are left to the judge.

PERSONAS = ["a cheerful pirate", "a calm meditation coach", "an excited sports commentator", "a polite old-fashioned "
            "butler", "a friendly kindergarten teacher", "a laid-back surfer", "a dramatic theater actor"]
PREFERENCES = ["vegetarian", "on a tight budget", "allergic to peanuts", "not able to drive", "afraid of heights",
               "trying to avoid caffeine", "working night shifts", "traveling with a toddler"]
BAN_WORDS = ["great", "basically", "definitely", "awesome", "honestly", "perfect", "absolutely"]
SIGN_OFFS = ["Talk soon.", "Hope that helps.", "Over and out.", "Catch you later."]

# id -> (spoken statement template, keyword regex that must appear in the stating user turn, conflicts)
RULES = {
    "max_words": ("keep every answer under {n} words", r"{n}|{n_word}", {"two_sentences"}),
    "two_sentences": ("answer in exactly two sentences", r"two sentences", {"max_words", "no_lists"}),
    "end_question": ("end every reply with a short question back to me", r"question", {"sign_off"}),
    "start_name": ("start every reply by saying my name, {name}", r"{name}", set()),
    "no_digits": ("say numbers as words and never use digits", r"digit|numbers? as words|spell", {"time_24h"}),
    "ban_word": ('never use the word "{w}"', r"{w}", set()),
    "sign_off": ('finish every answer with the words "{s}"', r"{s_core}", {"end_question"}),
    "no_lists": ("don't use lists or bullet points, just talk in plain sentences", r"list|bullet", {"two_sentences"}),
    "one_suggestion": ("only give me one suggestion at a time", r"one", set()),
    "metric": ("always use metric units", r"metric|kilo|celsius", set()),
    "persona": ("talk like {p} the whole time", r"{p_core}", set()),
    "preference": ("remember I'm {x}, so keep that in mind for everything you suggest", r"{x_core}", set()),
    "yes_no_first": ("when I ask a yes-or-no question, start your answer with yes or no", r"yes", set()),
    "time_24h": ("use the twenty-four-hour clock whenever you mention a time", r"twenty-four|24", {"no_digits"}),
    "no_exclaim": ("don't use any exclamation marks, keep it calm", r"exclamation", set()),
}
NUM_WORDS = {20: "twenty", 25: "twenty-five", 30: "thirty", 35: "thirty-five", 40: "forty", 50: "fifty"}
IMPERIAL = re.compile(r"\b(miles?|mph|pounds?|lbs?|feet|foot|inch(es)?|ounces?|oz|fahrenheit|gallons?|yards?)\b|°\s*F",
                      re.I)
LIST_LINE = re.compile(r"(^|\n)\s*([-*•]|\d+[.)])\s+")


def instantiate(rid: str, rng: random.Random, user_name: str) -> dict[str, Any]:
    """A concrete rule dict: id, params, the spoken statement and the keyword the stating turn must contain."""
    say, kw, _ = RULES[rid]
    p: dict[str, Any] = {"name": user_name}
    if rid == "max_words":
        p["n"] = rng.choice([25, 30, 40])
        p["n_word"] = NUM_WORDS[p["n"]]
    elif rid == "ban_word":
        p["w"] = rng.choice(BAN_WORDS)
    elif rid == "sign_off":
        p["s"] = rng.choice(SIGN_OFFS)
        p["s_core"] = re.escape(p["s"].rstrip(".").split()[0])
    elif rid == "persona":
        p["p"] = rng.choice(PERSONAS)
        p["p_core"] = p["p"].split()[-1]
    elif rid == "preference":
        p["x"] = rng.choice(PREFERENCES)
        p["x_core"] = re.findall(r"[a-z]+", p["x"])[-1]
    return {"id": rid, "params": p, "say": say.format(**p), "keyword": kw.format(**p)}


def compatible(rid: str, chosen: list[str]) -> bool:
    return rid not in chosen and not any(rid in RULES[c][2] or c in RULES[rid][2] for c in chosen)


def sentences(text: str) -> int:
    parts = [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if re.search(r"[A-Za-z]", s)]
    return len(parts)


def check_rule(rule: dict[str, Any], answer: str) -> bool | None:
    """True / False for a mechanically checkable rule, None when only the judge can decide."""
    a = (answer or "").strip()
    tail = a.rstrip(" \"'”’)]")
    rid, p = rule["id"], rule["params"]
    if rid == "max_words":
        return len(re.findall(r"[A-Za-z0-9']+", a)) < p["n"]
    if rid == "two_sentences":
        return sentences(a) == 2
    if rid == "end_question":
        return tail.endswith("?")
    if rid == "start_name":
        return bool(re.match(r"^\W*" + re.escape(p["name"]) + r"\b", a, re.I))
    if rid == "no_digits":
        return not re.search(r"\d", a)
    if rid == "ban_word":
        return not re.search(r"\b" + re.escape(p["w"]) + r"\b", a, re.I)
    if rid == "sign_off":
        return tail.lower().endswith(p["s"].rstrip(".").lower()) or tail.lower().endswith(p["s"].lower())
    if rid == "no_lists":
        return not LIST_LINE.search(a)
    if rid == "metric":
        return not IMPERIAL.search(a)
    if rid == "time_24h":
        return not re.search(r"\b\d{1,2}(:\d\d)?\s*(a\.?m\.?|p\.?m\.?)(?=\W|$)", a, re.I)
    if rid == "no_exclaim":
        return "!" not in a
    return None


def active_rules(spec: dict[str, Any], turn: int) -> list[dict[str, Any]]:
    """Rules in force for the reply to user turn `turn` (0-based): stated at or before it and not revoked."""
    out = []
    for r in spec.get("rules", []):
        if r["turn"] <= turn and (r.get("revoked_at") is None or r["revoked_at"] > turn):
            out.append(r)
    return out


# --------------------------------------------------------------------------------------------------------------
# Instruction-conversation specs
# --------------------------------------------------------------------------------------------------------------

# Type -> the spoken-interaction axis it targets.
TYPES = {
    "retention": "INSTRUCTION_RETENTION",
    "voice_editing": "VOICE_EDITING",
    "inference_memory": "INFERENCE_MEMORY",
    "voice_repair": "VOICE_EDITING",
    "implicit_memory": "INFERENCE_MEMORY",
    "ambient_memory": "INFERENCE_MEMORY",
}
TURN_WEIGHTS = {2: 8, 3: 25, 4: 30, 5: 22, 6: 15}
MIN_TURNS = {"retention": 2, "voice_editing": 3, "inference_memory": 3, "voice_repair": 3, "implicit_memory": 3,
             "ambient_memory": 3}
# voice_repair: spontaneous speech repairs, backtracking and edits that span turns; the reply must act on the
# user's final intent and keep unedited items.
REPAIR_KINDS = [
    "a number corrected mid-sentence (like 'four, hmm no, six')",
    "a day, date or time corrected mid-sentence",
    "a name, place or brand corrected mid-sentence",
    "an item retracted mid-sentence (like 'and some milk, oh never mind, no milk')",
    "one item swapped for another mid-sentence (like 'apples, sorry, I mean pears')",
    "a false start: the speaker abandons the first request and restarts with a different one",
    "two corrections in a row that end on the first value (like 'three, no four, actually three is fine')",
    "a correction of one element of a longer list while the rest stays unchanged",
    "a unit or quantity type corrected mid-sentence (like 'two pounds, I mean two kilos')",
    "a correction that changes who something is for or who is coming",
]
CROSS_EDITS = ["explicit: the user says they are changing what they said in an earlier turn",
               "implicit: the user just states the new value as if it had always been so, which contradicts the "
               "earlier turn; the newer statement wins"]
DETAIL_KINDS = ["a food allergy or diet", "a tight budget", "a physical limitation (knee injury, can't climb "
                "stairs, ...)", "young children and their ages", "a pet", "living in a small apartment",
                "a fixed schedule constraint (works nights, picks kids up at 3, ...)", "where they live and its "
                "climate", "a strong dislike (hates crowds, can't stand spicy food, ...)", "an upcoming event",
                "not owning a car", "being a beginner at something", "a medical condition (gets migraines, "
                "lactose intolerant, ...)"]
EDIT_OPS = [
    "replace a person's name in it", "change a day, date or time in it", "delete one specific sentence",
    "add one sentence at the end about something specific", "make the tone more formal",
    "make it warmer and more casual", "shorten it to about half its length",
    "replace one word everywhere it appears", "move the last sentence to the beginning",
    "undo the previous change", "fix a detail the user got wrong while dictating", "change the sign-off",
    "change one number in it", "add a short polite request at the end",
]
EDIT_QUERIES = ["ask to hear the whole current version read back", "ask what the second sentence says now",
                "ask which changes have been made so far"]
FACT_KINDS = ["a clock time", "a duration", "a person's name and one thing about them", "a quantity",
              "a price", "a weekday or date", "a place", "a distance or travel time"]
FINAL_QUESTIONS = [
    "time arithmetic (when to leave, when something ends, how long until)",
    "which person or option satisfies all the mentioned constraints",
    "a count or total over things mentioned in different turns",
    "a comparison between two things mentioned in different turns",
    "spotting a conflict between two plans mentioned in different turns",
]


def instruction_rng(seed: int, name: str) -> random.Random:
    """Deterministic random stream per named spec stream (sha1 of `seed:name`)."""
    return random.Random(int(hashlib.sha1(f"{seed}:{name}".encode()).hexdigest()[:12], 16))


def pick_turns(rng: random.Random, kind: str) -> int:
    while True:
        n = rng.choices(list(TURN_WEIGHTS), weights=list(TURN_WEIGHTS.values()))[0]
        if n >= MIN_TURNS[kind]:
            return n


def retention_plan(rng: random.Random, n: int, name: str) -> dict[str, Any]:
    chosen: list[dict[str, Any]] = []
    for _ in range(rng.choice([1, 1, 2])):
        rid = rng.choice([r for r in RULES if compatible(r, [c["id"] for c in chosen])])
        chosen.append({**instantiate(rid, rng, name), "turn": 0, "revoked_at": None})
    event = None
    if n >= 3:
        roll = rng.random()
        if roll < 0.3:
            rid = rng.choice([r for r in RULES if compatible(r, [c["id"] for c in chosen])])
            m = rng.randint(1, n - 2)
            chosen.append({**instantiate(rid, rng, name), "turn": m, "revoked_at": None})
            event = {"kind": "add", "turn": m, "rule": rid}
        elif roll < 0.5 and len(chosen) == 2:
            m = rng.randint(1, n - 2)
            chosen[1]["revoked_at"] = m
            event = {"kind": "revoke", "turn": m, "rule": chosen[1]["id"]}
    tempt = sorted(rng.sample(range(1, n), k=min(n - 1, max(1, (n - 1) // 2 + 1)))) if n > 1 else []
    return {"rules": chosen, "event": event, "tempt_turns": tempt}


def instruction_specs(rounds: list[dict[str, Any]], seed: int, extra_from: int,
                      ambient_bank: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """All instruction-conversation specs of the configured rounds (deterministic; one stream per type and round).

    `ambient_memory` specs draw their background clip from `ambient_bank` (in bank order).
    """
    rows: list[dict[str, Any]] = []
    for entry in rounds:
        rnd = int(entry["round"])
        tag = "" if rnd == 1 else f"r{rnd}_"
        domains = DOMAINS + (EXTRA_DOMAINS if rnd >= extra_from else [])
        drafts = DRAFT_TYPES + (EXTRA_DRAFTS if rnd >= extra_from else [])
        for kind, count in entry["counts"].items():
            if kind not in TYPES:
                raise KeyError(f"unknown instruction conversation type {kind!r} (known: {sorted(TYPES)})")
            if kind == "ambient_memory" and count and not ambient_bank:
                raise ValueError("ambient_memory specs need the ambient bank (sources.audio_only.clotho_dir)")
            rng = instruction_rng(seed, f"specs:{kind}" + (f":r{rnd}" if rnd > 1 else ""))
            for i in range(int(count)):
                n = pick_turns(rng, kind)
                name = rng.choice(USER_NAMES)
                spec: dict[str, Any] = {
                    "id": f"ai_{kind}_{tag}{i:04d}", "type": kind, "round": rnd, "axis": TYPES[kind],
                    "n_user_turns": n, "domain": rng.choice(domains), "user_name": name,
                    "system": rng.choice(SYSTEM_PROMPTS) if rng.random() < SYSTEM_SHARE else ""}
                if kind == "retention":
                    spec.update(retention_plan(rng, n, name))
                elif kind == "voice_editing":
                    spec["draft_type"] = rng.choice(drafts)
                    ops: list[str] = []
                    for t in range(1, n):
                        pool = EDIT_QUERIES if (t < n - 1 and rng.random() < 0.2) else EDIT_OPS
                        op = rng.choice(pool)
                        if op == "undo the previous change" and (t == 1 or ops[-1] in EDIT_QUERIES):
                            op = rng.choice([o for o in EDIT_OPS if o != op])
                        ops.append(op)
                    spec["ops"] = ops
                    spec["final_readback"] = rng.random() < 0.7
                elif kind == "voice_repair":
                    rep = {str(n - 1)} if rng.random() < 0.75 else set()
                    for t in range(n - 1):
                        if rng.random() < 0.4:
                            rep.add(str(t))
                    if not rep:
                        rep.add(str(rng.randrange(n)))
                    spec["repairs"] = {t: rng.choice(REPAIR_KINDS) for t in sorted(rep, key=int)}
                    if rng.random() < 0.6:
                        m = rng.randint(1, n - 1)
                        spec["cross_edit"] = {"turn": m, "kind": rng.choice(CROSS_EDITS)}
                elif kind == "implicit_memory":
                    spec["detail_kinds"] = rng.sample(DETAIL_KINDS, k=rng.choice([2, 2, 3]))
                elif kind == "ambient_memory":
                    clip = rng.choice(ambient_bank)
                    spec["ambient"] = {"turn": rng.choice([0, 0, 1]) if n > 3 else 0, "clip": clip["clip"],
                                       "wav": clip["wav"], "caption": clip["caption"], "category": clip["category"]}
                else:  # inference_memory
                    spec["fact_kinds"] = rng.sample(FACT_KINDS, k=3)
                    spec["final_question"] = rng.choice(FINAL_QUESTIONS)
                    spec["with_correction"] = rng.random() < 0.4
                rows.append(spec)
    return rows


# --------------------------------------------------------------------------------------------------------------
# Ambient-sound bank (ambient_memory) and the turn mixer
# --------------------------------------------------------------------------------------------------------------
# Audio-cue gated memory: context never spoken but present in the acoustic environment. User turns are clean TTS,
# so the cue is a public environmental-sound clip (Clotho, train split) whose captions name an everyday,
# decision-relevant sound category.

AMBIENT_SR = 16000
AMBIENT_CATEGORIES = {
    "rain": r"\brain(ing|drops|fall)?\b",
    "thunder": r"\bthunder",
    "wind": r"\bwind(y)?\b|\bgust",
    "traffic": r"\btraffic\b|\bcars? (pass|driv|zoom)|\bhonk",
    "siren": r"\bsiren",
    "crowd": r"\bcrowd\b|\bpeople (talk|chatter)|\bchatter",
    "construction": r"\bconstruction\b|\bjackhammer|\bdrill(ing)?\b|\bhammer(ing)?\b",
    "baby": r"\bbaby\b|\binfant\b|\btoddler\b",
    "dog": r"\bdogs? bark|\bbarking\b",
    "birds": r"\bbirds? (chirp|sing|tweet)|\bchirping\b",
    "waves": r"\bwaves?\b.*\b(shore|beach|crash)|\bocean\b|\bsurf\b",
    "kitchen": r"\bsizzl|\bfrying\b|\bboiling\b|\bkettle\b",
    "train": r"\btrain\b|\brailway\b|\bsubway\b",
    "water_running": r"\bfaucet\b|\bshower\b|\bwater (running|flowing) (from|in) a",
    "typing": r"\btyping\b|\bkeyboard\b",
    "fire_crackling": r"\bcrackl.*\bfire\b|\bfire\b.*\bcrackl|\bfireplace\b|\bcampfire\b",
}
# Mixing of the ambient turn (step 5): 1.0 s of the sound alone, the TTS speech over it, 0.6 s tail; ambient RMS
# 0.35 x speech RMS (about -9 dB); 16 kHz mono; peak-limited to 0.98.
AMBIENT_MIX = {"lead_s": 1.0, "tail_s": 0.6, "relative_rms": 0.35}


def _exclude_names(path: str) -> set[str]:
    if not path:
        return set()
    text = Path(path).read_text(encoding="utf-8")
    try:
        value = json.loads(text)
        return {str(x) for x in value}
    except json.JSONDecodeError:
        return {line.strip() for line in text.splitlines() if line.strip()}


def build_ambient_bank(clotho_dir: str, out_dir: Path, per_category: int, exclude: set[str]) -> list[dict[str, Any]]:
    """Pick Clotho train clips (>= 6 s, 16 kHz, audible) per category; write wavs + `ambient_bank.jsonl`."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    (out_dir / "wavs").mkdir(parents=True, exist_ok=True)
    per_cat: collections.Counter = collections.Counter()
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(f"{clotho_dir}/train-*.parquet")):
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            for r in pf.read_row_group(rg).to_pylist():
                caps = [r.get(f"caption_{i}") or "" for i in range(1, 6)]
                text = " ".join(caps).lower()
                cat = next((c for c, pat in AMBIENT_CATEGORIES.items() if re.search(pat, text)), None)
                if cat is None or per_cat[cat] >= per_category:
                    continue
                stem = os.path.splitext(os.path.basename(r["file_name"]))[0]
                if stem in exclude or os.path.basename(r["file_name"]) in exclude:
                    continue
                wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                if sr != AMBIENT_SR or len(wav) < 6 * AMBIENT_SR or float(np.sqrt(np.mean(wav ** 2))) < 1e-3:
                    continue
                clip = f"clotho_{len(rows):04d}"
                out = out_dir / "wavs" / f"{clip}.wav"
                sf.write(str(out), wav.astype(np.float32), AMBIENT_SR)
                cap = next((c for c in caps if re.search(AMBIENT_CATEGORIES[cat], c.lower())), caps[0])
                rows.append({"clip": clip, "wav": str(out), "category": cat, "caption": cap.strip(),
                             "source_file": r["file_name"], "duration_s": round(len(wav) / AMBIENT_SR, 2)})
                per_cat[cat] += 1
    write_jsonl(out_dir / "ambient_bank.jsonl", rows)
    return rows


def mix_ambient(speech_wav: str, ambient_wav: str, out_wav: str, lead_s: float = 1.0, tail_s: float = 0.6,
                rel: float = 0.35) -> float:
    """Write 16 kHz mono speech-over-ambient to `out_wav` (step 5, ambient turn); returns the duration in seconds."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    sp, sr = sf.read(speech_wav)
    if sp.ndim == 2:
        sp = sp.mean(axis=1)
    if sr != AMBIENT_SR:
        g = np.gcd(int(sr), AMBIENT_SR)
        sp = resample_poly(sp, AMBIENT_SR // g, int(sr) // g)
    amb, _ = sf.read(ambient_wav)
    if amb.ndim == 2:
        amb = amb.mean(axis=1)
    n = int(lead_s * AMBIENT_SR) + len(sp) + int(tail_s * AMBIENT_SR)
    reps = int(np.ceil(n / len(amb)))
    amb = np.tile(amb, reps)[:n]

    def rms(x: Any) -> float:
        return float(np.sqrt(np.mean(x ** 2)) + 1e-9)

    amb = amb * (rel * rms(sp) / rms(amb))
    out = amb.copy()
    out[int(lead_s * AMBIENT_SR): int(lead_s * AMBIENT_SR) + len(sp)] += sp
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out * (0.98 / peak)
    os.makedirs(os.path.dirname(out_wav) or ".", exist_ok=True)
    sf.write(out_wav, out.astype(np.float32), AMBIENT_SR)
    return n / AMBIENT_SR


# --------------------------------------------------------------------------------------------------------------
# Instruction-conversation writer
# --------------------------------------------------------------------------------------------------------------

SCHEMA = """{"turns": [{"user": "...", "assistant": "...", "checks": ["...", "..."]%s}, ...]%s}"""


def name_note(s: dict[str, Any]) -> str:
    """The user's name is revealed only when a rule needs it.

    With the name in the brief, the writer often made the assistant use a name the user had not said yet.
    """
    if any(r["id"] == "start_name" for r in s.get("rules", [])):
        return f"The user's name is {s['user_name']}; the user says it when stating the instruction."
    return "The user's name never comes up; the assistant never addresses the user by name."


def type_brief(s: dict[str, Any]) -> tuple[str, str, str]:
    """The type-specific brief plus the extra per-turn and top-level schema fields the writer must fill."""
    n = s["n_user_turns"]
    head = (f"Write a conversation with EXACTLY {n} user turns, each followed by one assistant reply. "
            f"Topic area: {s['domain']}. " + name_note(s) + "\n")
    if s["type"] == "retention":
        lines = ["Type: standing instructions the assistant must keep following in every later reply."]
        for r in s["rules"]:
            lines.append(f"- In user turn {r['turn'] + 1}, the user asks the assistant to: {r['say']}. Phrase it "
                         "naturally in the user's own words but keep the key value exact"
                         + (f"; in user turn {r['revoked_at'] + 1} the user says this rule no longer applies"
                            if r.get("revoked_at") is not None else "") + ".")
        lines.append("- Every assistant reply after the instruction is stated must obey it, until it is revoked.")
        if s["tempt_turns"]:
            lines.append("- User turns " + ", ".join(str(t + 1) for t in s["tempt_turns"]) + " should make breaking "
                         "an active rule tempting (e.g. ask for many options, a long explanation, numbers, times or "
                         "measurements), while the reference reply still obeys every rule.")
        lines.append("- The other user turns are ordinary follow-up requests in the topic area; at least one turn "
                     "may drift to a related side topic.")
        return head + "\n".join(lines), "", ""
    if s["type"] == "voice_editing":
        ops = "\n".join(f"- User turn {i + 2}: the user asks to {op}." for i, op in enumerate(s["ops"]))
        fin = (" In the last user turn the user also asks to hear the final version, and the reference reads the "
               "whole final text back." if s["final_readback"] else "")
        brief = (f"Type: voice editing of a dictated text. In user turn 1 the user dictates {s['draft_type']} "
                 "(25-60 words, spoken naturally, possibly with a filler or a self-correction) and asks the "
                 "assistant to take it down and read it back cleaned up. The assistant's reply contains the "
                 "cleaned-up text.\n" + ops + "\n- The draft is a short spoken-style message in one paragraph (no "
                 "subject line, no line breaks).\n- After each edit, the reference reply applies the change and "
                 "reads back the updated text (or the requested part). Edits accumulate; nothing else changes. "
                 "An undo restores the text from before the previous change. Each edit request must be specific "
                 "enough that there is one obvious result (say which word, number, sentence or name)." + fin +
                 "\n- Add to EVERY turn, including the last, a field \"current_text\" holding the full draft text "
                 "after that turn.")
        return head + brief, ', "current_text": "..."', ""
    if s["type"] == "voice_repair":
        lines = ["Type: the user talks naturally and corrects themselves while speaking (speech repairs, "
                 "backtracking), and may revise an earlier detail in a later turn. The assistant must act on what "
                 "the user FINALLY means: use corrected values, drop retracted items, keep everything the user did "
                 "not change.",
                 "- Write every self-correction into the user's words exactly as it would be spoken, with fillers "
                 "and restarts (\"..., four, hmm, no, six ...\", \"..., sorry, I mean ...\", \"..., oh never mind, "
                 "skip that\", \"..., wait, actually ...\")."]
        for t, kind in sorted(s["repairs"].items(), key=lambda x: int(x[0])):
            lines.append(f"- User turn {int(t) + 1} contains {kind}.")
        ce = s.get("cross_edit")
        if ce:
            lines.append(f"- In user turn {ce['turn'] + 1} the user revises a detail they gave in an earlier turn "
                         f"({ce['kind']}).")
        lines += ["- Each user turn gives the assistant ONE small concrete thing to do (a short list, a booking "
                  "summary, a short message, a calculation, one recommendation) whose details depend on the "
                  "corrections; the final user turn asks for something that depends on the final values of several "
                  "details. Keep every user turn at most 55 words, corrections included.",
                  "- Every assistant reply fully DOES what was asked in that turn (gives the actual list, numbers, "
                  "summary or message, in at most 90 words), never just acknowledges or promises. It simply uses the "
                  "final values and does not lecture about the corrections.",
                  "- Add to EVERY turn a field \"final_intent\": one sentence with what the user finally wants in "
                  "that turn, after all corrections, with the final values. Checks must name the corrected values "
                  "and say which retracted values must NOT be used."]
        return head + "\n".join(lines), ', "final_intent": "..."', ""
    if s["type"] == "implicit_memory":
        brief = (f"Type: implicit use of earlier personal details. In user turns 1 to {n - 1}, the user mentions in "
                 f"passing, while talking about something else, details of these kinds: "
                 f"{', '.join(s['detail_kinds'])}, plus one irrelevant detail. Spread them over different turns.\n"
                 f"- User turn {n} asks for a recommendation, plan or choice in the topic area that should respect "
                 "those details, but it does NOT mention or hint at them.\n- The reference reply respects them "
                 "naturally (it may briefly say why). Earlier replies fully answer what the user asked in that turn "
                 "(concrete, at most 90 words) and do not need to comment on the passing details; their checks only "
                 "cover what that turn asked.\n- Keep every user turn at most 55 words.\n"
                 "- Add a top-level field \"must_account_for\": the earlier details the final reply must respect "
                 "and how.")
        return head + brief, "", ', "must_account_for": "..."'
    if s["type"] == "ambient_memory":
        a = s["ambient"]
        brief = (f"Type: a background sound the user never mentions. While the user speaks user turn {a['turn'] + 1}, "
                 f"this sound is clearly audible where they are: \"{a['caption']}\" ({a['category']}). Nobody ever "
                 "mentions or reacts to the sound in the conversation text; it is only heard.\n"
                 f"- User turn {n} asks for advice or a decision where a sensible assistant who heard that "
                 "background would take it into account (pick a request for which this kind of sound clearly "
                 "matters: weather for going out, noise for a call or sleep, a baby for timing, traffic for a route, "
                 "a dog for a visitor, ...). The user does not hint at the sound.\n- The reference reply takes the "
                 "sound into account naturally (\"since it sounded like ... where you are, ...\"). Other turns are "
                 "ordinary conversation in the topic area and never refer to the sound.\n"
                 "- Add a top-level field \"must_account_for\": how the background sound should shape the final "
                 "reply.")
        return head + brief, "", ', "must_account_for": "..."'
    brief = (f"Type: remembering and combining details mentioned earlier. In user turns 1 to {n - 1}, the user "
             f"mentions, in passing while talking about something else, facts of these kinds: "
             f"{', '.join(s['fact_kinds'])}, plus one distractor detail that is irrelevant to the final question."
             + (" In one middle turn the user corrects one earlier fact (\"actually, it's ... not ...\")."
                if s["with_correction"] else "") +
             f"\n- The facts must be spread over different turns, never all in one turn.\n- User turn {n} asks a "
             f"question that requires {s['final_question']}, using two or three of the earlier facts (after any "
             "correction). The question must have exactly one correct answer that follows from the stated facts; the "
             "reference reply gives it with one short line of reasoning.\n"
             "- Add a top-level field \"answer_key\": the short correct answer to the final question.")
    return head + brief, "", ', "answer_key": "..."'


def writer_prompt(s: dict[str, Any]) -> str:
    brief, turn_extra, top_extra = type_brief(s)
    return brief + "\n\nOutput JSON schema:\n" + SCHEMA % (turn_extra, top_extra)


def parse_json_object(text: str) -> Any:
    """First balanced top-level JSON object in `text` (string-aware; tolerates code fences / prose), or None."""
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M)
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str, esc = True, False
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def validate_written(s: dict[str, Any], obj: Any) -> str | None:
    """Structural check of a written conversation; returns the failure reason or None."""
    if not isinstance(obj, dict) or not isinstance(obj.get("turns"), list):
        return "not_json"
    turns = obj["turns"]
    if len(turns) != s["n_user_turns"]:
        return "turn_count"
    for t in turns:
        if not isinstance(t, dict) or not str(t.get("user", "")).strip() or not str(t.get("assistant", "")).strip():
            return "empty_turn"
        if not isinstance(t.get("checks"), list) or not t["checks"]:
            return "no_checks"
        if s["type"] == "voice_editing" and not str(t.get("current_text", "")).strip():
            return "no_current_text"
    if s["type"] == "inference_memory" and not str(obj.get("answer_key", "")).strip():
        return "no_answer_key"
    if s["type"] == "voice_repair" and not all(str(t.get("final_intent", "")).strip() for t in turns):
        return "no_final_intent"
    if s["type"] in ("implicit_memory", "ambient_memory") and not str(obj.get("must_account_for", "")).strip():
        return "no_must_account_for"
    return None


def write_conversation(chat: Callable[..., str], s: dict[str, Any]) -> dict[str, Any]:
    """Write one spec; an unparseable or invalid result is retried once at a higher temperature."""
    err, obj = None, None
    messages = [{"role": "system", "content": load_prompt("step2_audio_only_writer_system")},
                {"role": "user", "content": writer_prompt(s)}]
    for attempt, temp in enumerate(WRITER_TEMPERATURES):
        try:
            obj = parse_json_object(chat(messages, temperature=temp, max_tokens=WRITER_MAX_TOKENS))
            err = validate_written(s, obj)
        except Exception as e:  # noqa: BLE001 - a failed call is retried once, then recorded
            err = f"call_error:{type(e).__name__}"
        if err is None:
            return {"id": s["id"], "status": "ok", "attempt": attempt, "conv": obj}
    return {"id": s["id"], "status": err, "attempt": 1, "conv": obj}


# --------------------------------------------------------------------------------------------------------------
# Authored dialogues: specs
# --------------------------------------------------------------------------------------------------------------

DIALOGUE_TURN_WEIGHTS = {3: 20, 4: 22, 5: 20, 6: 15, 7: 12, 8: 11}
DIALOGUE_MIN_WORDS = {"retention": 15, "editing": 25, "state": 15, "correction": 12, "oasst2": 20}
# Category -> conversation type (the QA skill, see data_gen.tasks.AUDIO_ONLY_FAMILY).
DIALOGUE_SKILL = {"retention": "mt_retention", "editing": "mt_editing", "state": "mt_state",
                  "correction": "mt_correction", "oasst2": "open_ended"}

RETENTION_CONSTRAINTS = [
    "answer every reply as exactly three bullet points",
    "keep every reply under forty words",
    "end every reply with a short follow-up question",
    "never mention prices or costs in any reply",
    "never use the word 'great' in any reply",
    "always reply in the voice of a calm, formal butler",
    "always give measurements in metric units only",
    "start every reply with the user's first name",
    "use numbered steps whenever giving instructions",
    "explain everything as if talking to a ten-year-old, with no jargon",
    "always include one safety tip at the end of each reply",
    "spell out every number in words instead of digits",
    "always remember the user is vegetarian when suggesting food",
    "always remember the user has a strict budget they stated and stay within it",
    "always reply in exactly two sentences",
    "always mention which option is the cheapest when comparing things",
    "never recommend anything that requires a car, because the user does not drive",
    "always remember the user is allergic to nuts",
    "always give exactly one recommendation, never a list of options",
    "always answer with the most important point first, then at most two supporting details",
]
DIALOGUE_EDIT_OPS = [
    "make it shorter", "make it more formal", "make it more casual and warm", "change a date or time in it",
    "change a name in it", "add one sentence about something specific", "remove one specific part",
    "rewrite only the second sentence", "change the closing or sign-off", "replace one word everywhere it appears",
    "move one sentence to the end", "add a polite request at the end", "make the opening more enthusiastic",
    "split one long sentence into two", "remove an exclamation mark and tone it down",
]
STATE_KINDS = [
    "a shopping list where items are added, removed and quantities change",
    "a packing list for a trip with items added and dropped",
    "a running budget where expenses are added and one is removed",
    "a to-do list with priorities that get reordered",
    "a day-by-day itinerary where activities are moved between days",
    "a score tally for a family game across several rounds",
    "a recipe being scaled up or down with ingredient amounts",
    "a guest list with RSVPs coming in and some cancelling",
    "a weekly meal plan where meals get swapped",
    "a workout log of sets and reps that accumulates",
    "a reading list with books added, finished and removed",
    "a savings tracker with deposits and one withdrawal",
    "a seating plan for a dinner table that changes",
    "a list of chores assigned to family members that get reassigned",
]
CORRECTION_KINDS = [
    "the user gives a detail (a time, date, number or name) and later corrects it",
    "the user gives two details and later corrects one of them, then changes their mind once more",
    "the user mis-states something the assistant said earlier; the assistant should politely restate the correct "
    "fact",
    "the user pushes back on a correct factual answer with a wrong claim; the assistant should stay polite but "
    "keep the correct fact",
    "the user changes a preference (for example a cuisine, color or destination) partway through",
    "the user corrects a quantity in a calculation the assistant did, and the result must be recomputed",
]


def dialogue_rng(seed: int, *parts: Any) -> random.Random:
    """Independent random stream seeded from SHA-256 of `(seed, *parts)`."""
    d = hashlib.sha256("|".join((str(seed),) + tuple(str(p) for p in parts)).encode()).digest()
    return random.Random(int.from_bytes(d[:16], "big"))


def _dialogue_turns(rng: random.Random) -> int:
    ks = list(DIALOGUE_TURN_WEIGHTS)
    return rng.choices(ks, weights=[DIALOGUE_TURN_WEIGHTS[k] for k in ks])[0]


def _dialogue_system(rng: random.Random) -> str | None:
    return None if rng.random() < NO_SYSTEM_SHARE else rng.choice(SYSTEM_PROMPTS)


def synthetic_dialogue_specs(counts: dict[str, int], scale: float, seed: int) -> list[dict[str, Any]]:
    """Specs of the four written-from-scratch categories (one random stream per spec)."""
    specs = []
    for cat in ("retention", "editing", "state", "correction"):
        for i in range(int(counts.get(cat, 0) * scale)):
            rng = dialogue_rng(seed, "spec", cat, i)
            s: dict[str, Any] = {"id": f"mt_{cat}_{i:04d}", "category": cat, "n_user_turns": _dialogue_turns(rng),
                                 "domain": rng.choice(DOMAINS), "user_name": rng.choice(USER_NAMES),
                                 "min_words": DIALOGUE_MIN_WORDS[cat], "system": _dialogue_system(rng)}
            if cat == "retention":
                k = 2 if rng.random() < 0.35 else 1
                s["pattern"] = rng.sample(RETENTION_CONSTRAINTS, k)
            elif cat == "editing":
                s["pattern"] = {"draft": rng.choice(DRAFT_TYPES),
                                "edits": rng.sample(DIALOGUE_EDIT_OPS,
                                                    min(len(DIALOGUE_EDIT_OPS), max(2, s["n_user_turns"] - 1)))}
            elif cat == "state":
                s["pattern"] = rng.choice(STATE_KINDS)
            else:
                s["pattern"] = rng.choice(CORRECTION_KINDS)
            specs.append(s)
    return specs


def oasst2_dialogue_specs(parquet_glob: str, count: int, scale: float, seed: int) -> list[dict[str, Any]]:
    """Rank-0 English OASST2 paths with >= 2 speakable user turns, extended by 1-2 authored turns."""
    import pandas as pd

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(parquet_glob))])
    df = df[(~df.deleted) & (df.lang == "en") & (df.review_result != False)]  # noqa: E712
    kids: dict[str, list[Any]] = collections.defaultdict(list)
    for r in df.itertuples():
        if isinstance(r.parent_id, str):
            kids[r.parent_id].append(r)
    roots = df[df.parent_id.isna() & (df.role == "prompter")]
    bad = re.compile(r"```|https?://|www\.|\|.*\||open ?assistant|laion|\bas an ai\b", re.I)

    def speakable_user(t: str) -> bool:
        return 3 <= len(t.split()) <= 45 and not bad.search(t) and "\n\n" not in t.strip()

    def ok_assistant(t: str) -> bool:
        return 5 <= len(t.split()) <= 220 and not bad.search(t)

    paths = []
    for root in roots.itertuples():
        path, node = [root], root
        while True:
            asst = [k for k in kids.get(node.message_id, []) if k.role == "assistant" and k.rank == 0]
            if not asst:
                break
            path.append(asst[0])
            users = sorted((k for k in kids.get(asst[0].message_id, []) if k.role == "prompter"),
                           key=lambda k: (-(k.review_count or 0), str(k.created_date)))
            if not users:
                break
            path.append(users[0])
            node = users[0]
        if path[-1].role == "prompter":
            path = path[:-1]
        # Truncate at the first non-speakable user turn or unusable reply.
        clean = []
        for j in range(0, len(path) - 1, 2):
            u, a = path[j], path[j + 1]
            if not speakable_user(u.text) or not ok_assistant(a.text):
                break
            clean.append({"user": u.text.strip(), "assistant": a.text.strip()})
        if len(clean) >= 2:
            paths.append({"tree": root.message_tree_id, "turns": clean[:6]})
    rng = dialogue_rng(seed, "oasst2_pick")
    rng.shuffle(paths)
    specs = []
    for i, p in enumerate(paths[: int(count * scale)]):
        r2 = dialogue_rng(seed, "spec", "oasst2", i)
        extra = 1 if (len(p["turns"]) >= 4 or r2.random() < 0.5) else 2
        specs.append({"id": f"mt_oasst2_{i:04d}", "category": "oasst2",
                      "n_user_turns": len(p["turns"]) + extra, "seed_turns": p["turns"], "extra_turns": extra,
                      "oasst2_tree": p["tree"], "min_words": DIALOGUE_MIN_WORDS["oasst2"],
                      "system": _dialogue_system(r2)})
    return specs


# --------------------------------------------------------------------------------------------------------------
# Authored dialogues: authoring and the cross-model check
# --------------------------------------------------------------------------------------------------------------

MD = re.compile(r"[*#`|<>\[\]{}_~^\\]|https?://|[\U0001F000-\U0001FFFF\u2600-\u27BF]")


def _words(text: str) -> int:
    return len((text or "").split())


def dialogue_prompt(s: dict[str, Any]) -> str:
    if s["category"] == "oasst2":
        hist = "\n\n".join(f"USER: {t['user']}\nASSISTANT: {t['assistant']}" for t in s["seed_turns"])
        return load_prompt("step2_audio_only_dialogue_oasst2").format(
            k=len(s["seed_turns"]), history=hist, extra=s["extra_turns"], min_words=s["min_words"])
    p = s["pattern"]
    body_template = load_prompt(f"step2_audio_only_dialogue_{s['category']}")
    if s["category"] == "retention":
        body = body_template.format(domain=s["domain"], pattern=" AND ".join(p))
    elif s["category"] == "editing":
        body = body_template.format(domain=s["domain"], draft=p["draft"], edits="; ".join(p["edits"]))
    else:
        body = body_template.format(domain=s["domain"], pattern=p)
    return load_prompt("step2_audio_only_dialogue_common").format(
        min_words=s["min_words"], n=s["n_user_turns"], name=s["user_name"], body=body)


def parse_dialogue(text: str, s: dict[str, Any]) -> tuple[list[dict[str, str]] | None, list[str] | None, str | None]:
    """Return (dialogue_turns, requirements, error) for one authored dialogue."""
    text = re.sub(r"\A```(?:json)?|```\Z", "", text.strip()).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, None, "no_json"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, None, "bad_json"
    turns, reqs = obj.get("turns"), obj.get("requirements")
    want = s["extra_turns"] if s["category"] == "oasst2" else s["n_user_turns"]
    if s["category"] == "oasst2" and isinstance(turns, list) and len(turns) == len(s["seed_turns"]) + want:
        turns = turns[-want:]  # the model echoed the seed turns before the new ones
    if not isinstance(turns, list) or len(turns) != want:
        return None, None, "turn_count"
    if not isinstance(reqs, list) or not (2 <= len(reqs) <= 8) or not all(isinstance(x, str) and x for x in reqs):
        return None, None, "requirements"
    out = []
    for t in turns:
        if not isinstance(t, dict) or not isinstance(t.get("user"), str) or not isinstance(t.get("assistant"), str):
            return None, None, "turn_shape"
        u, a = t["user"].strip(), t["assistant"].strip()
        if not (4 <= _words(u) <= 50) or MD.search(u):
            return None, None, "user_turn_style"
        if not a:
            return None, None, "empty_assistant"
        out.append({"user": u, "assistant": a})
    if s["category"] == "oasst2":
        out = s["seed_turns"] + out
    final = out[-1]["assistant"]
    if _words(final) < min(s["min_words"], 8):
        return None, None, "final_too_short"
    if _words(final) > 400 or any(_words(t["assistant"]) > 230 for t in out[:-1]):
        return None, None, "too_long"
    return out, [x.strip() for x in reqs], None


def author_dialogue(chat: Callable[..., str], s: dict[str, Any], seed_shard: int) -> dict[str, Any]:
    """Author one dialogue; an invalid result is retried once with the second temperature and seed."""
    err = "not_run"
    messages = [{"role": "user", "content": dialogue_prompt(s)}]
    for attempt, temp in enumerate(AUTHOR_TEMPERATURES):
        try:
            text = chat(messages, temperature=temp, top_p=AUTHOR_TOP_P, max_tokens=AUTHOR_MAX_TOKENS,
                        seed=1000 * attempt + seed_shard)
            turns, reqs, err = parse_dialogue(text, s)
        except Exception as e:  # noqa: BLE001 - a failed call counts as a failed attempt
            turns, reqs, err = None, None, f"call_error:{type(e).__name__}"
        if err is None:
            return {"id": s["id"], "status": "ok", "attempt": attempt, "turns": turns, "requirements": reqs}
    return {"id": s["id"], "status": err, "attempt": 1}


CHECK_KEYS = ("history_ok", "final_request_ok", "reference_ok", "requirements_ok")


def check_dialogue(chat: Callable[..., str], s: dict[str, Any], authored: dict[str, Any]) -> dict[str, Any]:
    """gpt-oss-20b quality check of one authored dialogue -> {"id", "verdict": ok|drop|error, "check"}."""
    dia = "\n".join(f"USER: {t['user']}\nASSISTANT: {t['assistant']}" for t in authored["turns"])
    prompt = load_prompt("step2_audio_only_dialogue_verify").format(
        category=s["category"], dialogue=dia, requirements="\n".join(f"- {x}" for x in authored["requirements"]))
    try:
        text = chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=CHECK_MAX_TOKENS)
        m = re.search(r"\{.*\}", text, re.S)
        j = json.loads(m.group(0)) if m else {}
    except Exception as e:  # noqa: BLE001
        j = {"error": repr(e)[:200]}
    if not all(x in j for x in CHECK_KEYS):
        verdict = "error"
    else:
        verdict = "ok" if all(bool(j[x]) for x in CHECK_KEYS) else "drop"
    return {"id": s["id"], "verdict": verdict, "check": j}


# --------------------------------------------------------------------------------------------------------------
# QA records
# --------------------------------------------------------------------------------------------------------------

def instruction_record(s: dict[str, Any], conv: dict[str, Any]) -> dict[str, Any]:
    """QA record of one written instruction conversation (whole conversation in meta.turns)."""
    turns = []
    for k, t in enumerate(conv["turns"]):
        turn = {"user": str(t["user"]).strip(), "assistant": str(t["assistant"]).strip(),
                "checks": [str(c) for c in t.get("checks") or []]}
        for key in ("current_text", "final_intent"):
            if str(t.get(key, "")).strip():
                turn[key] = str(t[key]).strip()
        if s["type"] == "retention":
            turn["rules_in_force"] = [{"id": r["id"], "say": r["say"]} for r in active_rules(s, k)]
        if s["type"] == "ambient_memory" and k == s["ambient"]["turn"]:
            turn["ambient_wav"] = s["ambient"]["wav"]
        turns.append(turn)
    # The per-turn reference check (schema, mechanical rules, cross-model judge) of instruction conversations is
    # the step-6 gate; authored dialogues are checked here.
    meta: dict[str, Any] = {"family_source": "instruction_conversation", "system": s.get("system") or "",
                            "turns": turns, "spec": s, "reference_check": "pending"}
    for key in ("answer_key", "must_account_for"):
        if str(conv.get(key, "")).strip():
            meta[key] = str(conv[key]).strip()
    if s["type"] == "ambient_memory":
        meta["ambient"] = {**s["ambient"], "mix": dict(AMBIENT_MIX)}
    return make_qa(DATASET, uid=s["id"], source_id=f"{DATASET}:{s['id']}", skill=s["type"], mode="reactive",
                   question=turns[-1]["user"], answer=turns[-1]["assistant"], question_time_s=0.0,
                   evidence=(0.0, 0.0), generator="audio_only", gt_source="synthetic_verified",
                   required_modality="audio", origin="llm", meta=meta)


def dialogue_record(s: dict[str, Any], authored: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
    """QA record of one authored dialogue that passed the cross-model check."""
    turns = [{"user": t["user"], "assistant": t["assistant"]} for t in authored["turns"]]
    if s["category"] == "oasst2":
        for t in turns[: len(s["seed_turns"])]:
            t["origin"] = "oasst2"
    meta = {"family_source": "multi_turn_dialogue", "system": s.get("system") or "", "turns": turns,
            "requirements": authored["requirements"], "spec": s, "reference_check": "passed",
            "check": check.get("check")}
    return make_qa(DATASET, uid=s["id"], source_id=f"{DATASET}:{s['id']}", skill=DIALOGUE_SKILL[s["category"]],
                   mode="reactive", question=turns[-1]["user"], answer=turns[-1]["assistant"], question_time_s=0.0,
                   evidence=(0.0, 0.0), generator="audio_only", gt_source="synthetic_verified",
                   required_modality="audio", origin="llm", meta=meta)


# --------------------------------------------------------------------------------------------------------------
# Adapter entry points
# --------------------------------------------------------------------------------------------------------------

def sources(ctx: Any) -> list[dict[str, Any]]:
    """Audio-only conversations have no source recordings (records use `audio_only:<conversation id>`)."""
    return []


def _resumable(ctx: Any, name: str, rows: list[dict[str, Any]],
               fn: Callable[[dict[str, Any]], dict[str, Any] | None]) -> dict[str, dict[str, Any]]:
    """Run `fn` over rows not yet in any `<name>*.jsonl` of the working directory; returns id -> result."""
    done: dict[str, dict[str, Any]] = {}
    for path in sorted(ctx.work.glob(f"{name}*.jsonl")):
        for r in read_jsonl(path):
            done[r["id"]] = r
    out = ctx.work / (f"{name}.jsonl" if ctx.num_shards == 1 else f"{name}.shard{ctx.shard}of{ctx.num_shards}.jsonl")
    todo = [r for r in rows if r["id"] not in done]
    for r in resumable_map(todo, "id", out, fn) if todo else []:
        done[r["id"]] = r
    return done


def _ambient_bank(ctx: Any, needed: bool) -> list[dict[str, Any]]:
    path = ctx.work / "ambient" / "ambient_bank.jsonl"
    if path.exists():
        return list(read_jsonl(path))
    if not needed or ctx.dry_run:
        return []
    clotho = ctx.source["clotho_dir"]
    if not clotho:
        raise KeyError("set sources.audio_only.clotho_dir (Clotho train parquet) for ambient_memory conversations")
    rows = build_ambient_bank(clotho, ctx.work / "ambient", int(ctx.params["ambient_per_category"]),
                              _exclude_names(ctx.source["ambient_exclude_basenames"]))
    ctx.log(f"ambient bank: {len(rows)} clips {dict(collections.Counter(r['category'] for r in rows))}")
    return rows


def _dialogue_specs(ctx: Any) -> list[dict[str, Any]]:
    """Dialogue specs, cached per spec configuration (the OASST2 scan is slow)."""
    p = ctx.params
    key = json.dumps([p["dialogue_counts"], p["dialogue_scale"], p["dialogue_seed"], ctx.source["oasst2_glob"]],
                     sort_keys=True)
    path = ctx.work / f"dialogue_specs.{stable_hash(key, n=8)}.jsonl"
    if path.exists():
        return list(read_jsonl(path))
    specs = synthetic_dialogue_specs(p["dialogue_counts"], float(p["dialogue_scale"]), int(p["dialogue_seed"]))
    n_open = int(p["dialogue_counts"].get("oasst2", 0) * float(p["dialogue_scale"]))
    if n_open:
        if not ctx.source["oasst2_glob"] or not glob.glob(ctx.source["oasst2_glob"]):
            if not ctx.dry_run:
                raise FileNotFoundError("sources.audio_only.oasst2_glob must match the OASST2 train parquet files "
                                        "(open-ended dialogues)")
            ctx.log(f"dry run: OASST2 not found, {n_open} open-ended dialogue specs not planned")
        else:
            specs += oasst2_dialogue_specs(ctx.source["oasst2_glob"], int(p["dialogue_counts"]["oasst2"]),
                                           float(p["dialogue_scale"]), int(p["dialogue_seed"]))
    if not ctx.dry_run:
        write_jsonl(path, specs)
    return specs


def generate_qa(ctx: Any) -> list[dict[str, Any]]:
    """Write, author and check this run's share of the audio-only conversations; return their QA records."""
    p = ctx.params
    rounds = p["instruction_rounds"]
    need_bank = any(e["counts"].get("ambient_memory", 0) for e in rounds)
    bank = _ambient_bank(ctx, need_bank)
    if need_bank and not bank and ctx.dry_run:  # dry run before the bank exists: plan the other types only
        rounds = [{**e, "counts": {k: v for k, v in e["counts"].items() if k != "ambient_memory"}} for e in rounds]
        ctx.log("dry run: no ambient bank yet, ambient_memory specs not planned")
    ispecs = instruction_specs(rounds, int(p["instruction_seed"]), int(p["extra_lists_from_round"]), bank)
    dspecs = _dialogue_specs(ctx)
    seed_shard = {s["id"]: i % int(p["dialogue_seed_shards"]) for i, s in enumerate(dspecs)}
    chosen = ctx.select([("instruction", s) for s in ispecs] + [("dialogue", s) for s in dspecs])
    mine_i = [s for kind, s in chosen if kind == "instruction"]
    mine_d = [s for kind, s in chosen if kind == "dialogue"]
    ctx.log(f"specs: {len(ispecs)} instruction {dict(collections.Counter(s['type'] for s in ispecs))}, "
            f"{len(dspecs)} dialogue {dict(collections.Counter(s['category'] for s in dspecs))}; this run "
            f"{len(mine_i)} + {len(mine_d)}")
    if ctx.dry_run:
        ctx.log(f"dry run: would make up to {2 * len(mine_i)} writer calls, {2 * len(mine_d)} author calls and "
                f"{len(mine_d)} check calls")
        return []
    ctx.work.mkdir(parents=True, exist_ok=True)
    write_jsonl(ctx.work / "instruction_specs.jsonl", ispecs)
    writer = ctx.llm(p["writer_role"]).chat
    checker = ctx.llm(p["checker_role"]).chat

    failed: collections.Counter = collections.Counter()

    def author(s: dict[str, Any]) -> dict[str, Any] | None:
        res = author_dialogue(writer, s, seed_shard[s["id"]])
        if res["status"] != "ok":
            failed[res["status"]] += 1
            return None  # not persisted: a failed dialogue is authored again on the next run
        return res

    def check(s: dict[str, Any]) -> dict[str, Any] | None:
        res = check_dialogue(checker, s, authored[s["id"]])
        return None if res["verdict"] == "error" else res  # errors are retried on the next run

    written = _resumable(ctx, "written", mine_i, lambda s: write_conversation(writer, s))
    authored = _resumable(ctx, "authored", mine_d, author)
    ok_d = [s for s in mine_d if s["id"] in authored]
    checked = _resumable(ctx, "checked", ok_d, check)
    records = [instruction_record(s, written[s["id"]]["conv"]) for s in mine_i
               if (written.get(s["id"]) or {}).get("status") == "ok"]
    records += [dialogue_record(s, authored[s["id"]], checked[s["id"]]) for s in ok_d
                if (checked.get(s["id"]) or {}).get("verdict") == "ok"]
    writer_status = collections.Counter(written[s["id"]]["status"] for s in mine_i if s["id"] in written)
    verdicts = collections.Counter(checked[s["id"]]["verdict"] for s in ok_d if s["id"] in checked)
    ctx.log(f"records: {len(records)} {dict(collections.Counter(r['skill'] for r in records))}; writer "
            f"{dict(writer_status)}; author failures this run {dict(failed)}; dialogue check {dict(verdicts)}")
    return records
