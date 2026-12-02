# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Task-family registry (the paper's task-family table): families, how every generated question type maps to them, generators.

A QA record's `task_family` is derived from its dataset, fine question type (`skill`) and interaction
`mode` with the rules of the paper census:

* silent decisions -> "silent" (deciding when not to respond); proactive alerts -> "procedural" (proactive guidance);
* Perception Test rows -> by their official skill tags (`pt_family`);
* audio-only conversations -> by conversation type (`AUDIO_ONLY_FAMILY`);
* everything else -> `SKILL_FAMILY[skill]` (unknown skills raise, so the census never has an "other" bucket).

`GENERATORS` lists, per generator, whether it is an annotation rule or an LLM prompt, the datasets that support it,
its interaction modes and the families it fills; `support()` inverts that per family. `check_targets` validates the
`tasks:` config section (targets of the paper's task-family and source tables) and `census` counts turns per (family, mode) for reports.

Usage:
    from data_gen import tasks
    tasks.family_of({"dataset": "hd_epic", "skill": "sound", "mode": "reactive", "meta": {}})  # "audio_reasoning"
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

# The paper's task-family table. `rows` are the table rows a family contributes to (procedural splits by interaction mode).
FAMILIES: dict[str, dict[str, Any]] = {
    "spatial_object": {"domain": "audio_visual", "title": "Spatial and object reasoning"},
    "recall": {"domain": "audio_visual", "title": "Recall (scene and dialogue memory)"},
    "verification": {"domain": "audio_visual", "title": "Verification and negatives"},
    "audio_reasoning": {"domain": "audio_visual", "title": "Audio reasoning (incl. speaker attribution)"},
    "procedural": {"domain": "audio_visual", "title": "Procedural guidance",
                   "rows": {"reactive": "Task guidance", "proactive": "Proactive guidance"}},
    "temporal": {"domain": "audio_visual", "title": "Temporal reasoning"},
    "counting": {"domain": "audio_visual", "title": "Counting"},
    "silent": {"domain": "audio_visual", "title": "Deciding when not to respond"},
    "scene_description": {"domain": "audio_visual", "title": "Scene description"},
    "ao_corrections": {"domain": "audio_only", "title": "Corrections and edits"},
    "ao_recall": {"domain": "audio_only", "title": "Recall (retention, inference, dialogue state)"},
    "ao_audio_reasoning": {"domain": "audio_only", "title": "Audio reasoning (ambient-sound memory)"},
    "ao_open_ended": {"domain": "audio_only", "title": "Open-ended requests"},
}
MODES = ("reactive", "proactive", "silent")

# Fine question type -> family. Keys cover every generated question type (streaming-QA planner, Ego-Exo4D
# items, Ego4D video-window tasks, multi-turn video turn kinds) with the census mapping.
SKILL_FAMILY: dict[str, str] = {
    **dict.fromkeys(("temporal", "temp", "action", "actions", "order"), "temporal"),
    **dict.fromkeys(("count", "counting"), "counting"),
    **dict.fromkeys(("howto", "next_step", "step", "procedure", "next", "procedural_mistake", "missing_step"),
                    "procedural"),
    **dict.fromkeys(("verify", "negative", "neg", "negatives", "verification"), "verification"),
    **dict.fromkeys(("recall", "dependency"), "recall"),
    **dict.fromkeys(("sound", "who", "who_speaks", "paralinguistic", "audio", "speech"), "audio_reasoning"),
    **dict.fromkeys(("object", "objects", "spatial", "identify", "state"), "spatial_object"),
    "describe": "scene_description",
    "none": "silent",
}

# Audio-only conversation types (single-request conversations and multi-turn dialogues) -> family.
AUDIO_ONLY_FAMILY: dict[str, str] = {
    "retention": "ao_recall", "inference_memory": "ao_recall", "implicit_memory": "ao_recall",
    "mt_state": "ao_recall", "mt_retention": "ao_recall",
    "ambient_memory": "ao_audio_reasoning",
    "voice_editing": "ao_corrections", "voice_repair": "ao_corrections",
    "mt_editing": "ao_corrections", "mt_correction": "ao_corrections",
    "open_ended": "ao_open_ended",
}

# Perception Test skill tags used by the census (official PT annotation `tags` / `area`).
_PT_COUNT_TAGS = {"object counting", "action counting"}
_PT_VERIFY_TAGS = {"task completion", "adversarial action"}
_PT_TEMPORAL_TAGS = {"sequencing", "pattern discovery", "pattern breaking", "action recognition"}
_PT_PHYSICS_TAGS = {"object permanence", "occlusion", "solidity"}


# Fine generated question types (`live_*`, the generation prompts' qa_type) -> skill (canonical taxonomy).
QA_TYPE_SKILL: dict[str, str] = {
    "live_sound_id": "sound", "live_sound_source": "sound", "live_recall_earlier_sound": "sound",
    "live_recall_did": "recall", "live_recall_where": "recall", "live_recall_earlier_event": "recall",
    "live_session_summary": "recall", "live_recall_object": "object",
    "live_recall_before": "temporal", "live_recall_after": "temporal", "live_first_last": "temporal",
    "live_since_when": "temporal",
    "live_probe_action": "verify", "live_probe_object": "verify", "live_verify": "verify",
    "live_next_step": "howto", "live_object_help": "object", "live_external_fact": "howto",
    "live_identify": "identify", "live_spatial_locate": "spatial", "live_spatial_layout": "spatial",
    "live_count_progress": "count", "live_who_speaks": "who_speaks", "live_paralinguistic": "paralinguistic",
    "live_proactive_mistake": "procedural_mistake", "live_missing_step": "missing_step",
    "live_next_step_alert": "next_step", "live_proactive_safety": "safety",
    "live_silence": "none", "live_negative": "negative",
}
# Question types a dense, independently verified caption timeline can ground (the others need native labels:
# identity/position annotations, diarization or affect labels, onset/step/hazard labels).
CAPTION_TRACK_TASKS = frozenset({
    "live_sound_id", "live_sound_source", "live_recall_earlier_sound", "live_recall_did", "live_recall_where",
    "live_recall_earlier_event", "live_session_summary", "live_recall_object", "live_recall_before",
    "live_recall_after", "live_first_last", "live_since_when", "live_probe_action", "live_probe_object",
    "live_verify", "live_next_step", "live_object_help", "live_external_fact", "live_count_progress",
})


def qa_type_skill(qa_type: str) -> str:
    """Skill of a generated `live_*` question type (unlisted types count as recall, as in the pool adapters)."""
    return QA_TYPE_SKILL.get(qa_type, "recall")


def pt_family(skill: str, tags: Iterable[str], area: str | None) -> str:
    """Perception Test row -> family, from its count flag and official PT skill tags (census order)."""
    tags = set(tags or ())
    if skill == "count" or tags & _PT_COUNT_TAGS:
        return "counting"
    if area == "memory":
        return "recall"
    if tags & _PT_VERIFY_TAGS:
        return "verification"
    if tags & _PT_TEMPORAL_TAGS or ("motion" in tags and not tags & _PT_PHYSICS_TAGS):
        return "temporal"
    return "spatial_object"


def family_of(qa: dict[str, Any]) -> str:
    """Task family of one QA record (needs `dataset`, `skill`, `mode`, and for some datasets `meta`)."""
    dataset, skill, mode = qa.get("dataset"), str(qa.get("skill") or ""), qa.get("mode")
    meta = qa.get("meta") or {}
    if dataset == "audio_only":
        if skill not in AUDIO_ONLY_FAMILY:
            raise ValueError(f"audio-only conversation type without a family: {skill!r}")
        return AUDIO_ONLY_FAMILY[skill]
    if mode == "silent":
        return "silent"
    if mode == "proactive":
        return "procedural"
    if dataset == "perception_test":
        return pt_family(skill, meta.get("pt_tags") or (), meta.get("pt_area"))
    if skill not in SKILL_FAMILY:
        raise ValueError(f"question type without a task family: {skill!r} ({dataset})")
    return SKILL_FAMILY[skill]


def table1_row(family: str, mode: str) -> str:
    """Task-family table row name of a (family, mode) pair."""
    rows = FAMILIES[family].get("rows") or {}
    return rows.get(mode, FAMILIES[family]["title"])


# Generators (step 2). kind: "rule" = deterministic over native annotations, "llm" = prompt-based with
# cross-model verification. `prompts` name files in data_gen/prompts/.
GENERATORS: dict[str, dict[str, Any]] = {
    "annotation_rules": {
        "kind": "rule", "modes": MODES,
        "datasets": ("captaincook4d", "egoexo4d", "hd_epic", "holoassist", "ego4d"),
        "families": ("temporal", "counting", "procedural", "verification", "recall", "audio_reasoning",
                     "spatial_object", "silent"),
        "doc": "native keysteps / step and error labels / sound events / dialogue roles / VQA labels / timeline "
               "action counts -> QA",
    },
    "conversation_regenerated": {
        "kind": "llm", "modes": ("reactive",), "datasets": ("ego4d",),
        "prompts": ("step1_avd_asr", "step1_avd_qa"),
        "families": ("spatial_object", "procedural", "verification", "audio_reasoning", "recall"),
        "doc": "real camera-wearer questions (diarization-constrained transcription) with causal answers",
    },
    "paralinguistic_ambient": {
        "kind": "rule", "modes": ("reactive",), "datasets": ("paralinguistic",), "families": ("audio_reasoning",),
        "doc": "same spoken words over two different injected ambient sounds -> two different answers",
    },
    "window_qa": {
        "kind": "llm", "modes": ("reactive",), "datasets": ("ego4d", "egoexo4d"),
        "prompts": ("step2_window_qa_gen", "step2_window_qa_verify"),
        "families": ("audio_reasoning", "recall", "spatial_object", "temporal", "verification", "procedural",
                     "counting"),
        "doc": "long-context QA over verified caption timelines; generator and verifier are different models",
    },
    "egoexo_styled": {
        "kind": "llm", "modes": MODES, "datasets": ("egoexo4d",),
        "prompts": ("step2_egoexo_common", "step2_egoexo_solve", "step2_egoexo_same"),
        "families": ("spatial_object", "verification", "recall", "procedural", "silent", "audio_reasoning"),
        "doc": "items in the style of public benchmark task definitions, solved independently by a second model",
    },
    "perception_test_templates": {
        "kind": "rule", "modes": ("reactive",), "datasets": ("perception_test",),
        "families": ("counting", "recall", "verification", "temporal", "spatial_object"),
        "doc": "counting MCQs, per-repetition counts from action segments and open-answer MCQ rewrites",
    },
    "ami_who_spoke": {
        "kind": "llm", "modes": ("reactive",), "datasets": ("ami",), "families": ("audio_reasoning",),
        "doc": "speaker-attribution questions from meeting transcripts with named participants",
    },
    "video_windows": {
        "kind": "llm", "modes": ("reactive",), "datasets": ("ego4d",),
        "families": ("scene_description", "temporal", "spatial_object", "audio_reasoning"),
        "doc": "QA over verified captions of Ego4D video windows with a strict second judge",
    },
    "audio_only": {
        "kind": "llm", "modes": ("reactive",), "datasets": ("audio_only",),
        "families": ("ao_corrections", "ao_recall", "ao_audio_reasoning", "ao_open_ended"),
        "doc": "spoken audio-only conversations written from sampled specs, rule-checked and verified",
    },
}


def support() -> dict[str, dict[str, set[str]]]:
    """family -> {"generators", "datasets", "modes"} that can produce it."""
    out: dict[str, dict[str, set[str]]] = {f: {"generators": set(), "datasets": set(), "modes": set()}
                                           for f in FAMILIES}
    for name, gen in GENERATORS.items():
        for fam in gen["families"]:
            out[fam]["generators"].add(name)
            out[fam]["datasets"].update(gen["datasets"])
            out[fam]["modes"].update(gen["modes"])
    return out


def check_targets(section: dict[str, Any], datasets: Iterable[str]) -> list[str]:
    """Validate the `tasks:` config section; returns problems (empty when valid).

    Layout: `families: {<family>: {turns, by_source: {<dataset>: n}, by_mode: {<mode>: n}}}`,
    `sources: {<dataset>: {<view>: {videos, conversations, turns}}}`, `components: {<name>: {<label>: n}}`.
    """
    problems: list[str] = []
    datasets = set(datasets)
    for key in section:
        if key not in ("families", "sources", "components", "totals"):
            problems.append(f"tasks: unknown key {key!r}")
    for fam, spec in (section.get("families") or {}).items():
        if fam not in FAMILIES:
            problems.append(f"tasks.families: unknown family {fam!r}")
            continue
        for key in spec:
            if key not in ("turns", "by_source", "by_mode"):
                problems.append(f"tasks.families.{fam}: unknown key {key!r}")
        problems += [f"tasks.families.{fam}.by_source: unknown dataset {d!r}"
                     for d in (spec.get("by_source") or {}) if d not in datasets]
        problems += [f"tasks.families.{fam}.by_mode: unknown mode {m!r}"
                     for m in (spec.get("by_mode") or {}) if m not in MODES]
        cells = sum((spec.get("by_source") or {}).values())
        if spec.get("turns") is not None and cells > spec["turns"]:
            problems.append(f"tasks.families.{fam}: per-source turns {cells} exceed the family total")
    for name, views in (section.get("sources") or {}).items():
        if name not in datasets:
            problems.append(f"tasks.sources: unknown dataset {name!r}")
            continue
        for view, counts in views.items():
            if view not in ("ego", "exo", "third_person", "audio_only", "none"):
                problems.append(f"tasks.sources.{name}: unknown view {view!r}")
            problems += [f"tasks.sources.{name}.{view}: unknown key {k!r}"
                         for k in counts if k not in ("videos", "conversations", "turns")]
    fams = section.get("families") or {}
    totals = section.get("totals") or {}
    if totals.get("turns") is not None and fams:
        listed = sum(spec.get("turns", 0) for spec in fams.values())
        if listed != totals["turns"]:
            problems.append(f"tasks: family turns sum to {listed}, totals.turns says {totals['turns']}")
    return problems


def census(qas: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Turns per family, per task-family table row and per (family, dataset) for a list of QA records."""
    fam, rows, cells = Counter(), Counter(), Counter()
    for qa in qas:
        family = qa.get("task_family") or family_of(qa)
        fam[family] += 1
        rows[table1_row(family, qa.get("mode", "reactive"))] += 1
        cells[f"{family}/{qa.get('dataset')}"] += 1
    return {"families": dict(fam), "table1_rows": dict(rows), "family_dataset": dict(cells)}
