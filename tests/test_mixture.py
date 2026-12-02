# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for sft/mixture.py on a tiny synthetic collection (no media files, no ffmpeg, no network).

Every backbone trains on the full collection: one example per kept turn, every example with a target, one shuffle.

Run: python -m pytest -q tests/test_mixture.py   (or python tests/test_mixture.py)
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

import yaml

from omnistream import config as config_lib
from sft import mixture

SILENT = mixture.SILENT


def collection() -> list[dict]:
    """Synthetic OmniStream-Instruct records covering every target rule, unkept items and missing media."""
    def single(cid, dataset, question, answer, **turn):
        return {"conv_id": cid, "kind": "single", "dataset": dataset, "view": "ego", "task_family": "recall",
                "turns": [{"question": question, "answer": answer, "window_video": f"clips/{cid}.mp4", **turn}]}

    rows = [
        single("sqa-1", "ego4d", "How many times have I stirred the pot?", "You stirred it three times."),
        single("sqa-2", "holoassist", "Is the red mug still on the counter?", "Yes, it is still on the counter."),
        single("sqa-3", "ami", "Who spoke right before the laughter?", "Sarah spoke right before the laughter."),
        single("sqa-silent", "ego4d", "", SILENT, mode="silent"),
        single("sqa-proactive", "holoassist", "", "Careful, the pan is about to boil over.", mode="proactive"),
        single("sqa-leak", "ego4d", "What color is the leaked benchmark mug?", "The mug is blue."),
        single("pt-1", "perception_test", "How many blocks did the person stack?", "The person stacked four blocks."),
        {"conv_id": "sqa-nomedia", "kind": "single", "dataset": "hd_epic",
         "turns": [{"question": "What am I cutting?", "answer": "You are cutting an onion."}]},
        # Chronological streaming-QA conversation: every kept turn is a single-turn row on its own clip.
        {"conv_id": "chrono-1", "kind": "multi", "dataset": "captaincook4d", "view": "ego",
         "meta": {"builder": "chronological"},
         "turns": [
             {"question": "Which pan did I just pick up?", "answer": "You picked up the small frying pan.",
              "window_video": "clips/chrono-1_q0.mp4"},
             {"question": "Did I turn on the stove?", "answer": "No, the stove is still off.",
              "window_video": "clips/chrono-1_q1.mp4", "keep": False},
             {"question": "What did I pour into the pan?", "answer": "You poured in some olive oil.",
              "window_video": "clips/chrono-1_q2.mp4"}]},
        {"conv_id": "mt-1", "kind": "multi", "dataset": "egoexo4d", "view": "ego", "perspective": "first",
         "system": "You are watching a live stream with the user. Answer briefly.",
         "turns": [
             {"question": "Did I open the fridge?", "answer": "Yes, you opened the fridge.", "polarity": "yes",
              "segment_video": "mt/mt-1_s0.mp4", "prefix_video": "mt/mt-1_p0.mp4", "facts": "12.0 user opens fridge"},
             {"question": "What did I take out of it?", "answer": "You took out a carton of milk.",
              "segment_video": "mt/mt-1_s1.mp4", "prefix_video": "mt/mt-1_p1.mp4",
              "facts": ["12.0 user opens fridge", "14.5 user takes milk"]},
             {"question": "Is the fridge closed now?", "answer": "No, it is still open.", "polarity": "no",
              "segment_video": "mt/mt-1_s2.mp4", "prefix_video": "mt/mt-1_p2.mp4"}]},
        {"conv_id": "ao-1", "kind": "audio_only", "dataset": "audio_only", "type": "implicit_memory",
         "must_account_for": "the user is vegetarian",
         "turns": [
             {"question": "Hi, I'm vegetarian and I'm planning a dinner for friends.",
              "answer": "That sounds lovely, I can help you plan a vegetarian dinner.", "audio": "ao/ao-1_t0.wav",
              "checks": ["acknowledge the plan"]},
             {"question": "What should I cook tonight?", "answer": "How about a chickpea curry with rice?",
              "audio": "ao/ao-1_t1.wav", "checks": ["suggest one dish"]}]},
        {"conv_id": "ao-2", "kind": "audio_only", "dataset": "audio_only", "meta": {
            "type": "voice_repair", "spec": {"repairs": {"1": "five to six"}, "n_user_turns": 3}},
         "turns": [
             {"question": "Book a table for four.", "answer": "Sure, a table for four.", "audio": "ao/ao-2_t0.wav",
              "final_intent": "a table for four"},
             {"question": "Make it five, no, six people.", "answer": "Got it, a table for six.",
              "audio": "ao/ao-2_t1.wav", "final_intent": "a table for six"},
             {"question": "Read the booking back to me.", "answer": "A table for six people.",
              "audio": "ao/ao-2_t2.wav", "final_intent": "read back: six people"}]},
        {"conv_id": "ao-3", "kind": "audio_only", "dataset": "audio_only", "type": "retention",
         "spec": {"type": "retention", "rules": [{"id": "max_words", "params": {"n": 8}, "turn": 0,
                                                  "say": "keep every answer under 8 words"}]},
         "turns": [
             {"question": "Keep every answer under eight words, okay?", "answer": "Okay, short answers.",
              "audio": "ao/ao-3_t0.wav"},
             {"question": "What is a good quick breakfast?", "answer": "Oatmeal with fruit.",
              "audio": "ao/ao-3_t1.wav"}]},
        {"conv_id": "ao-4", "kind": "audio_only", "dataset": "audio_only", "type": "open_ended",
         "turns": [{"question": "Tell me a joke.", "answer": "Why did the chicken cross the road?",
                    "audio": "ao/ao-4_t0.wav"}]},
        {"conv_id": "dropped", "kind": "single", "dataset": "ego4d", "keep": False,
         "turns": [{"question": "q?", "answer": "a.", "window_video": "clips/dropped.mp4"}]},
    ]
    return rows


EXPECTED = {
    "qa": ["sqa-1:0", "sqa-2:0", "sqa-3:0", "sqa-silent:0", "sqa-proactive:0", "sqa-leak:0", "pt-1:0", "chrono-1:0",
           "chrono-1:2"],
    "dialogue": ["mt-1:0", "mt-1:1", "mt-1:2"],
    "audio": ["ao-1:0", "ao-1:1", "ao-2:0", "ao-2:1", "ao-2:2", "ao-3:0", "ao-3:1", "ao-4:0"],
}
MIXTURE = {"seed": 7}


class FakeMedia(mixture.Media):
    """Media without ffmpeg: two explicit audio blocks per clip (none for clips named `silent`)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root=root, cache_dir=root / "cache", blank_video=str(root / "blank_2s.mp4"))

    def audio_blocks(self, clip: str) -> list[str]:
        return [] if "silent" in clip else [clip + ".a0.wav", clip + ".a1.wav"]

    def prefix(self, segments: list[str]) -> str:
        return segments[-1] + ".prefix.mp4"


class Workspace(unittest.TestCase):
    """Temporary ${OMNISTREAM_WORKSPACE} / ${OMNISTREAM_STORAGE} holding the synthetic collection."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = {k: os.environ.get(k) for k in ("OMNISTREAM_WORKSPACE", "OMNISTREAM_STORAGE")}
        os.environ["OMNISTREAM_WORKSPACE"] = str(self.root / "ws")
        os.environ["OMNISTREAM_STORAGE"] = str(self.root / "storage")
        self.coll = self.root / "ws" / "data" / "export" / "omnistream_instruct.jsonl"
        self.coll.parent.mkdir(parents=True)
        self.coll.write_text("".join(json.dumps(r) + "\n" for r in collection()))
        self.media = FakeMedia(self.root / "ws")

    def tearDown(self) -> None:
        for key, value in self.env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def cfg(self, backbone: str = "qwen3_omni", **extra) -> dict:
        cfg = {"backbone": backbone, "model": "/models/x", "recipe": "vsft", "data": {"collection": str(self.coll)},
               "mixture": copy.deepcopy(MIXTURE), "targets": {"mode": "vsft"}}
        cfg.update(extra)
        return cfg

    def examples(self) -> list[dict]:
        return mixture.build_examples(collection())[0]


def reference_targets(examples: list[dict], cfg_targets: dict, drop: set = frozenset()) -> list[dict]:
    """Target records as sft/targets.py writes them (reference targets, optional drops)."""
    out = []
    for ex in examples:
        kept = ex["example_id"] not in drop
        out.append({"example_id": ex["example_id"], "fingerprint": mixture.fingerprint(ex, cfg_targets),
                    "target": ex["reference"] if kept else None, "target_source": "reference" if kept else None,
                    "drop": None if kept else "question_leak"})
    return out


def write_targets(directory: Path, records: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "targets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


class TestExamples(Workspace):
    def test_rule_for(self):
        self.assertEqual(mixture.rule_for({"kind": "single"}), "qa")
        self.assertEqual(mixture.rule_for({}), "qa")
        self.assertEqual(mixture.rule_for({"kind": "multi"}), "dialogue")
        self.assertEqual(mixture.rule_for({"kind": "multi", "meta": {"builder": "chronological"}}), "qa")
        self.assertEqual(mixture.rule_for({"kind": "multi", "meta": {"builder": "dependency"}}), "dialogue")
        self.assertEqual(mixture.rule_for({"kind": "audio_only", "meta": {"builder": "chronological"}}), "audio")

    def test_every_kept_turn_of_the_collection(self):
        exs, skipped = mixture.build_examples(collection())
        by_rule: dict = {}
        for ex in exs:
            by_rule.setdefault(ex["rule"], []).append(ex["example_id"])
            self.assertEqual(ex["component"], ex["rule"])
        self.assertEqual(by_rule, EXPECTED)
        self.assertEqual(skipped, {"conversation_not_kept": 1, "qa:turn_not_kept": 1, "qa:no_media": 1})

    def test_chronological_turns_are_single_turn_rows(self):
        exs = {ex["example_id"]: ex for ex in self.examples()}
        ex = exs["chrono-1:2"]
        self.assertEqual((ex["rule"], ex["history"], ex["questions"]), ("qa", [], []))
        self.assertEqual(ex["users"], [{"video": "clips/chrono-1_q2.mp4", "text": ""}])
        self.assertEqual(ex["system"], mixture.STREAMING_SYSTEM_PROMPT)

    def test_example_content(self):
        exs = {ex["example_id"]: ex for ex in self.examples()}
        qa = exs["sqa-1:0"]
        self.assertEqual(qa["users"], [{"video": "clips/sqa-1.mp4", "text": ""}])
        self.assertEqual((qa["dataset"], qa["task_family"]), ("ego4d", "recall"))
        mt = exs["mt-1:2"]
        self.assertEqual(mt["history"], ["Yes, you opened the fridge.", "You took out a carton of milk."])
        self.assertEqual(mt["questions"], ["Did I open the fridge?", "What did I take out of it?"])
        self.assertEqual([u["video"] for u in mt["users"]], ["mt/mt-1_s0.mp4", "mt/mt-1_s1.mp4", "mt/mt-1_s2.mp4"])
        self.assertEqual((mt["prefix_video"], mt["perspective"]), ("mt/mt-1_p2.mp4", "first"))
        self.assertEqual(exs["mt-1:1"]["facts"], "12.0 user opens fridge\n14.5 user takes milk")
        ao = exs["ao-2:1"]
        self.assertEqual(ao["system"], "")
        self.assertEqual((ao["audio"]["type"], ao["audio"]["final_intent"]), ("voice_repair", "a table for six"))
        self.assertEqual(ao["audio"]["n_user_turns"], 3)

    def test_duplicate_conversation_ids(self):
        rows = collection()
        with self.assertRaises(ValueError):
            mixture.build_examples(rows + rows[:1])

    def test_fingerprint_tracks_content_and_settings(self):
        ex = self.examples()[0]
        base = mixture.fingerprint(ex, {"mode": "vsft", "workers": 4})
        self.assertEqual(base, mixture.fingerprint(dict(ex, component="renamed"), {"mode": "vsft", "workers": 64}))
        self.assertNotEqual(base, mixture.fingerprint(dict(ex, reference="changed"), {"mode": "vsft"}))
        self.assertNotEqual(base, mixture.fingerprint(ex, {"mode": "reference"}))


class TestAssemble(Workspace):
    def setUp(self) -> None:
        super().setUp()
        self.exs = self.examples()
        self.targets = {r["example_id"]: r for r in reference_targets(self.exs, {"mode": "vsft"},
                                                                      drop={"sqa-leak:0"})}

    def test_every_example_with_a_target(self):
        picked, report = mixture.assemble(self.exs, self.targets, MIXTURE)
        ids = [ex["example_id"] for ex, _ in picked]
        self.assertEqual(sorted(ids), sorted(ex["example_id"] for ex in self.exs if ex["example_id"] != "sqa-leak:0"))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual((report["rows"], report["missing_targets"], report["render_failed"]), (len(ids), 0, 0))
        qa = report["rules"]["qa"]
        self.assertEqual((qa["examples"], qa["rows"], qa["dropped"]), (9, 8, {"question_leak": 1}))
        self.assertEqual(qa["target_sources"], {"reference": 8})
        self.assertEqual(report["rules"]["dialogue"]["rows"], 3)
        self.assertEqual(report["rules"]["audio"]["datasets"], {"audio_only": 8})

    def test_seed_determinism(self):
        order = [ex["example_id"] for ex, _ in mixture.assemble(self.exs, self.targets, MIXTURE)[0]]
        again = [ex["example_id"] for ex, _ in mixture.assemble(self.exs, self.targets, MIXTURE)[0]]
        other = [ex["example_id"] for ex, _ in mixture.assemble(self.exs, self.targets, {"seed": 8})[0]]
        self.assertEqual(order, again)
        self.assertEqual(sorted(order), sorted(other))  # the same rows, another order
        self.assertNotEqual(order, other)

    def test_missing_targets(self):
        partial = {eid: rec for eid, rec in self.targets.items() if eid != "mt-1:0"}
        with self.assertRaises(SystemExit):
            mixture.assemble(self.exs, partial, MIXTURE)
        picked, report = mixture.assemble(self.exs, partial, MIXTURE, allow_missing=True)
        self.assertEqual(report["missing_targets"], 1)
        self.assertNotIn("mt-1:0", {ex["example_id"] for ex, _ in picked})

    def test_render_failures_are_skipped(self):
        picked, report = mixture.assemble(self.exs, self.targets, MIXTURE,
                                          render_ok=lambda item: item[0]["rule"] != "dialogue")
        self.assertEqual(report["render_failed"], 3)
        self.assertEqual(report["rules"]["dialogue"]["rows"], 0)
        self.assertFalse(any(ex["rule"] == "dialogue" for ex, _ in picked))


class TestFormats(Workspace):
    def setUp(self) -> None:
        super().setUp()
        self.exs = {ex["example_id"]: ex for ex in self.examples()}
        self.ws = str(self.root / "ws")

    def row(self, example_id: str, backbone: str, training: bool = True) -> dict:
        fmt = mixture.backbone_format({"backbone": backbone})
        ex = self.exs[example_id]
        if training:
            return mixture.training_row(ex, "TARGET", fmt, self.media)
        return mixture.render(ex, fmt, self.media)

    def test_single_turn(self):
        clip = f"{self.ws}/clips/sqa-1.mp4"
        for backbone in ("qwen3_omni", "nemotron"):
            row = self.row("sqa-1:0", backbone)
            self.assertEqual(row, {"messages": [{"role": "system", "content": mixture.STREAMING_SYSTEM_PROMPT},
                                                {"role": "user", "content": "<video>"},
                                                {"role": "assistant", "content": "TARGET"}], "videos": [clip]})
        gemma = self.row("sqa-1:0", "gemma4")
        self.assertEqual(gemma["messages"][1]["content"], "<video><audio><audio>")
        self.assertEqual(gemma["audios"], [clip + ".a0.wav", clip + ".a1.wav"])
        chrono = self.row("chrono-1:2", "qwen3_omni")
        self.assertEqual((chrono["videos"], len(chrono["messages"])), ([f"{self.ws}/clips/chrono-1_q2.mp4"], 3))

    def test_multi_turn(self):
        qwen = self.row("mt-1:2", "qwen3_omni")
        self.assertEqual([m["content"] for m in qwen["messages"] if m["role"] == "user"], ["<video>"] * 3)
        self.assertEqual(qwen["videos"], [f"{self.ws}/mt/mt-1_s{i}.mp4" for i in range(3)])
        history = [m for m in qwen["messages"] if m["role"] == "assistant"][:-1]
        self.assertEqual([m.get("loss") for m in history], [False, False])
        self.assertNotIn("loss", qwen["messages"][-1])
        nemo = self.row("mt-1:2", "nemotron")
        self.assertEqual(nemo["videos"], [f"{self.ws}/mt/mt-1_p2.mp4"])
        self.assertEqual([m["content"] for m in nemo["messages"] if m["role"] == "user"], ["<video>", "", ""])
        self.assertFalse(any("loss" in m for m in nemo["messages"]))
        gemma = self.row("mt-1:1", "gemma4")
        self.assertEqual(gemma["videos"], [f"{self.ws}/mt/mt-1_p1.mp4"])
        self.assertEqual(gemma["messages"][1]["content"], "<video><audio><audio>")
        self.assertEqual(len(gemma["audios"]), 2)

    def test_prefix_built_from_segments_when_missing(self):
        ex = dict(self.exs["mt-1:1"], prefix_video=None)
        row = mixture.render(ex, mixture.backbone_format({"backbone": "nemotron"}), self.media)
        self.assertEqual(row["videos"], [f"{self.ws}/mt/mt-1_s1.mp4.prefix.mp4"])

    def test_interleaved_rows_need_every_segment(self):
        ex = copy.deepcopy(self.exs["mt-1:1"])
        ex["users"][0]["video"] = None
        with self.assertRaises(mixture.MediaError):
            mixture.render(ex, mixture.backbone_format({"backbone": "qwen3_omni"}), self.media)
        row = mixture.render(ex, mixture.backbone_format({"backbone": "nemotron"}), self.media)
        self.assertEqual(row["videos"], [f"{self.ws}/mt/mt-1_p1.mp4"])

    def test_audio_only(self):
        wavs = [f"{self.ws}/ao/ao-1_t{i}.wav" for i in range(2)]
        qwen = self.row("ao-1:1", "qwen3_omni")
        self.assertEqual([m["content"] for m in qwen["messages"] if m["role"] == "user"], ["<video><audio>", "<audio>"])
        self.assertEqual((qwen["videos"], qwen["audios"]), ([self.media.blank()], wavs))
        self.assertEqual(qwen["messages"][0]["role"], "user")  # no system prompt in the conversation
        gemma = self.row("ao-1:1", "gemma4")
        self.assertEqual(gemma["audios"], wavs)  # no explicit audio blocks for the blank clip
        prompt = self.row("ao-1:1", "qwen3_omni", training=False)
        self.assertNotIn("videos", prompt)
        nemo = self.row("ao-1:1", "nemotron")
        self.assertNotIn("videos", nemo)
        self.assertEqual([m["content"] for m in nemo["messages"] if m["role"] == "user"], ["<audio>", "<audio>"])

    def test_typed_question_and_silent_clip(self):
        ex = copy.deepcopy(self.exs["sqa-2:0"])
        ex["users"][0]["text"] = "Is the red mug still on the counter?"
        row = mixture.render(ex, mixture.backbone_format({"backbone": "qwen3_omni"}), self.media)
        self.assertEqual(row["messages"][1]["content"], "<video>Is the red mug still on the counter?")
        ex["users"][0]["video"] = "clips/silent.mp4"
        with self.assertRaises(mixture.NoAudioTrack):
            mixture.render(ex, mixture.backbone_format({"backbone": "gemma4"}), self.media)

    def test_openai_messages(self):
        row = self.row("mt-1:1", "gemma4", training=False)
        msgs = mixture.openai_messages(row, system_suffix="\n\n[Note hidden from the user] x")
        self.assertTrue(msgs[0]["content"].endswith("[Note hidden from the user] x"))
        parts = msgs[1]["content"]
        self.assertEqual([p["type"] for p in parts], ["video_url", "audio_url", "audio_url"])
        self.assertEqual(parts[0]["video_url"]["url"], f"file://{self.ws}/mt/mt-1_p1.mp4")
        self.assertEqual(msgs[2], {"role": "assistant", "content": "Yes, you opened the fridge."})
        self.assertEqual(msgs[3], {"role": "user", "content": ""})
        audio = mixture.openai_messages(self.row("ao-1:1", "nemotron", training=False), system_suffix="NOTE")
        self.assertEqual(audio[0], {"role": "system", "content": "NOTE"})

    def test_format_overrides(self):
        with self.assertRaises(ValueError):
            mixture.backbone_format({"backbone": "other"})
        fmt = mixture.backbone_format({"backbone": "other", "format": {
            "audio": "in_video", "dialogue_video": "prefix", "history_loss_false": False, "audio_only_video": "none"}})
        self.assertEqual(fmt["dialogue_video"], "prefix")
        with self.assertRaises(ValueError):
            mixture.backbone_format({"backbone": "qwen3_omni", "format": {"audio": "telepathy"}})


class TestBuild(Workspace):
    def write_config(self, backbone: str = "qwen3_omni", **extra) -> Path:
        cfg = self.cfg(backbone, format={"blank_video": str(self.root / "blank_2s.mp4")}, **extra)
        path = self.root / f"{backbone}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return path

    def test_end_to_end(self):
        path = self.write_config()
        cfg = config_lib.load(path)
        exs = mixture.build_examples(collection())[0]
        write_targets(mixture.out_dir(cfg), reference_targets(exs, cfg["targets"], drop={"sqa-leak:0"}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mixture.main(["--config", str(path), "--dry_run"]), 0)
            self.assertFalse(mixture.train_file(cfg).exists())
            self.assertEqual(mixture.main(["--config", str(path)]), 0)
        rows = [json.loads(line) for line in mixture.train_file(cfg).read_text().splitlines()]
        prov = [json.loads(line) for line in (mixture.out_dir(cfg) / "train.provenance.jsonl").read_text().splitlines()]
        report = json.loads((mixture.out_dir(cfg) / "mixture.report.json").read_text())
        self.assertEqual(len(rows), len(exs) - 1)  # every kept turn except the dropped leak row
        self.assertEqual((len(prov), report["rows"]), (len(rows), len(rows)))
        self.assertEqual({p["rule"] for p in prov}, {"qa", "dialogue", "audio"})
        self.assertNotIn("sqa-leak:0", {p["example_id"] for p in prov})
        by_id = dict(zip([p["example_id"] for p in prov], rows))
        self.assertEqual(by_id["pt-1:0"]["messages"][-1], {"role": "assistant",
                                                           "content": "The person stacked four blocks."})
        self.assertEqual(report["missing_media_files"],
                         sum(len(r.get("videos", [])) + len(r.get("audios", [])) for r in rows))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mixture.main(["--config", str(path), "--limit", "4"]), 0)
        self.assertEqual(len(mixture.train_file(cfg).read_text().splitlines()), 4)

    def test_only_this_backbone_and_no_subset_settings(self):
        path = self.write_config()
        cfg = config_lib.load(path)
        exs = mixture.build_examples(collection())[0]
        write_targets(mixture.out_dir(cfg), reference_targets(exs, cfg["targets"]))
        write_targets(mixture.out_dir(cfg, "gemma4"), reference_targets(exs, cfg["targets"], drop={"pt-1:0"}))
        report = mixture.build(cfg, media=self.media, log=lambda s: None)
        self.assertEqual(report["rows"], len(exs))  # another backbone's targets never shrink this one's file
        for bad in ({"seed": 1, "components": {"qa": {"count": 5}}}, {"seed": 1, "equalize_across": ["gemma4"]}):
            with self.assertRaises(ValueError):
                mixture.build(dict(cfg, mixture=bad), media=self.media, log=lambda s: None)


class TestConfigs(Workspace):
    def test_recipe_configs(self):
        loaded = {}
        for kind in ("sft", "vsft"):
            for backbone in ("qwen3_omni", "gemma4", "nemotron"):
                cfg = config_lib.load(REPO / "configs" / "sft" / f"{kind}_{backbone}.yaml")
                self.assertEqual((cfg["backbone"], cfg["recipe"]), (backbone, kind))
                self.assertEqual(cfg["epochs"], 0.5 if backbone == "gemma4" else 1)
                mixture.backbone_format(cfg)
                loaded[kind, backbone] = cfg
        self.assertEqual({json.dumps(cfg["mixture"], sort_keys=True) for cfg in loaded.values()},
                         {json.dumps({"seed": 20261030})})
        for backbone in ("qwen3_omni", "gemma4", "nemotron"):
            self.assertEqual(loaded["sft", backbone]["targets"]["mode"], "reference")
            vsft = loaded["vsft", backbone]
            self.assertEqual(vsft["targets"]["mode"], "vsft")
            self.assertEqual(dict(loaded["sft", backbone]["targets"], mode="vsft"), vsft["targets"])
            self.assertEqual(vsft["targets"], loaded["vsft", "qwen3_omni"]["targets"])
            self.assertTrue(vsft["llm"]["policy"]["base_url"].startswith("http"))
            self.assertEqual(mixture.train_file(vsft),
                             Path(os.environ["OMNISTREAM_WORKSPACE"]) / "training" / "vsft" / backbone / "train.jsonl")

    def test_train_py_reads_the_mixture_output(self):
        from sft import train
        for backbone, epochs in (("nemotron", "1"), ("gemma4", "0.5")):
            cfg = config_lib.load(REPO / "configs" / "sft" / f"sft_{backbone}.yaml")
            env = train.worker_env(cfg, f"sft_{backbone}")
            self.assertEqual((env["DATASET"], env["EPOCHS"]), (str(mixture.train_file(cfg)), epochs))


if __name__ == "__main__":
    unittest.main()
