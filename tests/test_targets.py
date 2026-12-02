# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for sft/targets.py with fake backbone / judge clients (no network, no GPU, no media files).

Every rule falls back to the reference answer when no response is verified (full-collection training).

Run: python -m pytest -q tests/test_targets.py   (or python tests/test_targets.py)
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

import yaml

from tests.test_mixture import EXPECTED, Workspace, collection
from sft import mixture, targets

SILENT = targets.SILENT
NOTE = "[Note hidden from the user]"


class FakePolicy:
    """Backbone stub. `answers[marker][kind]` with kind base | hint | sample: a text, (text, finish_reason), or a list
    consumed in call order. The marker is looked up in the request's last media URL."""

    def __init__(self, answers: dict | None = None, default: str = "") -> None:
        self.answers, self.default, self.calls, self.lock = answers or {}, default, [], threading.Lock()

    def complete(self, messages, **params):
        urls = [p.get("video_url", p.get("audio_url", {}))["url"] for m in messages if isinstance(m["content"], list)
                for p in m["content"] if p["type"] != "text"]
        last = urls[-1] if urls else ""
        marker = next((k for k in self.answers if k in last), None)
        hinted = messages[0]["role"] == "system" and NOTE in messages[0]["content"]
        kind = "sample" if params.get("seed") is not None else "hint" if hinted else "base"
        with self.lock:
            self.calls.append({"marker": marker, "kind": kind, "messages": messages, "params": params})
            spec = (self.answers.get(marker) or {}).get(kind, self.default)
            value = (spec.pop(0) if spec else "") if isinstance(spec, list) else spec
        return value if isinstance(value, tuple) else (value, "stop")


class FakeJudge:
    """Judge stub: a candidate is correct iff it is in `good`; fact lists from `facts` (default two fragments)."""

    def __init__(self, good=(), facts=None, scores=None, fail: int = 0) -> None:
        self.good, self.facts, self.scores, self.fail = set(good), facts or {}, scores or {}, fail
        self.prompts, self.lock = [], threading.Lock()

    def chat(self, messages, **params):
        prompt = messages[0]["content"]
        with self.lock:
            self.prompts.append((prompt, params))
            if self.fail:
                self.fail -= 1
                raise ConnectionError("judge endpoint down")
        if prompt.startswith("Turn the assistant reply below"):
            gold = prompt.split("\nReply: ", 1)[1].split("\n\nReply with JSON", 1)[0]
            return json.dumps({"facts": self.facts.get(gold, ["fact alpha", "fact beta."])})
        if "REPLY TO GRADE:" in prompt:
            cand = prompt.split("REPLY TO GRADE:\n", 1)[1].split("\n\nGrade the reply:", 1)[0]
        elif "CANDIDATE FINAL REPLY:" in prompt:
            cand = prompt.split("CANDIDATE FINAL REPLY:\n", 1)[1].split("\n\nGrade the candidate:", 1)[0]
        else:
            cand = prompt.split("Candidate answer: ", 1)[1].split("\n", 1)[0]
            return "Comparing with the reference. " + json.dumps({"correct": cand in self.good})
        ok = cand in self.good
        return json.dumps({"correct": ok, "complete": ok, "constraints_ok": ok,
                           "score": self.scores.get(cand, 8 if ok else 3)})


class FakeLeak(targets.LeakCheck):
    """Leak reasons by substring: {text fragment: [reasons]}."""

    def __init__(self, hits: dict) -> None:
        super().__init__(index=None)
        self.hits = hits

    def reasons(self, text):
        return [r for key, rs in self.hits.items() if key in text for r in rs]


class Base(Workspace):
    def setUp(self) -> None:
        super().setUp()
        self.exs = {ex["example_id"]: ex for ex in self.examples()}

    def context(self, answers=None, good=(), leak=None, backbone="qwen3_omni", judge=None, **opts):
        cfg = self.cfg(backbone, targets={"mode": "vsft", **opts},
                       llm={"policy": {"base_url": "http://x", "extra_body": {
                           "mm_processor_kwargs": {"use_audio_in_video": True},
                           "media_io_kwargs": {"video": {"fps": 2, "num_frames": 45}}}}})
        self.policy = FakePolicy(answers)
        self.judge = judge or FakeJudge(good)
        policy = targets.Policy(self.policy, mixture.backbone_format(cfg), self.media,
                                cfg["llm"]["policy"]["extra_body"])
        return targets.Context(targets.settings(cfg), targets.Judge(self.judge), policy, leak)

    def decide(self, example_id, ctx):
        return targets.decide(self.exs[example_id], ctx, "fp")


class TestGates(unittest.TestCase):
    def test_style_reason(self):
        q = "How many times have I added something?"
        self.assertEqual(targets.style_reason("I have added something six times.", "You added it six times.", q),
                         "perspective")
        self.assertEqual(targets.style_reason("stir ramekin cup", "Stir the ramekin cup next.", "What next?"),
                         "fragment")
        self.assertEqual(targets.style_reason("Have I pressed it? No, you haven't.", "No, you haven't.", "Pressed?"),
                         "question")
        self.assertEqual(targets.style_reason("You asked where did I put the keys, they are on the table.",
                                              "They are on the table.", "Where did I put the keys?"), "echo")
        self.assertEqual(targets.style_reason("The user put the keys on the table.", "You put them on the table.",
                                              "Where are my keys?"), "meta_user")
        self.assertIsNone(targets.style_reason("You added something six times.", "You added it six times.", q))

    def test_near_copy(self):
        self.assertTrue(targets.near_copy("You stirred it three times!", "You stirred it three times."))
        self.assertFalse(targets.near_copy("Yes, two.", "Yes, two."))  # short references may be copied
        self.assertFalse(targets.near_copy("The pot was stirred about three times.", "You stirred it three times."))

    def test_retention_rules(self):
        spec = {"rules": [{"id": "ban_word", "params": {"w": "great"}, "turn": 1, "revoked_at": 3, "say": "x"}]}
        self.assertEqual(targets.active_rules(spec, 0), [])
        self.assertEqual(len(targets.active_rules(spec, 2)), 1)
        self.assertFalse(targets.check_rule(spec["rules"][0], "That is a great idea."))
        self.assertTrue(targets.check_rule({"id": "no_digits", "params": {}}, "Three apples."))
        self.assertIsNone(targets.check_rule({"id": "persona", "params": {}}, "Arr."))

    def test_leak_check_collects_every_reason(self):
        class Index:
            grams8 = {"one two three four five six seven eight": "heldout",
                      "two three four five six seven eight nine": "qivd"}
            questions = {"what am i holding": "omnimmi"}
            q5 = {}

        leak = targets.LeakCheck(Index())
        reasons = leak.reasons("One two three four five six seven eight nine!")
        self.assertEqual(reasons, ["8gram:heldout", "8gram:qivd"])
        self.assertEqual(leak.test_hits(reasons), ["8gram:qivd"])
        self.assertEqual(leak.reasons("What am I holding?"), ["exact:omnimmi"])
        self.assertTrue(leak.answer_leak("one two three four five six seven eight", "any"))
        self.assertFalse(leak.answer_leak("one two three four five six seven eight", "test"))

    def test_visible_text(self):
        self.assertEqual(targets.visible_text("<think>reasoning</think> You added the salt."), "You added the salt.")
        self.assertEqual(targets.visible_text("<think>never closed"), "")
        self.assertEqual(targets.visible_text("  Plain answer. "), "Plain answer.")

    def test_settings(self):
        opts = targets.settings({"targets": {"qa": {"hint_passes": []}}})
        self.assertEqual((opts["qa"], opts["dialogue"]), ({"hint_passes": []}, {"hint": True}))
        self.assertEqual(opts["audio"]["best_of_k_types"], ["implicit_memory", "ambient_memory"])
        for bad in ({"qa": {"hint_pases": []}}, {"qa": {"hint_passes": ["magic"]}}, {"mode": "rl"},
                    {"leak_check": {"question_hits": "maybe"}}, {"qa": {"fallback": "drop"}},
                    {"dialogue": {"fallback": "drop"}}):
            with self.assertRaises(ValueError):
                targets.settings({"targets": bad})


class TestQA(Base):
    GOLD = "You stirred it three times."

    def test_own_answer_accepted(self):
        ctx = self.context({"sqa-1.mp4": {"base": "You stirred the pot three times."}},
                           good={"You stirred the pot three times."})
        rec = self.decide("sqa-1:0", ctx)
        self.assertEqual((rec["target"], rec["target_source"], rec["drop"]),
                         ("You stirred the pot three times.", "own_base", None))
        self.assertEqual([c["kind"] for c in self.policy.calls], ["base"])
        call = self.policy.calls[0]
        self.assertEqual(call["messages"][1]["content"][0]["video_url"]["url"],
                         f"file://{self.root}/ws/clips/sqa-1.mp4")
        self.assertEqual((call["params"]["temperature"], call["params"]["max_tokens"]), (0.0, 256))
        self.assertEqual(call["params"]["extra_body"]["top_k"], -1)
        self.assertTrue(call["params"]["extra_body"]["mm_processor_kwargs"]["use_audio_in_video"])
        prompt, params = self.judge.prompts[0]
        self.assertIn("Question: How many times have I stirred the pot?\nReference answer: " + self.GOLD, prompt)
        self.assertEqual((params["max_tokens"], params["temperature"]), (1024, 0.0))

    def test_hinted_answer(self):
        hinted = "You have stirred the pot three times so far."
        ctx = self.context({"sqa-1.mp4": {"base": "You stirred it twice.", "hint": [hinted]}}, good={hinted})
        rec = self.decide("sqa-1:0", ctx)
        self.assertEqual((rec["target"], rec["target_source"]), (hinted, "own_hint"))
        self.assertEqual(rec["detail"]["base"]["verdict"], "rejected")
        self.assertEqual((rec["detail"]["hint_kind"], rec["detail"]["facts"]), ("facts", ["fact alpha", "fact beta"]))
        system = self.policy.calls[1]["messages"][0]["content"]
        self.assertTrue(system.startswith(mixture.STREAMING_SYSTEM_PROMPT + "\n\n" + NOTE))
        self.assertIn('out loud in the stream: "How many times have I stirred the pot?"', system)
        self.assertIn("Your reply must convey these facts: fact alpha; fact beta\nYou are the assistant", system)
        facts_prompt, params = self.judge.prompts[1]
        self.assertTrue(facts_prompt.startswith("Turn the assistant reply below") and self.GOLD in facts_prompt)
        self.assertEqual((params["max_tokens"], params["reasoning_effort"]), (2048, "low"))

    def test_reference_fallback(self):
        answers = {"sqa-1.mp4": {"base": "You stirred it twice.", "hint": [self.GOLD.replace(".", "!")]}}
        rec = self.decide("sqa-1:0", self.context(answers))
        self.assertEqual((rec["target"], rec["target_source"], rec["drop"]), (self.GOLD, "reference", None))
        self.assertEqual(rec["detail"]["hints"][0]["verdict"], "hint_copy")
        rec = self.decide("chrono-1:2", self.context({"chrono-1_q2.mp4": {"base": "Some oil."}}))
        self.assertEqual((rec["target"], rec["rule"]), ("You poured in some olive oil.", "qa"))

    def test_hint_filters(self):
        cases = {"I stirred the pot three times, per the note.": "hint_style_perspective",
                 "You stirred the pot three times, as the hint says.": "hint_filtered",
                 "": "no_hint_answer"}
        for answer, verdict in cases.items():
            rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": "No.", "hint": [answer]}}, good={answer}))
            self.assertEqual(rec["detail"]["hints"][0]["verdict"], verdict, answer)
            self.assertEqual(rec["target_source"], "reference")

    def test_silent_and_proactive_turns(self):
        ctx = self.context({})
        rec = self.decide("sqa-silent:0", ctx)
        self.assertEqual((rec["target"], rec["target_source"], self.policy.calls), (SILENT, "silent", []))
        alert = "Careful, the pan on the stove is about to boil over."
        ctx = self.context({"sqa-proactive.mp4": {"hint": [alert]}}, good={alert})
        rec = self.decide("sqa-proactive:0", ctx)
        self.assertEqual((rec["target"], rec["target_source"]), (alert, "own_hint"))
        self.assertEqual([c["kind"] for c in self.policy.calls], ["hint"])  # no first attempt without a question
        system = self.policy.calls[0]["messages"][0]["content"]
        self.assertIn("Your reply right now must convey these facts", system)
        self.assertNotIn("out loud", system)
        self.assertIn("Question: " + targets.NO_QUESTION, self.judge.prompts[-1][0])

    def test_question_leak_rules(self):
        leak = FakeLeak({"leaked benchmark": ["exact:qivd"], "stirred the pot": ["5gram_containment:heldout"]})
        rec = self.decide("sqa-leak:0", self.context({}, leak=leak))
        self.assertEqual((rec["drop"], self.policy.calls), ("question_leak", []))
        rec = self.decide("sqa-leak:0", self.context({}, leak=leak, leak_check={"question_hits": "reference"}))
        self.assertEqual((rec["target_source"], self.policy.calls), ("reference", []))
        answer = "You stirred the pot three times."
        rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": answer}}, good={answer}, leak=leak))
        self.assertEqual(rec["target_source"], "own_base")  # held-out-only question hit: kept, own answer allowed
        rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": answer}}, good={answer}, leak=leak,
                                                  leak_check={"question_hits": "reference"}))
        self.assertEqual(rec["target_source"], "reference")

    def test_answer_leak_falls_back(self):
        answer = "You stirred the pot three times today."
        leak = FakeLeak({"times today": ["8gram:audiomc"]})
        rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": answer}}, good={answer}, leak=leak))
        self.assertEqual((rec["target_source"], rec["detail"]["leak_blocked"]), ("reference", ["own_base"]))
        leak = FakeLeak({"three times": ["8gram:qivd"]})  # the reference leaks too
        rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": answer}}, good={answer}, leak=leak))
        self.assertEqual((rec["target"], rec["drop"]), (None, "reference_leak"))

    def test_hint_pass_knob(self):
        rec = self.decide("sqa-1:0", self.context({"sqa-1.mp4": {"base": "No."}}, qa={"hint_passes": []}))
        self.assertEqual((rec["target_source"], [c["kind"] for c in self.policy.calls]), ("reference", ["base"]))
        third = "You have stirred the pot three times so far."
        answers = {"sqa-1.mp4": {"base": "No.", "hint": ["You stirred it twice.", "You stirred it four times.", third]}}
        rec = self.decide("sqa-1:0", self.context(answers, good={third},
                                                  qa={"hint_passes": ["facts", "question", "perspective"]}))
        self.assertEqual((rec["target"], [h["pass"] for h in rec["detail"]["hints"]]),
                         (third, ["facts", "question", "perspective"]))
        notes = [c["messages"][0]["content"] for c in self.policy.calls if c["kind"] == "hint"]
        self.assertIn("Your reply right now must convey these facts", notes[0])
        self.assertTrue("out loud" in notes[1] and "You are the assistant" not in notes[1])
        self.assertTrue("out loud" in notes[2] and "You are the assistant" in notes[2])


class TestDialogue(Base):
    def test_own_answer_with_history(self):
        answer = "You took out a carton of milk."
        ctx = self.context({"mt-1_s1": {"base": answer}}, good={answer})
        rec = self.decide("mt-1:1", ctx)
        self.assertEqual((rec["target"], rec["target_source"]), (answer, "own_base"))
        msgs = self.policy.calls[0]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[2]["content"], "Yes, you opened the fridge.")
        prompt = self.judge.prompts[0][0]
        self.assertIn("12.0 user opens fridge\n14.5 user takes milk", prompt)
        self.assertIn("User: Did I open the fridge?\nAssistant: Yes, you opened the fridge.\nCurrent question:", prompt)

    def test_gate_then_hint(self):
        long_answer = "You took out " + "a carton of milk and " * 15 + "closed it."
        hinted = "You took the milk carton out of the fridge."
        ctx = self.context({"mt-1_s1": {"base": long_answer, "hint": [hinted]}}, good={hinted, long_answer})
        rec = self.decide("mt-1:1", ctx)
        self.assertEqual((rec["detail"]["base"]["verdict"], rec["target"], rec["target_source"]),
                         ("too_long", hinted, "own_hint"))
        note = self.policy.calls[1]["messages"][0]["content"]
        self.assertTrue(note.endswith(targets.PERSPECTIVE_TAIL["first"]))
        self.assertIn("keep who did each\naction", self.judge.prompts[0][0])  # the multi-turn fact prompt

    def test_reference_fallback_and_note_talk(self):
        rec = self.decide("mt-1:1", self.context({"mt-1_s1": {"base": "Milk.", "hint": ["Per the note, milk."]}},
                                                 good={"Per the note, milk."}))
        self.assertEqual((rec["target"], rec["target_source"], rec["drop"]),
                         ("You took out a carton of milk.", "reference", None))
        self.assertEqual((rec["detail"]["base"]["verdict"], rec["detail"]["hints"][0]["verdict"]),
                         ("rejected", "note_talk"))
        rec = self.decide("mt-1:1", self.context({"mt-1_s1": {"base": "Milk."}}, dialogue={"hint": False}))
        self.assertEqual((rec["target_source"], len(self.policy.calls)), ("reference", 1))

    def test_verified_answer_sharing_benchmark_text_falls_back(self):
        answer = "You took the milk carton out of the fridge."
        rec = self.decide("mt-1:1", self.context({"mt-1_s1": {"base": answer}}, good={answer},
                                                 leak=FakeLeak({"milk carton": ["8gram:heldout"]})))
        # any benchmark 8-gram blocks the verified answer; the reference does not share it and is kept
        self.assertEqual((rec["target"], rec["target_source"], rec["drop"]),
                         ("You took out a carton of milk.", "reference", None))
        self.assertEqual(rec["detail"]["leak_blocked"], ["own_base"])
        rec = self.decide("mt-1:1", self.context({"mt-1_s1": {"base": answer}}, good={answer},
                                                 leak=FakeLeak({"carton": ["8gram:heldout"]})))
        self.assertEqual((rec["target"], rec["drop"]), (None, "reference_leak"))  # the reference leaks too


class TestAudio(Base):
    def test_greedy_accepted(self):
        answer = "How about a chickpea curry with rice tonight?"
        ctx = self.context({"ao-1_t1": {"base": answer}}, good={answer})
        rec = self.decide("ao-1:1", ctx)
        self.assertEqual((rec["target"], rec["target_source"]), (answer, "own_base"))
        call = self.policy.calls[0]
        self.assertNotIn("mm_processor_kwargs", call["params"]["extra_body"])
        self.assertEqual([m["role"] for m in call["messages"]], ["user", "assistant", "user"])
        prompt, params = self.judge.prompts[0]
        self.assertIn("THE REPLY MUST TAKE INTO ACCOUNT (from earlier in the conversation, not restated by the user): "
                      "the user is vegetarian", prompt)
        self.assertIn("USER: Hi, I'm vegetarian and I'm planning a dinner for friends.", prompt)
        self.assertEqual(params["max_tokens"], 3000)

    def test_best_of_four(self):
        second, third = "How about a lentil curry with rice?", "How about a tofu stir fry with vegetables?"
        answers = {"ao-1_t1": {"base": "Steak.", "sample": ["Chicken wings.", second, third]}}
        ctx = self.context(answers, judge=FakeJudge({second, third}, scores={second: 8, third: 9}))
        rec = self.decide("ao-1:1", ctx)
        self.assertEqual((rec["target"], rec["target_source"]), (third, "own_sample"))
        samples = [c["params"] for c in self.policy.calls if c["kind"] == "sample"]
        self.assertEqual(len(samples), 3)
        self.assertEqual({(p["temperature"], p["top_p"]) for p in samples}, {(0.8, 0.95)})
        self.assertEqual(len({p["seed"] for p in samples}), 3)

    def test_no_sampling_outside_memory_types(self):
        rec = self.decide("ao-2:1", self.context({"ao-2_t1": {"base": "Okay."}}))
        self.assertEqual((rec["target"], rec["target_source"], len(self.policy.calls)),
                         ("Got it, a table for six.", "reference", 1))
        self.assertIn("WHAT THE USER FINALLY WANTS IN THIS TURN (after their own spoken corrections; retracted values "
                      "are wrong): a table for six", self.judge.prompts[0][0])

    def test_reference_after_best_of_four(self):
        answers = {"ao-1_t1": {"base": "Steak.", "sample": ["Chicken wings.", "Pork ribs.", "Beef stew."]}}
        rec = self.decide("ao-1:1", self.context(answers))
        self.assertEqual((rec["target"], rec["target_source"]), ("How about a chickpea curry with rice?", "reference"))
        self.assertEqual([a["sample"] for a in rec["detail"]["answers"]], [0, 1, 2, 3])
        leak = FakeLeak({"chickpea curry": ["8gram:heldout"]})
        rec = self.decide("ao-1:1", self.context({"ao-1_t1": {"base": "Steak.", "sample": ["", "", ""]}}, leak=leak))
        self.assertEqual((rec["target"], rec["drop"]), (None, "reference_leak"))

    def test_mechanical_checks(self):
        cases = [("ao-1:1", "ao-1_t1", ("How about a big pasta dinner with cheese?", "length"), "truncated"),
                 ("ao-3:1", "ao-3_t1", "Oatmeal with fresh berries and a spoon of honey on top.", "rule_max_words"),
                 ("ao-1:0", "ao-1_t0", "Hi, I'm vegetarian and I'm planning a dinner for friends.", "echo"),
                 ("ao-1:1", "ao-1_t1", "I can't hear the audio clearly.", "meta")]
        for example_id, marker, answer, why in cases:
            ctx = self.context({marker: {"base": answer, "sample": ["", "", ""]}})
            rec = self.decide(example_id, ctx)
            self.assertEqual(rec["detail"]["answers"][0]["mech"], why, answer)
        ctx = self.context({"ao-3_t1": {"base": "Oatmeal with fruit, quick and easy."}},
                           good={"Oatmeal with fruit, quick and easy."})
        rec = self.decide("ao-3:1", ctx)
        self.assertEqual(rec["target_source"], "own_base")
        self.assertIn("STANDING INSTRUCTIONS IN FORCE FOR THIS REPLY (given earlier by the user and not withdrawn):\n"
                      "- Keep every answer under 8 words.", self.judge.prompts[0][0])


class TestReferenceMode(Base):
    def test_reference_targets(self):
        opts = targets.settings({"targets": {"mode": "reference"}})
        ctx = targets.Context(opts, None, None, FakeLeak({"leaked benchmark": ["exact:qivd"],
                                                          "chickpea": ["8gram:qivd"]}))
        recs = {eid: targets.decide(ex, ctx, "fp") for eid, ex in self.exs.items()}
        self.assertEqual(recs["sqa-leak:0"]["drop"], "question_leak")
        self.assertEqual(recs["ao-1:1"]["drop"], "reference_leak")
        self.assertEqual(recs["sqa-silent:0"]["target"], SILENT)
        kept = [r for r in recs.values() if r["target_source"] == "reference"]
        self.assertTrue(all(r["target"] == self.exs[r["example_id"]]["reference"] for r in kept))
        self.assertEqual(len(kept), len(self.exs) - 3)


class TestRun(Base):
    def own_answers(self) -> tuple[dict, set]:
        """Every request answered with the example's reference (accepted by the judge)."""
        answers, good = {}, set()
        for ex in self.exs.values():
            media = ex["users"][-1].get("video") or ex["users"][-1].get("audio")
            marker = Path(media).name
            answers[marker] = {"base": ex["reference"], "hint": [ex["reference"] + " Watch out."]}
            good |= {ex["reference"], ex["reference"] + " Watch out."}
        return answers, good

    def test_run_resume_limit_and_dry_run(self):
        answers, good = self.own_answers()
        cfg = self.cfg(llm={"policy": {"base_url": "http://x"}})
        out = mixture.out_dir(cfg)
        logs = []
        self.assertEqual(targets.run(cfg, dry_run=True, leak=None, log=logs.append), 0)
        self.assertFalse(out.exists())
        plan = json.loads(logs[0])
        self.assertEqual(plan["todo_by_rule"], {rule: len(ids) for rule, ids in EXPECTED.items()})
        policy, judge = FakePolicy(answers), FakeJudge(good)
        self.assertEqual(targets.run(cfg, limit=2, judge=judge, policy=policy, leak=None, media=self.media,
                                     log=lambda s: None), 0)
        self.assertEqual(len(mixture.read_records(out / "targets.jsonl")), 2)
        self.assertEqual(targets.run(cfg, judge=judge, policy=policy, leak=None, media=self.media,
                                     log=lambda s: None), 0)
        recs = {r["example_id"]: r for r in mixture.read_records(out / "targets.jsonl")}
        self.assertEqual(set(recs), set(self.exs))
        self.assertEqual(recs["sqa-proactive:0"]["target_source"], "own_hint")
        self.assertEqual(recs["sqa-silent:0"]["target_source"], "silent")
        self.assertTrue(all(r["target_source"] == "own_base" for eid, r in recs.items()
                            if eid not in ("sqa-proactive:0", "sqa-silent:0")))
        calls = len(policy.calls)
        self.assertEqual(targets.run(cfg, judge=judge, policy=policy, leak=None, media=self.media,
                                     log=lambda s: None), 0)
        self.assertEqual(len(policy.calls), calls)  # resumed: nothing left to do
        report = json.loads((out / "targets.report.json").read_text())
        self.assertEqual(report["finished"], len(self.exs))
        self.assertEqual(sum(sum(v.values()) for v in report["by_rule"].values()), len(self.exs))
        self.assertEqual(report["by_rule"]["dialogue"], {"own_base": 3})
        built = mixture.build(cfg, media=self.media, log=lambda s: None)
        self.assertEqual(built["rows"], len(self.exs))  # full collection: every kept turn has a row

    def test_failed_requests_are_retried_next_run(self):
        answers, good = self.own_answers()
        cfg = self.cfg(llm={"policy": {"base_url": "http://x"}})
        down = FakeJudge(good, fail=10 ** 6)
        code = targets.run(cfg, judge=down, policy=FakePolicy(answers), leak=None, media=self.media, workers=2,
                           log=lambda s: None)
        self.assertEqual(code, 1)
        written = {r["example_id"] for r in mixture.read_records(mixture.out_dir(cfg) / "targets.jsonl")}
        self.assertEqual(written, {"sqa-silent:0"})  # the only example that needs no judge call
        code = targets.run(cfg, judge=FakeJudge(good), policy=FakePolicy(answers), leak=None, media=self.media,
                           log=lambda s: None)
        self.assertEqual(code, 0)
        self.assertEqual(len(mixture.read_records(mixture.out_dir(cfg) / "targets.jsonl")), len(self.exs))

    def test_shards_and_changed_examples(self):
        answers, good = self.own_answers()
        cfg = self.cfg(llm={"policy": {"base_url": "http://x"}})
        for shard in range(2):
            targets.run(cfg, shard=shard, num_shards=2, judge=FakeJudge(good), policy=FakePolicy(answers), leak=None,
                        media=self.media, log=lambda s: None)
        files = sorted(p.name for p in mixture.out_dir(cfg).glob("targets*.jsonl"))
        self.assertEqual(files, ["targets.00-of-02.jsonl", "targets.01-of-02.jsonl"])
        exs = mixture.build_examples(collection())[0]
        self.assertEqual(len(mixture.load_targets(mixture.out_dir(cfg), exs, cfg["targets"])), len(exs))
        cfg["targets"]["qa"] = {"hint_passes": []}  # new settings: every finished target is stale
        self.assertEqual(mixture.load_targets(mixture.out_dir(cfg), exs, cfg["targets"]), {})

    def test_cli_dry_run_reference_mode(self):
        cfg = self.cfg(targets={"mode": "reference", "leak_check": {"enabled": False}})
        path = self.root / "sft.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(targets.main(["--config", str(path), "--dry_run"]), 0)
            self.assertEqual(targets.main(["--config", str(path), "--limit", "3"]), 0)
            recs = mixture.read_records(mixture.out_dir(cfg) / "targets.jsonl")
            self.assertEqual(len(recs), 3)
            self.assertEqual(targets.main(["--config", str(path)]), 0)
        recs = mixture.read_records(mixture.out_dir(cfg) / "targets.jsonl")
        self.assertEqual(len(recs), len(self.exs))
        self.assertTrue(all(r["mode"] == "reference" for r in recs))


if __name__ == "__main__":
    unittest.main()
