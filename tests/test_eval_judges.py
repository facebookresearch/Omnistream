#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the graders (`eval.grader`) and scorers of the evaluation package.

* Grader B (`eval.grader.grade_one`): the `_INDOMAIN_PROMPT` hash pinned by `eval.scoring.streaming_summary`,
  the decoding of its requests (reasoning effort high, temperature 0, top_p 1, 11,264 output tokens).
* Grader A (`eval.grader.grade_answer`): the deterministic decline / polarity rules and the LLM fallback.
* Streaming scoring (`eval.scoring.streaming`, `eval.scoring.streaming_summary`): the Grader B scorer commands
  (valid for the scorer modules' own argument parsers), the strict summary reader and the score file.
* Campaign scoring (`eval.scoring.campaign`): the metric record of every campaign dataset.

Runs from the repository root under python3.9 with only PyYAML (no network: the grader endpoints are faked):

    python3.9 -m unittest tests.test_eval_judges
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

from eval.scoring import streaming as stream_scoring

REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="omnistream_eval_judges_"))
PUBLISHED_INDOMAIN_SHA256 = "27ee5f0749db43c70dbd6fa8aaba5bafa6424b1a7337043489081bef29e313a6"
_SAVED_ENV: Dict[str, str] = {}


def setUpModule() -> None:
    _SAVED_ENV.update(os.environ)
    os.environ.update({"OMNISTREAM_REPO": str(REPO), "OMNISTREAM_STORAGE": str(TMP / "s"), "OMNISTREAM_WORKSPACE": str(TMP / "w")})


def tearDownModule() -> None:
    os.environ.clear()
    os.environ.update(_SAVED_ENV)


@contextlib.contextmanager
def fake_requests():
    """Provide a `requests` module if the environment has none (Grader B posts with it)."""
    if "requests" in sys.modules or importlib.util.find_spec("requests") is not None:
        yield
        return
    module = types.ModuleType("requests")
    module.post = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("network disabled"))
    sys.modules["requests"] = module
    try:
        yield
    finally:
        sys.modules.pop("requests", None)


def campaign_scoring() -> Any:
    """`eval.scoring.campaign` (imports the harness, which reads OMNISTREAM_STORAGE: import after setUpModule)."""
    return importlib.import_module("eval.scoring.campaign")


def import_judged(name: str) -> Any:
    """Import a module that imports the graders (and with them `requests`)."""
    with fake_requests():
        return importlib.import_module(name)


class JudgePromptsTest(unittest.TestCase):
    def test_judge_b_prompt_hash(self):
        grader = import_judged("eval.grader")
        summary = import_judged("eval.scoring.streaming_summary")
        self.assertEqual(hashlib.sha256(grader._INDOMAIN_PROMPT.encode("utf-8")).hexdigest(), PUBLISHED_INDOMAIN_SHA256)
        self.assertEqual(summary.PUBLISHED_PROMPT_SHA256, PUBLISHED_INDOMAIN_SHA256)
        self.assertEqual(summary.assert_published_judge(), PUBLISHED_INDOMAIN_SHA256)
        with mock.patch.object(grader, "_INDOMAIN_PROMPT", grader._INDOMAIN_PROMPT + " "):
            with self.assertRaises(SystemExit):
                summary.assert_published_judge()

    def test_judge_b_settings(self):
        grader = import_judged("eval.grader")
        args = grader._DEFAULT_GRADER_ARGS
        self.assertEqual((args["temperature"], args["top_p"], args["k"], args["mods"]), (0.0, 1.0, 1, ("reasoning-high",)))
        self.assertEqual((stream_scoring.JUDGE_B_MAX_OUTPUT_TOKENS, campaign_scoring().JUDGE_B_MAX_TOKENS), (11264, 11264))


class AnswerJudgeRulesTest(unittest.TestCase):
    RECORDS = [
        {"question": "Is it on?", "ref": "<no need to response>", "pred": "<no need to response>"},
        {"question": "Is it on?", "ref": "No, not yet.", "pred": ""},
        {"question": "Did I press it?", "ref": "Yes, a second ago.", "pred": "No, you did not."},
        {"question": "Did I press it?", "ref": "No, you haven't done that yet.", "pred": "HEARD: did I\nANSWER: No, the reset button is untouched."},
        {"question": "What am I holding?", "ref": "A red mug.", "pred": "ANSWER: a mug"},
    ]

    def _grade(self, module, replies):
        calls = []

        def urlopen(request, timeout=0):
            body = json.loads(request.data)
            calls.append((body["model"], body["max_tokens"], body["messages"][0]["content"][:40], body["messages"][1]["content"]))
            reply = replies.pop(0)
            if reply is None:
                raise OSError("down")
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

        with mock.patch.object(module.urllib.request, "urlopen", urlopen):
            return [module.grade_answer(record) for record in self.RECORDS], calls

    def test_rules(self):
        grader = import_judged("eval.grader")
        results, calls = self._grade(grader, ['{"contradicts": false}', '{"correct": true}'])
        self.assertEqual(results, [(True, "decline"), (False, "decline"), (False, "polarity-mismatch"), (True, "polarity+contradiction"), (True, "llm")])
        self.assertEqual(len(calls), 2)
        results, _calls = self._grade(grader, [None, None])
        self.assertEqual(results[3:], [(True, "polarity-match"), (False, "judge-error")])


class JudgeBRequestTest(unittest.TestCase):
    RECORD = {"bench": "indomain", "question": "Where is it?", "ground_truth": "On the shelf.", "final_response": "On the shelf."}

    def _body(self, module):
        sent = []

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "REASONING: matches.\n{'score': 1}"}, "finish_reason": "stop"}]}

        def post(url, json=None, timeout=0):
            sent.append((url, json))
            return Response()

        settings = {"URL": "http://grader/v1/chat/completions", "MODEL": "gptoss", "MAX_TOKENS": 11264}
        with mock.patch.object(module, "requests", types.SimpleNamespace(post=post)), mock.patch.multiple(module, **settings):
            return module.grade_one(dict(self.RECORD)), sent

    def test_request(self):
        result, sent = self._body(import_judged("eval.grader"))
        self.assertEqual(result[0], 1)
        url, body = sent[0]
        self.assertEqual(url, "http://grader/v1/chat/completions")
        self.assertEqual((body["model"], body["temperature"], body["top_p"], body["n"], body["max_tokens"], body["reasoning_effort"]), ("gptoss", 0.0, 1.0, 1, 11264, "high"))


class SemanticGraderTest(unittest.TestCase):
    def test_request_and_verdict(self):
        grader = import_judged("eval.grader")
        calls = []

        class Completions:
            def __init__(self, replies):
                self.replies = replies

            def create(self, **kwargs):
                calls.append(kwargs)
                message = types.SimpleNamespace(content=self.replies.pop(0))
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        judge = grader.SemanticJudge(None)
        self.assertIsNone(judge.score("q", "a cup", "a cup"))  # no endpoint: no verdict
        judge.endpoint, judge.enabled = {"model": "served", "base_url": "http://grader/v1"}, True
        judge.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions(['{"correct": true, "reason": "same"}', "no json"])))
        self.assertTrue(judge.score("What is it?", "a cup", "the cup"))
        self.assertIsNone(judge.score("What is it?", "a cup", "the cup"))
        self.assertEqual((calls[0]["model"], calls[0]["temperature"], calls[0]["max_tokens"], calls[0]["extra_body"]), ("served", 0.0, 2048, {"reasoning_effort": "low"}))
        self.assertEqual(calls[0]["messages"][0], {"role": "system", "content": grader.SEMANTIC_SYSTEM})


class StreamScoringTest(unittest.TestCase):
    def _summary(self, groups, judged, accuracy=0.43, status="complete"):
        path = TMP / f"summary_{judged}_{status}_{len(groups)}.json"
        path.write_text(json.dumps({"status": status, "judge_b": {"judge_coverage": 1.0, "judged_turns": judged, "turn_accuracy": accuracy, "repaired_turns": 2, "groups": {g: {"turn_accuracy": accuracy, "expected_turns": judged} for g in groups}}, "native_metrics": {"omnimmi": {"tasks": {"AP": {"choice_accuracy": 0.5}}}}}))
        return path

    def test_semantic_reader(self):
        spec = stream_scoring.BENCHMARKS["egoconv"]
        result = stream_scoring.read_semantic_summary(spec, self._summary(["wearable_ai_convqa"], 4415))
        self.assertEqual((round(result["score_percent"], 6), result["judged_units"], result["repaired_turns"]), (43.0, 4415, 2))
        for path in (self._summary(["wearable_ai_convqa"], 4414), self._summary(["omnimmi:SG"], 4415), self._summary(["wearable_ai_convqa"], 4415, status="partial")):
            with self.assertRaises(stream_scoring.ScoreError):
                stream_scoring.read_semantic_summary(spec, path)
        omnimmi = stream_scoring.read_semantic_summary(stream_scoring.BENCHMARKS["omnimmi"], self._summary(["omnimmi:MD", "omnimmi:SG", "omnimmi:SI"], 1690))
        self.assertEqual(omnimmi["native_tasks_not_in_scalar"]["AP_choice_accuracy_percent"], 50.0)

    def test_denominators(self):
        specs = stream_scoring.BENCHMARKS
        self.assertEqual((specs["egoconv"].expected_units, specs["omnimmi"].expected_units, specs["audiomc"].expected_units), (4415, 1690, 1712))
        self.assertEqual(specs["omnimmi"].required_groups, {"omnimmi:MD", "omnimmi:SG", "omnimmi:SI"})

    def test_scorer_commands(self):
        args = (Path("/r/predictions.jsonl"), Path("/r"), "http://j/v1", "gptoss", 32)
        semantic = stream_scoring.judge_b_semantic_command(*args)
        audiomc = stream_scoring.judge_b_audiomc_command(*args)
        self.assertEqual(
            semantic,
            [sys.executable, "-m", "eval.scoring.streaming_judge", "--predictions", "/r/predictions.jsonl", "--cache_jsonl", "/r/judge_b_per_turn.jsonl",
             "--out_json", "/r/judge_b_summary.json", "--base_url", "http://j/v1", "--model", "gptoss", "--max_output_tokens", "11264",
             "--retries", "0", "--workers", "32", "--repair_cached_errors"],
        )
        self.assertEqual(
            audiomc,
            [sys.executable, "-m", "eval.scoring.audiomc", "--predictions", "/r/predictions.jsonl", "--cache_jsonl", "/r/judge_b_per_rubric.jsonl",
             "--out_json", "/r/judge_b_summary.json", "--base_url", "http://j/v1", "--model", "gptoss", "--workers", "32", "--temperature", "0",
             "--top_p", "1", "--reasoning_effort", "high", "--retries", "5", "--max_output_tokens", "11264", "--max_tokens_field", "max_tokens"],
        )
        # Every flag is accepted by the scorer module's own parser.
        judge_b = import_judged("eval.scoring.streaming_judge")
        parsed = judge_b.build_arg_parser().parse_args(semantic[3:])
        self.assertEqual((parsed.max_output_tokens, parsed.retries, parsed.repair_cached_errors), (11264, 0, True))
        rubric = importlib.import_module("eval.scoring.audiomc")
        parsed = rubric.build_arg_parser().parse_args(audiomc[3:])
        self.assertEqual((parsed.reasoning_effort, float(parsed.temperature), float(parsed.top_p)), ("high", 0.0, 1.0))
        env = stream_scoring.module_env()
        self.assertEqual(env["PYTHONPATH"].split(":")[0], str(stream_scoring.repo()))


class CampaignMetricsTest(unittest.TestCase):
    def test_metric_records(self):
        cases = {
            "qivd": ({"accuracy": 0.5, "expected": 2900, "scored": 2900}, ("judge_a_accuracy", 0.5, 2900, 2900)),
            "omnistream_single": ({"accuracy": 0.25, "expected": 1334, "scored": 1334}, ("judge_a_accuracy", 0.25, 1334, 1334)),
            "convqa": ({"llm_judge_accuracy": 0.75, "num_turns": 787, "llm_judge_coverage": 1.0}, ("convqa_llm_judge_accuracy", 0.75, 787, 787)),
            "audiomc": (
                {"overall": {"observed_pass_fraction_of_expected": 0.625, "expected_rubrics": 1712, "judged_rubrics": 1712}},
                ("audiomc_dataset_card_rubric_gptoss20b_pass", 0.625, 1712, 1712),
            ),
        }
        for name, (metrics, (namespace, score, expected, scored)) in cases.items():
            record = campaign_scoring()._metric_record(name, metrics)
            self.assertEqual(record, {"metric_namespace": namespace, "score": score, "expected": expected, "scored": scored}, name)


class StreamSummaryTest(unittest.TestCase):
    def test_publish_payload(self):
        module = import_judged("eval.scoring.streaming_summary")
        out = TMP / "egoconv"
        out.mkdir(exist_ok=True)
        (out / "generation_summary.json").write_text(json.dumps({"alias": "run_a", "model_registry_name": "gemma_4_e4b_it_sft", "adapter": "/a"}))
        target = module.publish("run_a", "egoconv", out, {"score_percent": 50.0, "judged_units": 4415, "summary": str(out / "judge_b_summary.json")}, module.saj.BENCHMARKS["egoconv"])
        payload = json.loads(target.read_text())
        self.assertEqual((payload["score_percent"], payload["expected"], payload["scored"], payload["metric_namespace"]), (50.0, 4415, 4415, "judge_b_gptoss20b_indomain_semantic_accuracy"))
        with self.assertRaises(SystemExit):
            module.publish("run_a", "egoconv", out, {"score_percent": 0.5, "judged_units": 4415, "summary": ""}, module.saj.BENCHMARKS["egoconv"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
