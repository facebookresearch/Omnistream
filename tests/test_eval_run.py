#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for `eval.run` and `configs/eval/*.yaml`.

* The resolved plan of every benchmark x backbone (dry run): campaign table, worker / merge / score commands,
  environment and media budget, Nemotron limits, streaming GPU groups and runner flags, judge profiles. Every
  step runs a module of the package (`python -m eval....`) or a script that exists, with the repository root
  first on PYTHONPATH.
* The in-process steps: campaign publishing, streaming manifest audit, prediction validation.
* Parallel shards and the judge server lifecycle, with fake torch / ffmpeg / judge processes.

Runs from the repository root under python3.9 with only PyYAML:

    python3.9 -m unittest tests.test_eval_run
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any, Dict, Iterator, List

from eval import run

# The plans are built relative to `run.REPO` (OMNISTREAM_REPO, else this checkout).
REPO = run.REPO
TMP = Path(tempfile.mkdtemp(prefix="omnistream_eval_run_"))
STORAGE = TMP / "storage"
WORKSPACE = TMP / "workspace"
PY = "/env/bin/python"
_ENV = {"OMNISTREAM_REPO": str(REPO), "OMNISTREAM_STORAGE": str(STORAGE), "OMNISTREAM_WORKSPACE": str(WORKSPACE)}
_SAVED_ENV: Dict[str, str] = {}


def setUpModule() -> None:
    _SAVED_ENV.update(os.environ)
    os.environ.update(_ENV)
    os.environ.pop("PYTHONPATH", None)


def tearDownModule() -> None:
    os.environ.clear()
    os.environ.update(_SAVED_ENV)


def plan(*argv: str) -> Dict[str, Any]:
    """Return the dry-run plan JSON of `python -m eval.run argv`."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = run.main(list(argv) + ["--dry_run", "--python", PY])
    assert code == 0
    return json.loads(buffer.getvalue())


def step(plan_json: Dict[str, Any], name_prefix: str) -> Dict[str, Any]:
    matches = [s for s in plan_json["steps"] if s["name"].startswith(name_prefix)]
    assert len(matches) == 1, (name_prefix, [s["name"] for s in plan_json["steps"]])
    return matches[0]


class ConfigTest(unittest.TestCase):
    def test_every_benchmark_and_backbone_resolves(self):
        for benchmark in run.BENCHMARKS:
            for backbone in run.BACKBONES:
                for checkpoint in ([], ["--checkpoint", "/ckpt/run_a/checkpoint-100"]):
                    result = plan("--benchmark", benchmark, "--backbone", backbone, *checkpoint)
                    self.assertEqual(result["benchmarks"], [benchmark])
                    stages = [s["stage"] for s in result["steps"]]
                    self.assertEqual(stages, sorted(stages, key=list(run.STAGES[result["protocol"]]).index))

    def test_manifests_and_counts(self):
        expected = {
            "qivd": ("campaign", "benchmarks/qivd/qivd_repeat_2fps.jsonl", 2900),
            "omnistream_st": ("campaign", "data/export/bench/omnistream_bench_single_turn.jsonl", 1334),
            "omnistream_mt": ("campaign", "data/export/bench/omnistream_bench_multi_turn.jsonl", 317),
            "audiomc": ("campaign", "benchmarks/audiomc/audiomc.jsonl", 452),
        }
        for benchmark, (protocol, manifest, rows) in expected.items():
            cfg = run.load_benchmark_config(benchmark)
            self.assertEqual(cfg["protocol"], protocol)
            self.assertEqual(cfg["manifest"], str(WORKSPACE / manifest))
            self.assertEqual(cfg["campaign_dataset"]["expected_rows"], rows)
        self.assertEqual(run.load_benchmark_config("egoconv")["expected"], {"conversations": 700, "turns": 4415})
        self.assertEqual(run.load_benchmark_config("omnimmi")["expected"], {"conversations": 1400, "turns": 6074})
        self.assertEqual(run.load_benchmark_config("omnimmi")["metric"]["expected"], 1690)

    def test_decoding_is_fixed(self):
        config_dir = TMP / "configs_decoding"
        shutil.copytree(REPO / "configs" / "eval", config_dir)
        path = config_dir / "qivd.yaml"
        path.write_text(path.read_text() + "decoding: {do_sample: false, max_new_tokens: 512}\n")
        with self.assertRaises(SystemExit):
            run.load_benchmark_config("qivd", config_dir)

    def test_invalid_combinations(self):
        for argv in (
            ["--benchmark", "qivd,egoconv", "--backbone", "gemma4"],
            ["--benchmark", "egoconv,omnimmi", "--backbone", "gemma4"],
            ["--benchmark", "unknown", "--backbone", "gemma4"],
            ["--benchmark", "qivd", "--backbone", "gemma4", "--stage", "generate", "--shard_index", "1"],
            ["--benchmark", "egoconv", "--backbone", "gemma4", "--stage", "publish"],
            ["--benchmark", "qivd", "--backbone", "nemotron", "--stage", "generate", "--shard_index", "0", "--num_shards", "4"],
        ):
            with self.assertRaises(SystemExit, msg=argv):
                run.build_plan(run.build_arg_parser().parse_args(argv))


def commands(plan_json: Dict[str, Any]) -> Iterator[List[str]]:
    """Yield every subprocess command of a plan (steps, parallel shards, judge servers)."""
    for item in plan_json["steps"]:
        if "command" in item:
            yield item["command"]
        for shard in item.get("parallel", []):
            yield shard["command"]
        if item.get("grader", {}).get("command"):
            yield item["grader"]["command"]


class EntryPointsTest(unittest.TestCase):
    """Every step runs `python -m <module of this repository>` or a script that exists."""

    def test_modules_and_scripts_exist(self):
        modules, scripts = set(), set()
        for benchmark in run.BENCHMARKS:
            for backbone in run.BACKBONES:
                for checkpoint in ([], ["--checkpoint", "/ckpt/run_a/checkpoint-100"]):
                    for command in commands(plan("--benchmark", benchmark, "--backbone", backbone, *checkpoint)):
                        # Nemotron wraps the client command: bash nemotron_servers.sh LOG_DIR N -- COMMAND...
                        for index, part in enumerate(command):
                            if part == "-m" and command[index - 1] == PY:
                                modules.add(command[index + 1])
                        if command[0] == "bash" and command[1] != "-c":
                            scripts.add(command[1])
                        elif command[:2] == ["bash", "-c"]:
                            scripts.add(command[2].split()[1])
        self.assertEqual(
            modules,
            {
                "sft.adapters.strip_thinker_prefix",
                "eval.preflight",
                "eval.generate.campaign",
                "eval.scoring.campaign",
                "eval.generate.streaming_shards",
                "eval.scoring.streaming_summary",
            },
        )
        for module in modules:
            self.assertTrue((REPO / (module.replace(".", "/") + ".py")).is_file(), module)
        self.assertEqual(
            scripts,
            {str(REPO / "eval" / name) for name in ("models/serve_nemotron.sh", "models/nemotron_servers.sh", "serve_grader.sh")},
        )
        for script in scripts:
            self.assertTrue(Path(script).is_file(), script)

    def test_launchers_export_the_repository(self):
        export = 'export PYTHONPATH="${OMNISTREAM_REPO}${PYTHONPATH:+:${PYTHONPATH}}"'
        for path in sorted((REPO / "eval").rglob("*")):
            if path.suffix not in (".sh", ".sbatch") or path.name in ("serve_nemotron.sh", "resolve_grader.sh"):
                continue
            self.assertIn(export, path.read_text(), path)
        # serve_nemotron.sh is sourced by nemotron_servers.sh; its one Python call (the LoRA merge) sets the path.
        self.assertIn('PYTHONPATH="${repo}${PYTHONPATH:+:${PYTHONPATH}}"', (REPO / "eval/models/serve_nemotron.sh").read_text())
        for path in sorted((REPO / "eval" / "slurm").glob("*")):
            text = path.read_text()
            self.assertNotIn("eval/run.py", text, path)
            if "eval.run" in text and path.suffix == ".sbatch":
                self.assertIn("-m eval.run", text, path)


class CampaignPlanTest(unittest.TestCase):
    def setUp(self):
        self.result = plan(
            "--benchmark", "qivd,omnistream_st", "--backbone", "qwen3_omni",
            "--checkpoint", "/ckpt/run_a/checkpoint-100", "--run_id", "run_a",
        )
        self.campaign = str(WORKSPACE / "campaigns" / "run_a" / "qivd-omnistream_st_campaign.json")
        self.out = str(WORKSPACE / "campaigns" / "run_a" / "qivd-omnistream_st")
        self.adapter = str(WORKSPACE / "adapters" / "run_a" / "qivd-omnistream_st")
        self.model_dir = str(STORAGE / "models" / "Qwen3-Omni-30B-A3B-Instruct")

    def test_campaign_table(self):
        self.assertEqual(
            self.result["settings"]["campaign_table"],
            {
                "schema": "multimodal_model_campaign/v1",
                "datasets": [
                    {"name": "qivd", "kind": "audioq", "path": str(WORKSPACE / "benchmarks/qivd/qivd_repeat_2fps.jsonl"), "expected_rows": 2900, "include_video_audio": True},
                    {"name": "omnistream_single", "kind": "audioq", "path": str(WORKSPACE / "data/export/bench/omnistream_bench_single_turn.jsonl"), "expected_rows": 1334, "include_video_audio": True},
                ],
            },
        )

    def test_environment(self):
        env = self.result["env"]
        for key, value in {"FPS": "2", "FPS_MAX_FRAMES": "45", "VIDEO_MAX_PIXELS": "100352", "VIDEO_MIN_PIXELS": "25088", "USE_AUDIO_IN_VIDEO": "true", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_XET": "1", "QWEN3_OMNI_DIR": self.model_dir}.items():
            self.assertEqual(env[key], value, key)
        self.assertEqual(env["PYTHONPATH"], str(REPO))  # the repository root only (no caller PYTHONPATH here)
        self.assertEqual(run._pythonpath(["/site"], "/caller"), f"{REPO}:/site:/caller")

    def test_commands(self):
        prefix = [PY, "-m", "eval.generate.campaign"]
        self.assertEqual(step(self.result, "normalize adapter")["command"], [PY, "-m", "sft.adapters.strip_thinker_prefix", "--adapter", "/ckpt/run_a/checkpoint-100", "--out", self.adapter])
        self.assertEqual(step(self.result, "preflight")["command"], [PY, "-m", "eval.preflight", "--model", "qwen3_omni_30b_sft", "--model-dir", self.model_dir, "--adapter", self.adapter])
        self.assertEqual(
            step(self.result, "validate campaign")["command"],
            prefix + ["generate", "--campaign", self.campaign, "--out_root", self.out, "--num_shards", "1", "--shard_index", "0", "--backend", "local", "--model", "qwen3_omni_30b_sft", "--model_alias", "run_a", "--use_audio_in_video", "--dry_run"],
        )
        shards = step(self.result, "generate")["parallel"]
        self.assertEqual([s["env"]["CUDA_VISIBLE_DEVICES"] for s in shards], ["0,1", "2,3"])
        for index, shard in enumerate(shards):
            self.assertEqual(
                shard["command"],
                prefix + ["generate", "--campaign", self.campaign, "--out_root", self.out, "--num_shards", "2", "--shard_index", str(index), "--backend", "local", "--model", "qwen3_omni_30b_sft", "--model_alias", "run_a", "--use_audio_in_video", "--resume", "--retry_failures", "--adapter", self.adapter],
            )
            for key, value in {"TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "FORCE_QWENVL_VIDEO_READER": "decord"}.items():
                self.assertEqual(shard["env"][key], value)
        self.assertEqual(
            step(self.result, "merge")["command"],
            prefix + ["merge", "--campaign", self.campaign, "--out_root", self.out, "--model_alias", "run_a", "--model_registry_name", "qwen3_omni_30b_sft", "--base_model", self.model_dir, "--adapter", self.adapter, "--num_shards", "2"],
        )
        score = step(self.result, "score")
        url = "http://127.0.0.1:18000/v1"
        self.assertEqual(
            score["command"],
            [PY, "-m", "eval.scoring.campaign", "--campaign", self.campaign, "--result_root", self.out, "--judge_a_endpoint", json.dumps({"model": "openai/gpt-oss-20b", "base_url": url}, separators=(",", ":")), "--judge_b_base_url", url, "--judge_model", "openai/gpt-oss-20b", "--workers", "16"],
        )
        self.assertEqual(score["env"]["GPTOSS_MAX_TOKENS"], "11264")
        self.assertEqual(score["grader"]["profile"], "campaign")
        self.assertEqual(score["grader"]["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual([s["name"] for s in self.result["steps"] if s["stage"] == "publish"], ["publish qivd", "publish omnistream_st"])

    def test_pretrained_and_gemma(self):
        result = plan("--benchmark", "audiomc", "--backbone", "gemma4", "--run_id", "base")
        self.assertEqual(result["settings"]["model_registry_name"], "gemma_4_e4b_it")
        self.assertFalse([s for s in result["steps"] if s["name"].startswith("normalize")])
        self.assertEqual(result["env"]["GEMMA4_IT_DIR"], str(STORAGE / "models/gemma-4-E4B-it"))
        self.assertEqual(result["settings"]["campaign_table"]["datasets"][0], {"name": "audiomc", "kind": "external", "path": str(WORKSPACE / "benchmarks/audiomc/audiomc.jsonl"), "expected_rows": 452, "include_video_audio": False, "history_mode": "gold"})
        merge = step(result, "merge")["command"]
        self.assertEqual(merge[merge.index("--adapter") + 1], "")

    def test_nemotron_multiturn(self):
        result = plan("--benchmark", "omnistream_mt", "--backbone", "nemotron", "--checkpoint", "/ckpt/n/checkpoint-115", "--run_id", "nemo")
        merged_dir = str(WORKSPACE / "merged" / "nemo")
        self.assertEqual(result["env"]["NEMOTRON_LIMIT_VIDEO"], "16")
        self.assertEqual(result["env"]["NEMOTRON_OMNI_DIR"], merged_dir)
        merge_lora = step(result, "merge LoRA")
        self.assertEqual(merge_lora["env"]["RUN_CHECKPOINT"], "/ckpt/n/checkpoint-115")
        self.assertEqual(merge_lora["command"], ["bash", "-c", f"source {REPO / 'eval/models/serve_nemotron.sh'} && nemotron_prepare_weights"])
        generate = step(result, "generate")
        command = generate["command"]
        self.assertEqual(command[:5], ["bash", str(REPO / "eval/models/nemotron_servers.sh"), str(WORKSPACE / "campaigns/nemo/omnistream_mt"), "32", "--"])
        self.assertIn("{shard}", command)
        self.assertEqual(command[5:8], [PY, "-m", "eval.generate.campaign"])
        self.assertNotIn("--adapter", command)
        self.assertEqual(generate["env"]["NEMOTRON_SERVE_DIR"], merged_dir)
        merge = step(result, "merge shards")["command"]
        self.assertEqual(merge[merge.index("--num_shards") + 1], "32")
        self.assertEqual(merge[merge.index("--model_registry_name") + 1], "nemotron3_nano_omni_vllm")
        self.assertEqual(result["settings"]["campaign_table"]["datasets"][0]["history_mode"], "predicted")
        self.assertNotIn("NEMOTRON_LIMIT_VIDEO", plan("--benchmark", "qivd", "--backbone", "nemotron")["env"])

    def test_smoke_external_judge_and_shards(self):
        smoke = plan("--benchmark", "qivd", "--backbone", "qwen3_omni", "--limit", "8")
        self.assertEqual({s["stage"] for s in smoke["steps"]}, {"prepare", "generate", "merge"})
        self.assertEqual(step(smoke, "merge")["command"][-2:], ["--limit", "8"])
        external = plan("--benchmark", "qivd", "--backbone", "qwen3_omni", "--grader_url", "http://grader:9000/v1", "--grader_model", "served")
        self.assertEqual(step(external, "score")["grader"], {"external": True, "url": "http://grader:9000/v1", "served_model": "served", "env": {}})
        shard = plan("--benchmark", "qivd", "--backbone", "qwen3_omni", "--stage", "generate", "--shard_index", "3", "--num_shards", "4")
        command = step(shard, "generate shard")["command"]
        self.assertEqual(command[command.index("--shard_index") + 1], "3")
        self.assertEqual(command[command.index("--num_shards") + 1], "4")
        merge = plan("--benchmark", "qivd", "--backbone", "qwen3_omni", "--stage", "merge", "--num_shards", "4")
        self.assertEqual(step(merge, "merge")["command"][-1], "4")


class StreamingPlanTest(unittest.TestCase):
    def test_egoconv_gemma(self):
        result = plan("--benchmark", "egoconv", "--backbone", "gemma4", "--checkpoint", "/ckpt/g/checkpoint-52", "--run_id", "g")
        out = WORKSPACE / "results" / "g" / "egoconv"
        adapter = str(WORKSPACE / "adapters" / "g" / "egoconv")
        for key in ("FPS", "FPS_MAX_FRAMES", "VIDEO_MAX_PIXELS", "VIDEO_MIN_PIXELS", "USE_AUDIO_IN_VIDEO"):
            self.assertNotIn(key, result["env"])  # the streaming protocol keeps the harness defaults
        self.assertEqual(result["env"]["EXPLICIT_AUDIO_WAV_CACHE"], str(out / "wav_cache_explicit"))
        command = step(result, "generate")["command"]
        self.assertEqual(
            command[:19],
            [PY, "-m", "eval.generate.streaming_shards", "--backend", "local", "--model", "gemma_4_e4b_it_sft", "--model_alias", "g", "--eval_jsonl", str(out / "manifest.jsonl"), "--media_cache", str(WORKSPACE / "benchmarks/streaming_media_cache"), "--out_dir", str(out), "--python", PY, "--gpu_groups", "0;1;2;3;4;5;6;7"],
        )
        self.assertEqual(command[-2:], ["--adapter", adapter])
        self.assertIn("HF_HUB_OFFLINE=1", command)
        self.assertIn(f"PYTHONPATH={REPO}", command)  # the workers import the eval package
        self.assertIn(f"GEMMA4_IT_DIR={STORAGE / 'models/gemma-4-E4B-it'}", command)
        self.assertEqual(step(result, "adapter fingerprint")["command"][-2:], ["g", adapter])
        score = step(result, "Grader B")
        self.assertEqual(score["command"], [PY, "-m", "eval.scoring.streaming_summary", "--run_id", "g", "--benchmarks", "egoconv", "--results_root", str(WORKSPACE / "results"), "--judge_b_url", "http://127.0.0.1:8911/v1", "--judge_b_model", "gptoss", "--workers", "32"])
        self.assertEqual((score["grader"]["profile"], score["grader"]["env"]["CUDA_VISIBLE_DEVICES"]), ("stream", "0,1"))

    def test_qwen_groups_and_nemotron_omnimmi(self):
        qwen = plan("--benchmark", "omnimmi", "--backbone", "qwen3_omni")
        command = step(qwen, "generate")["command"]
        self.assertEqual(command[command.index("--gpu_groups") + 1], "0,1;2,3;4,5;6,7")
        self.assertEqual(command[command.index("--model") + 1], "qwen3_omni_30b_instruct")
        nemo = plan("--benchmark", "omnimmi", "--backbone", "nemotron", "--run_id", "n")
        self.assertEqual(nemo["env"]["NEMOTRON_AIV_MODE"], "explicit")
        generate = step(nemo, "generate")
        self.assertEqual(generate["command"][:5], ["bash", str(REPO / "eval/models/nemotron_servers.sh"), str(WORKSPACE / "results/n/omnimmi"), "1", "--"])
        self.assertEqual(generate["command"][5:8], [PY, "-m", "eval.generate.streaming_shards"])
        groups = generate["command"][generate["command"].index("--gpu_groups") + 1]
        self.assertEqual(groups.split(";"), ["cpu"] * 32)
        self.assertEqual(generate["env"]["NEMOTRON_WAV_CACHE"], str(WORKSPACE / "results/n/omnimmi/wav_cache_explicit/nemotron16k"))
        self.assertNotIn("NEMOTRON_AIV_MODE", plan("--benchmark", "egoconv", "--backbone", "nemotron")["env"])

    def test_smoke(self):
        result = plan("--benchmark", "egoconv", "--backbone", "qwen3_omni", "--limit", "5", "--run_id", "s")
        self.assertEqual({s["stage"] for s in result["steps"]}, {"prepare", "generate", "merge"})
        self.assertEqual(result["settings"]["out_dir"], str(WORKSPACE / "results/s/egoconv_limit5"))


class CampaignPublishTest(unittest.TestCase):
    def _root(self, score, scored=2900):
        root = Path(tempfile.mkdtemp(dir=TMP))
        (root / "qivd").mkdir()
        (root / "qivd" / "metrics.json").write_text('{"accuracy": 0.5}\n')
        (root / "generation_summary.json").write_text(json.dumps({"model_registry_name": "qwen3_omni_30b_sft", "adapter": "/a"}))
        (root / "score_summary.json").write_text(json.dumps({"model": "run_a", "benchmarks": {"qivd": {"metric_namespace": "judge_a_accuracy", "score": score, "expected": 2900, "scored": scored}}}))
        return root

    def test_publish(self):
        root = self._root(0.5)
        results = Path(tempfile.mkdtemp(dir=TMP))
        target = run.publish_campaign_result(root, results, "qivd", "qivd")
        payload = json.loads(target.read_text())
        self.assertEqual((payload["score_percent"], payload["benchmark"], payload["campaign_dataset"], payload["scored"]), (50.0, "qivd", "qivd", 2900))
        self.assertEqual(payload["schema"], "omnistream_bench_score/v1")
        self.assertTrue((results / "qivd" / "metrics.json").is_file())
        with self.assertRaises(SystemExit):
            run.publish_campaign_result(self._root(0.6, scored=2899), results, "qivd", "qivd")
        with self.assertRaises(SystemExit):
            run.publish_campaign_result(self._root(0.005), results, "qivd", "qivd")


class StreamingHelpersTest(unittest.TestCase):
    def _manifest(self, missing=False):
        root = Path(tempfile.mkdtemp(dir=TMP))
        video = root / "v.mp4"
        if not missing:
            video.write_bytes(b"x")
        rows = [
            {"conversation_id": "a", "video_path": str(video), "turns": [{"turn_id": "t0"}, {"turn_id": "t1"}]},
            {"conversation_id": "b", "video_path": str(video), "turns": [{"turn_id": "t0", "prepared_video": str(root / "absent.mp4")}]},
        ]
        source = root / "manifest_source.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return root, source

    def test_audit(self):
        root, source = self._manifest()
        out = root / "out"
        out.mkdir()
        (out / "predictions_shard_000.jsonl").write_text(json.dumps({"conversation_id": "a"}) + "\n" + json.dumps({"conversation_id": "b", "gen_error": True}) + "\n" + '{"torn": ')
        (out / "predictions.jsonl").write_text("stale\n")
        summary = run.audit_streaming_manifest(source, out / "manifest.jsonl", (2, 3), 1, out / "manifest.coverage.json", out)
        self.assertEqual(summary, {"rows": 1, "turns": 2})
        self.assertEqual(json.loads((out / "manifest.coverage.json").read_text())["effective_turns"], 2)
        self.assertEqual([json.loads(l)["conversation_id"] for l in (out / "predictions_shard_000.jsonl").read_text().splitlines()], ["a"])
        self.assertFalse((out / "predictions.jsonl").exists())
        self.assertEqual(len(list(out.glob("failed_*/predictions.jsonl"))), 1)
        with self.assertRaises(SystemExit):
            run.audit_streaming_manifest(source, out / "manifest.jsonl", (2, 4), 0, out / "manifest.coverage.json", out)
        root, source = self._manifest(missing=True)
        with self.assertRaises(SystemExit):
            run.audit_streaming_manifest(source, root / "m.jsonl", (2, 3), 0, root / "c.json", root)

    def _predictions(self, answers, model="g"):
        root = Path(tempfile.mkdtemp(dir=TMP))
        (root / "manifest.coverage.json").write_text(json.dumps({"effective_rows": 1, "effective_turns": len(answers)}))
        row = {"conversation_id": "a", "model": model, "turn_predictions": [{"answer": a} for a in answers]}
        (root / "predictions.jsonl").write_text(json.dumps(row) + "\n")
        return root

    def test_validate(self):
        root = self._predictions(["a cup"] * 40)
        run.validate_streaming_predictions(root / "predictions.jsonl", root / "manifest.coverage.json", "g", "gemma_4_e4b_it", "", "gemma4", "0;1")
        summary = json.loads((root / "generation_summary.json").read_text())
        self.assertEqual((summary["turns"], summary["code_tree"]), (40, "eval"))
        for answers, model in ((["a"] * 40, "other"), ([""] * 3 + ["a"] * 37, "g"), (["<think>x</think> a"] + ["a"] * 39, "g")):
            root = self._predictions(answers, model)
            with self.assertRaises(SystemExit):
                run.validate_streaming_predictions(root / "predictions.jsonl", root / "manifest.coverage.json", "g", "m", "", "gemma4", "0")


class ExecutionTest(unittest.TestCase):
    """Parallel shards and the judge lifecycle with fake torch, ffmpeg and judge processes."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=TMP))
        site = self.root / "site"
        site.mkdir()
        (site / "torch.py").write_text(textwrap.dedent("""
            import types
            cuda = types.SimpleNamespace(device_count=lambda: 2, get_device_properties=lambda i: types.SimpleNamespace(total_memory=80 * 2**30))
        """))
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        (bin_dir / "ffmpeg").write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / "ffmpeg").chmod(0o755)
        self.env = {**os.environ, "PYTHONPATH": str(site), "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}

    def _shard(self, index, code):
        return {"command": [sys.executable, "-c", code], "env": {"CUDA_VISIBLE_DEVICES": f"{index}", "XDG_CACHE_HOME": str(self.root / f"c{index}" / "xdg")}, "log": str(self.root / f"shard_{index}"), "gpus": 2}

    def test_parallel_shards(self):
        marker = self.root / "done"
        ok = run.Step("generate", "g", parallel=[self._shard(i, f"open(r'{marker}{i}', 'w').write('x')") for i in range(2)])
        run._run_parallel(ok, self.env, sys.executable, 75)
        self.assertTrue(Path(f"{marker}0").is_file() and Path(f"{marker}1").is_file())
        failing = run.Step("generate", "g", parallel=[self._shard(0, "import time; time.sleep(60)"), self._shard(1, "raise SystemExit(3)")])
        with self.assertRaises(SystemExit):
            run._run_parallel(failing, self.env, sys.executable, 75)

    def test_judge_lifecycle(self):
        weights = self.root / "gpt-oss-20b"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        port = run._free_port(28500)
        server = textwrap.dedent(f"""
            import http.server, json
            class H(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({{"data": [{{"id": "openai/gpt-oss-20b"}}]}}).encode()
                    self.send_response(200); self.end_headers(); self.wfile.write(body)
                def log_message(self, *a):
                    pass
            http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
        """)
        url = f"http://127.0.0.1:{port}/v1"
        out = self.root / "scored"
        judge = {"external": False, "profile": "campaign", "served_model": "openai/gpt-oss-20b", "port": port, "url": url,
                 "command": [sys.executable, "-c", server], "env": {"JUDGE_MODEL_PATH": str(weights), "JUDGE_PORT": str(port)},
                 "log": str(self.root / "judge.log")}
        scoring = run.Step("score", "s", command=[sys.executable, "-c", f"import os, urllib.request; urllib.request.urlopen(os.environ['URL'] + '/models'); open(r'{out}', 'w').write('ok')"], env={"URL": url}, judge=judge)
        run._run_judged(scoring, dict(os.environ))
        self.assertEqual(out.read_text(), "ok")
        with self.assertRaises(Exception):
            import urllib.request

            urllib.request.urlopen(f"{url}/models", timeout=2)  # the server was stopped


class ServeJudgeProfilesTest(unittest.TestCase):
    def test_profiles(self):
        script = (REPO / "eval" / "serve_grader.sh").read_text()
        campaign = script[script.index("  campaign)"):script.index("  stream)")]
        stream = script[script.index("  stream)"):script.index("  *)")]
        for flag in ("--tensor-parallel-size 1", "--gpu-memory-utilization 0.90", "--max-model-len 32768", "--max-num-seqs 8", "openai/gpt-oss-20b", "18000"):
            self.assertIn(flag, campaign)
        for flag in ("--tensor-parallel-size 2", "--gpu-memory-utilization 0.85", "--max-model-len 8192", "gptoss", "8911"):
            self.assertIn(flag, stream)


if __name__ == "__main__":
    unittest.main(verbosity=2)
