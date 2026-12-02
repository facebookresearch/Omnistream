# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Import every `rl` module and dry-run `rl/run.py` for each RL config (CPU only, no GPU or Slurm needed).

The prompt builders read workspace paths at import time, so the import test points `OMNISTREAM_WORKSPACE` and
`OMNISTREAM_STORAGE` at a temporary directory. A module is skipped only when a heavy dependency (torch,
transformers, peft, vllm, numpy) is missing from the test interpreter.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import pkgutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HEAVY = {"torch", "transformers", "peft", "vllm", "numpy"}
CONFIGS = ("grpo_qwen3_omni", "opd_qwen3_omni", "grpo_gemma4", "opd_gemma4", "grpo_nemotron", "opd_nemotron")


def rl_modules() -> list[str]:
    import rl

    names = ["rl"]
    for info in pkgutil.walk_packages(rl.__path__, prefix="rl."):
        names.append(info.name)
    return sorted(names)


class RLImportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = {key: os.environ.get(key) for key in ("OMNISTREAM_WORKSPACE", "OMNISTREAM_STORAGE")}
        os.environ["OMNISTREAM_WORKSPACE"] = os.environ["OMNISTREAM_STORAGE"] = self.tmp.name

    def tearDown(self) -> None:
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def test_every_module_imports(self) -> None:
        names = rl_modules()
        self.assertIn("rl.run", names)
        self.assertIn("rl.teacher.xtok_align", names)
        for name in names:
            with self.subTest(module=name):
                try:
                    importlib.import_module(name)
                except ModuleNotFoundError as error:
                    if (error.name or "").split(".")[0] in HEAVY:
                        self.skipTest(f"{name} needs {error.name}")
                    raise

    def test_qwen_modules_are_not_imported_by_other_backbones(self) -> None:
        for path in (REPO / "rl").rglob("*.py"):
            if path.parent.name == "qwen3_omni":
                continue
            with self.subTest(path=str(path.relative_to(REPO))):
                self.assertNotIn("rl.qwen3_omni", path.read_text(encoding="utf-8"))


class RLRunDryRunTest(unittest.TestCase):
    def dry_run(self, config: str, cycle: int, *extra: str) -> dict:
        from rl import run

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = run.main(["--config", str(REPO / "configs" / "rl" / f"{config}.yaml"), "--cycle", str(cycle),
                             "--dry_run", *extra])
        self.assertEqual(code, 0)
        return json.loads(out.getvalue())

    def test_launcher_per_config(self) -> None:
        expected = {
            "grpo_qwen3_omni": ("grpo", "qwen3_omni", "rl/submit.py"),
            "opd_qwen3_omni": ("opd", "qwen3_omni", "rl/slurm/submit_opd.sh"),
            "grpo_gemma4": ("grpo", "gemma4", "rl/slurm/grpo_xtok_cycle_1node.sbatch"),
            "opd_gemma4": ("opd", "gemma4", "rl/slurm/submit_opd.sh"),
            "grpo_nemotron": ("grpo", "nemotron_omni", "rl/slurm/grpo_xtok_cycle_1node.sbatch"),
            "opd_nemotron": ("opd", "nemotron_omni", "rl/slurm/submit_opd.sh"),
        }
        for config in CONFIGS:
            with self.subTest(config=config):
                plan = self.dry_run(config, 1)
                self.assertEqual((plan["algorithm"], plan["family"], plan["launcher"]), expected[config])
                script = plan["command"][-1] if plan["launcher"] != "rl/submit.py" else None
                if plan["launcher"] == "rl/slurm/submit_opd.sh":
                    script = plan["command"][1]
                if script:
                    self.assertTrue(Path(script).is_file(), script)

    def test_cycle_defaults(self) -> None:
        plan = self.dry_run("opd_gemma4", 2)
        self.assertTrue(plan["cycle_dir"].endswith("rl/gemma4_opd/cycle_2"))
        self.assertTrue(plan["policy"].endswith("rl/gemma4_opd/cycle_1/update/adapter"))
        self.assertTrue(plan["prompts"].endswith("rl/qwen3_omni_opd/prompts/opd_cycle_2.jsonl"))
        self.assertEqual(plan["command"][-1], plan["policy"])
        first = self.dry_run("grpo_nemotron", 1)
        self.assertEqual(first["policy"], "__INITIAL__")
        self.assertTrue(first["prompts"].endswith("rl/qwen3_omni_grpo/prompts/train_cycle_1.jsonl"))
        self.assertIn("FAMILY=nemotron", " ".join(first["command"]))
        qwen = self.dry_run("grpo_qwen3_omni", 1)
        self.assertEqual(qwen["command"][qwen["command"].index("--cycles") + 1], "1")

    def test_overrides(self) -> None:
        plan = self.dry_run("opd_nemotron", 3, "--policy", "/p/adapter", "--prompts", "/p/prompts.jsonl",
                            "--cycle_dir", "/p/c3")
        self.assertEqual(plan["command"][3:], ["/p/prompts.jsonl", "/p/c3", "/p/adapter"])
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stdout(io.StringIO()):
                self.dry_run("grpo_qwen3_omni", 1, "--policy", "/p/adapter")


if __name__ == "__main__":
    sys.exit(unittest.main())
