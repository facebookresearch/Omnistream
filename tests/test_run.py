# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for data_gen/run.py: step order, common flags, config section check, stop on a failing step.

The steps are replaced by tiny fake modules in a temporary directory.
Run: python3 -m pytest -q tests/test_run.py   or   python3 tests/test_run.py
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from data_gen import run

FAKE_STEP = '''
import json, sys
LOG = {log!r}
def run(cfg, args):
    return {{}}
def main(argv=None):
    with open(LOG, "a") as f:
        f.write(json.dumps([{name!r}, argv]) + "\\n")
    if {fail!r}:
        raise SystemExit(2)
'''


@contextlib.contextmanager
def fake_steps(fail=None, config_text="llm: {}\\nstep6: {}\\n"):
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "calls.jsonl")
        package = "fake_pipeline_steps"
        pkg_dir = Path(tmp, package)
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("")
        for _, name in run.STEPS:
            (pkg_dir / f"{name}.py").write_text(FAKE_STEP.format(log=log, name=name, fail=name == fail))
        cfg = Path(tmp, "data.yaml")
        cfg.write_text(config_text.replace("\\n", "\n"))
        old = run.PACKAGE
        sys.path.insert(0, tmp)  # test fixture: a throwaway package of fake steps
        run.PACKAGE = package
        try:
            yield str(cfg), log, pkg_dir
        finally:
            run.PACKAGE = old
            sys.path.remove(tmp)
            for key in [k for k in sys.modules if k == package or k.startswith(package + ".")]:
                del sys.modules[key]


def calls(log):
    return [json.loads(line) for line in open(log)] if os.path.exists(log) else []


def test_all_steps_in_order_with_flags():
    with fake_steps() as (cfg, log, _):
        assert run.main(["--config", cfg, "--step", "all", "--limit", "3", "--dry_run"]) == 0
        got = calls(log)
    assert [name for name, _ in got] == [name for _, name in run.STEPS]
    assert all(argv == ["--config", cfg, "--limit", "3", "--dry_run"] for _, argv in got)


def test_single_step_and_shards():
    with fake_steps() as (cfg, log, _):
        assert run.main(["--config", cfg, "--step", "6", "--shard", "1", "--num_shards", "4"]) == 0
        assert run.main(["--config", cfg, "--step", "export"]) == 0
        got = calls(log)
    assert got == [["step6_verification", ["--config", cfg, "--shard", "1", "--num_shards", "4"]],
                   ["export", ["--config", cfg]]]


def test_failing_step_stops_the_pipeline():
    with fake_steps(fail="step3_conversation") as (cfg, log, _):
        assert run.main(["--config", cfg]) == 2
        assert [name for name, _ in calls(log)] == ["step1_annotation", "step2_qa", "step3_conversation"]


def test_unknown_config_section_is_an_error():
    with fake_steps(config_text="llm: {}\\nstep7: {}\\n") as (cfg, log, _):
        try:
            run.main(["--config", cfg])
        except KeyError as error:
            assert "step7" in str(error)
        else:
            raise AssertionError("unknown section accepted")
        assert calls(log) == []


def test_missing_step_module():
    with fake_steps() as (cfg, _, pkg_dir):
        os.remove(pkg_dir / "step5_speech_mixing.py")
        try:
            run.main(["--config", cfg, "--step", "5"])
        except FileNotFoundError as error:
            assert "step5_speech_mixing" in str(error)
        else:
            raise AssertionError("missing step accepted")


def test_real_steps_expose_main():
    """Every pipeline module that exists in data_gen/ defines main(argv), the entry point the driver calls."""
    import ast

    for _, name in run.STEPS:
        path = Path(ROOT, "data_gen", f"{name}.py")
        if path.exists():
            funcs = {n.name for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}
            assert "main" in funcs, name


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
