#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the evaluation harness (`eval.harness`), the generation backends (`eval.models.backends`,
`eval.models.nemotron`) and the runners (`eval.generate.campaign`, `eval.generate.streaming`).

* answer extraction, LoRA adapter loading and the model registry of the three backbones;
* the media budget of each protocol (read from the environment at import time) and the model directories;
* explicit audio: WAV cache cuts, audio expansion and the frame-sampling switch of the two protocols;
* backend generation settings (Qwen3-Omni, Gemma-4, Nemotron);
* the campaign and streaming runners with fake backends: prediction rows, sharded generation, failure rows,
  merge and resume.

Runs from the repository root under python3.9 with only PyYAML; torch, peft, qwen_omni_utils and ffmpeg are
replaced by fakes:

    python3.9 -m unittest tests.test_eval_harness
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from eval.models import nemotron

REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="omnistream_eval_harness_"))
BASE_ENV = {
    "OMNISTREAM_REPO": str(REPO),
    "OMNISTREAM_STORAGE": str(TMP / "storage"),
    "OMNISTREAM_WORKSPACE": str(TMP / "workspace"),
    "QWEN3_OMNI_DIR": str(TMP / "storage" / "models" / "Qwen3-Omni-30B-A3B-Instruct"),
    "GEMMA4_IT_DIR": str(TMP / "storage" / "models" / "gemma-4-E4B-it"),
    "NEMOTRON_OMNI_DIR": str(TMP / "storage" / "models" / "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"),
    "EXPLICIT_AUDIO_WAV_CACHE": str(TMP / "wav_cache"),
}
MEDIA_KEYS = ("FPS", "FPS_MAX_FRAMES", "VIDEO_MAX_PIXELS", "VIDEO_MIN_PIXELS", "USE_AUDIO_IN_VIDEO", "QWEN_MAX_NEW_TOKENS")
# Media environment of each protocol (configs/eval/defaults.yaml).
CAMPAIGN_ENV = {"FPS": "2", "FPS_MAX_FRAMES": "45", "VIDEO_MAX_PIXELS": "100352", "VIDEO_MIN_PIXELS": "25088", "USE_AUDIO_IN_VIDEO": "true"}
STREAMING_ENV: Dict[str, str] = {}

logging.disable(logging.ERROR)  # the harness logs every simulated OOM retry and generation failure

_SAVED_ENV: Dict[str, str] = {}


def setUpModule() -> None:
    """Set the base environment for call-time reads; the media variables are controlled per module import."""
    _SAVED_ENV.update(os.environ)
    os.environ.update(BASE_ENV)
    for key in MEDIA_KEYS:
        os.environ.pop(key, None)


def tearDownModule() -> None:
    os.environ.clear()
    os.environ.update(_SAVED_ENV)


def _eval_modules() -> Dict[str, Any]:
    return {name: module for name, module in sys.modules.items() if name == "eval" or name.startswith("eval.")}


def import_fresh(name: str, env: Dict[str, Optional[str]]) -> Any:
    """Import the package module `name` afresh under `BASE_ENV` + `env` (None unsets a variable).

    The harness reads the media budget and the model directories from the environment at import time, so every
    environment needs its own module objects. `os.environ` and the `eval.*` entries of `sys.modules` are restored
    afterwards; the returned module keeps the modules it imported.
    """
    saved_env, saved_modules = dict(os.environ), _eval_modules()
    for key in saved_modules:
        del sys.modules[key]
    try:
        for key in MEDIA_KEYS:
            os.environ.pop(key, None)
        os.environ.update(BASE_ENV)
        for key, value in env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return importlib.import_module(name)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)
        for key in _eval_modules():
            del sys.modules[key]
        sys.modules.update(saved_modules)


@contextlib.contextmanager
def environ(values: Dict[str, Optional[str]]):
    saved = dict(os.environ)
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def backends(env: Dict[str, str] = STREAMING_ENV) -> Any:
    """Import `eval.models.backends` under `env`; its `.base` is the `eval.harness` module of that import."""
    return import_fresh("eval.models.backends", env)


# ---------------------------------------------------------------------------------------------------------
# Fakes: torch, qwen_omni_utils, peft, ffmpeg
# ---------------------------------------------------------------------------------------------------------


class FakeTensor:
    def __init__(self, shape, floating=False, device="cpu", dtype="f32"):
        self.shape = tuple(shape)
        self.floating = floating
        self.device = device
        self.dtype = dtype

    def to(self, device=None, dtype=None):
        return FakeTensor(self.shape, self.floating, device or self.device, dtype or self.dtype)

    def __repr__(self):
        return f"T{self.shape}@{self.device}/{self.dtype}"


class FakeOOM(RuntimeError):
    pass


def fake_torch() -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.is_tensor = lambda value: isinstance(value, FakeTensor)
    torch.is_floating_point = lambda value: value.floating
    torch.no_grad = contextlib.nullcontext
    torch.manual_seed = lambda seed: None
    torch.OutOfMemoryError = FakeOOM
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None, manual_seed_all=lambda s: None)
    return torch


@contextlib.contextmanager
def fake_modules(modules: Dict[str, types.ModuleType]):
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def fake_qwen_utils(trace: List[Any]) -> types.ModuleType:
    module = types.ModuleType("qwen_omni_utils")

    def process_mm_info(conversation, use_audio_in_video):
        trace.append(("process_mm_info", json.dumps(conversation, sort_keys=True), use_audio_in_video))
        videos = [b["video"] for m in conversation for b in m["content"] if b.get("type") == "video"]
        audios = [b["audio"] for m in conversation for b in m["content"] if b.get("type") == "audio"]
        return audios, [], videos

    module.process_mm_info = process_mm_info
    return module


class FakeTokenizer:
    eos_token_id = 151643

    def __init__(self, trace):
        self.trace = trace

    def convert_tokens_to_ids(self, token):
        return 151645 if token == "<|im_end|>" else -1

    def decode(self, ids, skip_special_tokens):
        self.trace.append(("decode", list(ids), skip_special_tokens))
        return f"  answer {list(ids)}  "


class FakeQwenProcessor:
    def __init__(self, trace, fail_aiv=False):
        self.trace = trace
        self.tokenizer = FakeTokenizer(trace)
        self.fail_aiv = fail_aiv

    def apply_chat_template(self, conversation, **kwargs):
        self.trace.append(("template", json.dumps(conversation, sort_keys=True), sorted(kwargs.items())))
        return "PROMPT"

    def __call__(self, **kwargs):
        if self.fail_aiv and kwargs.get("use_audio_in_video"):
            raise AssertionError("Video must has audio track")
        self.trace.append(("processor", sorted((k, repr(v)) for k, v in kwargs.items())))
        return {
            "input_ids": FakeTensor((1, 7)),
            "pixel_values_videos": FakeTensor((4, 3), floating=True),
            "video_grid_thw": FakeTensor((1, 3)),
            "note": "not-a-tensor",
        }


class FakeQwenModel:
    def __init__(self, trace, extra=None):
        self.trace = trace
        self.dtype = "bf16"
        self.device = "cuda:0"
        self._explicit_audio_extra = dict(extra or {})

    def generate(self, **kwargs):
        self.trace.append(("generate", sorted((k, repr(v)) for k, v in kwargs.items())))
        return [[0] * 7 + [11, 12]]


class FakeVideoProcessor:
    """Returns one index too many for 100-frame clips, like transformers' float-step `sample_frames`."""

    def __init__(self):
        self.num_frames = 64
        self.do_sample_frames = True

    def sample_frames(self, metadata, num_frames=None, fps=None, **kwargs):
        n = num_frames if num_frames is not None else self.num_frames
        return list(range(n + 1 if metadata.get("total") == 100 else n))


class FakeGemmaProcessor:
    def __init__(self, trace):
        self.trace = trace
        self.video_processor = FakeVideoProcessor()
        self.tokenizer = FakeTokenizer(trace)

    def apply_chat_template(self, conversation, **kwargs):
        frames = []
        audio = []
        for message in conversation:
            for block in message["content"]:
                if block.get("type") == "video":
                    frames.append(len(self.video_processor.sample_frames({"total": 100}, num_frames=self.video_processor.num_frames)))
                elif block.get("type") == "audio":
                    audio.append(Path(block["path"]).name)
        self.trace.append(("gemma_template", self.video_processor.num_frames, frames, len(audio), sorted(kwargs.items())))
        return {"input_ids": FakeTensor((1, 5 + sum(frames))), "frames": sum(frames)}


class FakeGemmaModel:
    def __init__(self, trace, oom_above=None):
        self.trace = trace
        self.device = "cuda:0"
        self.generation_config = types.SimpleNamespace(eos_token_id=[1, 106])
        self._explicit_audio_extra = {"num_frames": None}
        self.oom_above = oom_above

    def generate(self, **kwargs):
        frames = kwargs.get("frames")
        self.trace.append(("gemma_generate", frames, kwargs["max_new_tokens"], kwargs["do_sample"], kwargs["eos_token_id"]))
        if self.oom_above is not None and frames > self.oom_above:
            raise FakeOOM("CUDA out of memory")
        return [[0] * kwargs["input_ids"].shape[1] + [5, 6]]


def write_wav(path: Path, seconds: float, seed: int, rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(struct.pack("<h", ((i * 37 + seed * 101) % 2000) - 1000) for i in range(frames)))
    return path


def _is_wav(path: str) -> bool:
    try:
        wave.open(path).close()
        return True
    except Exception:
        return False


def fake_run(calls: List[List[str]]):
    """Emulate the ffmpeg / ffprobe invocations of the harness with the `wave` module."""

    def run(command, *args, **kwargs):
        command = [str(part) for part in command]
        if command[0] == "ffprobe":
            calls.append(["ffprobe", Path(command[-1]).name])
            return subprocess.CompletedProcess(command, 0, stdout="0\n" if _is_wav(command[-1]) else "", stderr="")
        assert command[0] == "ffmpeg", command
        source = command[command.index("-i") + 1]
        start = float(command[command.index("-ss") + 1]) if "-ss" in command else 0.0
        duration = float(command[command.index("-t") + 1]) if "-t" in command else None
        output = command[-1]
        calls.append([part if part not in (source, output) else ("<in>" if part == source else "<out>") for part in command])
        if not _is_wav(source):
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="no audio")
        with wave.open(source) as reader:
            params = reader.getparams()
            rate = reader.getframerate()
            reader.setpos(min(int(round(start * rate)), reader.getnframes()))
            count = reader.getnframes() - reader.tell() if duration is None else int(round(duration * rate))
            data = reader.readframes(count)
        with wave.open(output, "wb") as writer:
            writer.setparams(params)
            writer.writeframes(data)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    return run


@contextlib.contextmanager
def fake_ffmpeg(calls: List[List[str]]):
    saved_run, saved_which = subprocess.run, shutil.which
    subprocess.run = fake_run(calls)
    shutil.which = lambda name, *a, **k: f"/usr/bin/{name}" if name in ("ffmpeg", "ffprobe") else saved_which(name, *a, **k)
    try:
        yield
    finally:
        subprocess.run, shutil.which = saved_run, saved_which


def digest(path: str) -> str:
    with wave.open(path) as reader:
        return hashlib.sha256(reader.readframes(reader.getnframes())).hexdigest()[:16]


def fake_peft(distributed: bool, layers: List[Any], lora_names: List[str], calls: List[str]) -> Dict[str, types.ModuleType]:
    """Fake PEFT 0.19.1: `from_pretrained` enters the TP helper only when torch.distributed is initialized."""
    peft = types.ModuleType("peft")
    peft.__path__ = []
    peft_model = types.ModuleType("peft.peft_model")
    namespace: Dict[str, Any] = {"is_transformers_ge_v5": True}
    exec("def set_peft_model_state_dict(*args, **kwargs):\n    return None\n", namespace)
    peft_model.set_peft_model_state_dict = namespace["set_peft_model_state_dict"]
    utils = types.ModuleType("peft.utils")
    utils.__path__ = []
    save_and_load = types.ModuleType("peft.utils.save_and_load")
    save_and_load.is_transformers_ge_v5 = True

    def original_sharder(model, state_dict, adapter_name):
        calls.append("peft_tp_helper")
        raise ImportError("cannot import name 'EmbeddingParallel' from 'transformers'")

    save_and_load._maybe_shard_state_dict_for_tp = original_sharder
    conversion = types.ModuleType("peft.utils.transformers_weight_conversion")
    conversion.convert_peft_adapter_state_dict_for_transformers = lambda *args: "converted"
    tuners = types.ModuleType("peft.tuners")
    tuners.__path__ = []
    lora = types.ModuleType("peft.tuners.lora")
    lora.__path__ = []
    layer = types.ModuleType("peft.tuners.lora.layer")

    class LoraLayer:
        def __init__(self, base):
            self.base = base

        def get_base_layer(self):
            return self.base

    layer.LoraLayer = LoraLayer

    class Adapted:
        def __init__(self, model):
            self.model = model

        def named_modules(self):
            return [(f"layer{i}", LoraLayer(base)) for i, base in enumerate(layers)]

        def named_parameters(self):
            return [(name, None) for name in lora_names]

    class PeftModel:
        @staticmethod
        def from_pretrained(model, adapter_dir):
            adapted = Adapted(model)
            if distributed:
                result = save_and_load._maybe_shard_state_dict_for_tp(adapted, {"w": 1}, "default")
                calls.append(f"sharder->{result!r}")
            calls.append(f"conversion->{conversion.convert_peft_adapter_state_dict_for_transformers(model, None, {'k': 1}, 'default')!r}")
            return adapted

    peft.PeftModel = PeftModel
    peft.peft_model = peft_model
    peft.utils = utils
    peft.tuners = tuners
    utils.save_and_load = save_and_load
    utils.transformers_weight_conversion = conversion
    tuners.lora = lora
    lora.layer = layer
    return {
        "peft": peft,
        "peft.peft_model": peft_model,
        "peft.utils": utils,
        "peft.utils.save_and_load": save_and_load,
        "peft.utils.transformers_weight_conversion": conversion,
        "peft.tuners": tuners,
        "peft.tuners.lora": lora,
        "peft.tuners.lora.layer": layer,
        "_namespace": types.SimpleNamespace(**{"ns": namespace, "sl": save_and_load, "orig": original_sharder}),
    }


# ---------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------


class AnswerExtractionTest(unittest.TestCase):
    def test_outputs(self):
        base = backends().base
        self.assertEqual(base.split_qwen_thinking_output("  plain  "), ("", "plain", True))
        self.assertEqual(base.split_qwen_thinking_output("<think>a</think> b </think> c"), ("a</think> b", "c", True))
        self.assertEqual(base.split_qwen_thinking_output("<think>x"), ("x", "", False))
        self.assertEqual(base._extract_answer_for_judge("HEARD: q\nANSWER: On the table."), "On the table.")
        self.assertEqual(base._extract_answer_for_judge("<think>never closes"), "")


class PeftAdapterTest(unittest.TestCase):
    def _load(self, module, distributed, layers, names):
        calls: List[str] = []
        fakes = fake_peft(distributed, layers, names, calls)
        handles = fakes.pop("_namespace")
        with fake_modules(fakes):
            try:
                adapted = module._load_peft_adapter("BASE", "/adapters/run")
                outcome = ("ok", adapted.model, sorted(n for n, _ in adapted.named_parameters()))
            except Exception as error:  # noqa: BLE001 - the outcome is part of the assertion
                outcome = ("error", type(error).__name__, str(error))
        flags = (
            handles.sl.is_transformers_ge_v5,
            handles.ns["is_transformers_ge_v5"],
            handles.sl._maybe_shard_state_dict_for_tp is handles.orig,
        )
        return outcome, calls, flags

    def test_cases(self):
        base = backends().base
        replicated = [types.SimpleNamespace()]
        sharded = [types.SimpleNamespace(_hf_tp_plan="colwise", _hf_device_mesh="mesh")]
        names = ["base_model.model.q_proj.lora_A.weight"]
        # Evaluation workers (no torch.distributed): PEFT's TP helper is not entered and is restored afterwards.
        self.assertEqual(self._load(base, False, replicated, names), (("ok", "BASE", names), ["conversion->{'k': 1}"], (False, False, True)))
        # torch.distributed initialized: replicated layers load, TP-sharded layers go through PEFT's helper.
        self.assertEqual(self._load(base, True, replicated, names)[0], ("ok", "BASE", names))
        outcome, calls, _flags = self._load(base, True, sharded, names)
        self.assertEqual((outcome[0], calls), ("error", ["peft_tp_helper"]))
        self.assertEqual(self._load(base, False, replicated, [])[0][:2], ("error", "ValueError"))


class RegistryTest(unittest.TestCase):
    NAMES = ("qwen3_omni_30b_instruct", "qwen3_omni_30b_sft", "gemma_4_e4b_it", "gemma_4_e4b_it_sft", "nemotron3_nano_omni_vllm")

    @staticmethod
    def describe(module, adapter):
        out = {}
        for name, spec in module.build_model_registry(adapter_dir=adapter).items():
            extra = {k: v for k, v in (spec.extra or {}).items() if not (k == "thinking" and v is False and name.startswith("qwen"))}
            load, generate = getattr(spec.load, "__name__", None), getattr(spec.generate, "__name__", None)
            out[name] = (spec.name, spec.model_path, spec.adapter_dir, load, generate, extra, spec.is_stub)
        return out

    def test_registry(self):
        registry = self.describe(backends().base, "/adapters/run")
        self.assertEqual(tuple(sorted(registry)), tuple(sorted(self.NAMES)))
        self.assertEqual(registry["qwen3_omni_30b_sft"][1:4], (BASE_ENV["QWEN3_OMNI_DIR"], "/adapters/run", "_qwen3_load"))
        self.assertIsNone(registry["qwen3_omni_30b_instruct"][2])
        self.assertEqual(registry["gemma_4_e4b_it_sft"][5], {"num_frames": None})
        self.assertEqual(registry["nemotron3_nano_omni_vllm"][5], {"backend_family": "nemotron", "server": "vllm", "thinking": False})
        self.assertEqual(self.describe(backends().base, None)["qwen3_omni_30b_sft"][2], None)

    def test_model_dirs_default_to_storage(self):
        storage = BASE_ENV["OMNISTREAM_STORAGE"]
        base = import_fresh("eval.harness", {"QWEN3_OMNI_DIR": None, "GEMMA4_IT_DIR": None, "NEMOTRON_OMNI_DIR": None})
        self.assertEqual(base.QWEN3_OMNI_DIR, f"{storage}/models/Qwen3-Omni-30B-A3B-Instruct")
        self.assertEqual(base.NEMOTRON_OMNI_DIR, f"{storage}/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16")
        with environ({"GEMMA4_IT_DIR": None}):  # read when the registry is built
            self.assertEqual(base.build_model_registry()["gemma_4_e4b_it"].model_path, f"{storage}/models/gemma-4-E4B-it")
        with self.assertRaises(RuntimeError):  # OMNISTREAM_STORAGE is required when no model directory is set
            import_fresh("eval.harness", {"QWEN3_OMNI_DIR": None, "OMNISTREAM_STORAGE": None})

    def test_judge_a_grader(self):
        base = backends().base
        self.assertEqual(base.Judge(None).grader, "answer_grader")
        self.assertEqual((base._answer_grade_one.__module__, base._answer_grade_one.__name__), ("eval.grader", "grade_answer"))


class MediaSettingsTest(unittest.TestCase):
    KEYS = ("DEFAULT_FPS", "DEFAULT_MAX_FRAMES", "DEFAULT_VIDEO_MAX_PIXELS", "DEFAULT_VIDEO_MIN_PIXELS", "DEFAULT_USE_AUDIO_IN_VIDEO", "DEFAULT_MAX_NEW_TOKENS", "AUDIO_BLOCK_MAX_S", "EXPLICIT_AUDIO_MAX_S", "VID_TAG", "AUD_TAG")
    SAMPLE = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<video> Answer the spoken question in the clip audio. <audio>"},
            {"role": "assistant", "content": "earlier"},
            {"role": "user", "content": "<video>follow-up"},
            {"role": "assistant", "content": "reference"},
        ],
        "videos": ["/v/a.mp4", "/v/b.mp4"],
        "audios": ["/a/q.wav"],
        "family": "counting",
    }

    def test_protocol_values(self):
        campaign = backends(CAMPAIGN_ENV)
        streaming = backends(STREAMING_ENV)
        self.assertEqual([getattr(campaign.base, k) for k in self.KEYS[:6]], [2.0, 45, 100352, 25088, True, 256])
        self.assertEqual([getattr(streaming.base, k) for k in self.KEYS[:6]], [2.0, 64, 100352, 25088, False, 256])
        # The backends module re-exports the values of its harness import.
        self.assertEqual((campaign.DEFAULT_MAX_FRAMES, streaming.DEFAULT_MAX_FRAMES), (45, 64))

    def test_conversation(self):
        base = backends(CAMPAIGN_ENV).base
        conversation = base.build_inference_conversation(self.SAMPLE)
        self.assertEqual([m["role"] for m in conversation], ["system", "user", "assistant", "user"])
        video = next(b for b in conversation[1]["content"] if b.get("type") == "video")
        self.assertEqual((video["video"], video["fps"], video["max_frames"]), ("/v/a.mp4", 2.0, 45))
        self.assertEqual(base.get_reference_answer(self.SAMPLE), "reference")
        self.assertEqual(base.get_family(self.SAMPLE), "counting")


class WavCacheTest(unittest.TestCase):
    """`_tail_wav` / `_split_wav`: the ffmpeg cuts and the cache names of the explicit-audio segments."""

    def _run(self, module, wavs, max_s=30.0, tail_s=0.0, cache=None):
        cache = cache or tempfile.mkdtemp(dir=TMP)
        calls: List[List[str]] = []
        results = []
        with fake_ffmpeg(calls):
            for wav in wavs:
                tail = module._tail_wav(str(wav), cache, tail_s)
                segments = module._split_wav(tail, cache, max_s)
                results.append(([digest(seg) for seg in segments], [Path(seg).name for seg in segments], Path(tail).name))
        return results, calls

    def test_names_and_content(self):
        base = backends().base
        long_wav = write_wav(TMP / "src" / "clip_long.wav", 65.0, 1)
        results, calls = self._run(base, [long_wav])
        digests, names, _tail = results[0]
        self.assertEqual(len(digests), 3)
        self.assertTrue(all(name.startswith("clip_long__") and "__seg0" in name for name in names))
        self.assertEqual(calls[0][:8], ["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.000", "-t", "30.000"])
        tail, _calls = self._run(base, [long_wav], tail_s=20.0)
        self.assertEqual(len(tail[0][0]), 1)  # the most recent 20 s fit one segment

    def test_same_basename_different_sources(self):
        # AudioMC stores every turn as <conversation>/user_turn_NN.wav: equal names must not share cache entries.
        base = backends().base
        first = write_wav(TMP / "convA" / "user_turn_01.wav", 50.0, 4)
        second = write_wav(TMP / "convB" / "user_turn_01.wav", 50.0, 5)
        results, _calls = self._run(base, [first, second], cache=tempfile.mkdtemp(dir=TMP))
        self.assertNotEqual(results[0][0], results[1][0])


class ExplicitAudioTest(unittest.TestCase):
    def _conversations(self):
        clip = write_wav(TMP / "clips" / "turn_clip_abc123.mp4", 70.0, 6)  # an "mp4" whose audio is a WAV
        long_audio = write_wav(TMP / "audio" / "q_long.wav", 75.0, 8)
        streaming_conv = [
            {"role": "system", "content": [{"type": "text", "text": "sys"}]},
            {"role": "user", "content": [{"type": "video", "video": str(clip), "has_audio": True, "fps": 2.0}, {"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
            {"role": "user", "content": [{"type": "text", "text": "q2"}]},
        ]
        long_audio_conv = [{"role": "user", "content": [{"type": "audio", "audio": str(long_audio)}, {"type": "text", "text": "x"}]}]
        return streaming_conv, long_audio_conv

    @staticmethod
    def _normalize(conversation):
        out = []
        for message in conversation:
            blocks = []
            for block in message["content"]:
                block = dict(block)
                if block.get("type") == "audio":
                    block["path"] = digest(block["path"])
                blocks.append(block)
            out.append({"role": message["role"], "content": blocks})
        return out

    def _expand(self, module, conversation, audio_max_s=None):
        with fake_ffmpeg([]):
            return self._normalize(module.expand_explicit_audio(conversation, wav_cache=tempfile.mkdtemp(dir=TMP), audio_max_s=audio_max_s))

    def test_expand(self):
        base = backends().base
        streaming_conv, long_audio = self._conversations()
        expanded = self._expand(base, streaming_conv)
        self.assertEqual([b["type"] for b in expanded[1]["content"]], ["video", "audio", "audio", "audio", "text"])
        self.assertEqual([b["type"] for b in self._expand(base, long_audio)[0]["content"]], ["audio", "audio", "audio", "text"])
        limited = self._expand(base, streaming_conv, audio_max_s=30.0)
        self.assertEqual([b["type"] for b in limited[1]["content"]], ["video", "audio", "text"])


class ExplicitAudioGenerationTest(unittest.TestCase):
    CONVERSATION = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "video", "video": "/v/clip.mp4", "has_audio": False}, {"type": "text", "text": "q"}]},
    ]

    def _generate(self, module, oom_above=None, **kwargs):
        trace: List[Any] = []
        with fake_modules({"torch": fake_torch()}):
            try:
                answer = module.generate_explicit_audio_conversation(
                    FakeGemmaModel(trace, oom_above), FakeGemmaProcessor(trace), self.CONVERSATION, **kwargs
                )
            except FakeOOM:
                answer = "OOM"
        return answer, trace

    def test_frame_sampling_switch(self):
        base = backends(CAMPAIGN_ENV).base
        # Campaign protocol: exactly the requested frames; streaming protocol: the processor's own sampling.
        answer, trace = self._generate(base)
        self.assertEqual(trace[0][:3], ("gemma_template", 45, [45]))
        answer, trace = self._generate(base, exact_frame_sampling=False)
        self.assertEqual(trace[0][:3], ("gemma_template", 45, [46]))

    def test_oom_retries(self):
        base = backends(CAMPAIGN_ENV).base
        answer, trace = self._generate(base, oom_above=20)
        self.assertEqual(answer, "answer [5, 6]")
        self.assertEqual([t[1] for t in trace if t[0] == "gemma_generate"], [45, 22, 11])  # halved until it fits
        self.assertEqual(self._generate(base, oom_above=0)[0], "OOM")


class BackendTest(unittest.TestCase):
    CONVERSATION = [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": [{"type": "video", "video": "/v/c.mp4", "fps": 2.0}, {"type": "text", "text": "what?"}]},
    ]

    def _qwen(self, factory, fail_aiv=False, use_aiv=True):
        trace: List[Any] = []
        with fake_modules({"torch": fake_torch(), "qwen_omni_utils": fake_qwen_utils(trace)}):
            backend = factory(FakeQwenModel(trace), FakeQwenProcessor(trace, fail_aiv=fail_aiv))
            answer = backend.generate(self.CONVERSATION, use_aiv)
        return answer, trace, getattr(backend, "generation_config", None), backend.max_new_tokens

    def test_qwen_campaign(self):
        module = backends(CAMPAIGN_ENV)
        answer, trace, config, tokens = self._qwen(lambda m, p: module.QwenBackend(m, p, "q"))
        self.assertEqual((answer, tokens, config["max_tokens"], config["max_video_frames"]), ("answer [11, 12]", 256, 256, 45))
        generate = dict(trace[3][1])
        self.assertEqual((generate["max_new_tokens"], generate["do_sample"], generate["eos_token_id"]), ("256", "False", "[151645, 151643]"))
        with environ({"QWEN_MAX_NEW_TOKENS": "64"}):  # campaign override, never set by the launchers
            self.assertEqual(self._qwen(lambda m, p: module.QwenBackend(m, p, "q"))[3], 64)

    def test_qwen_streaming(self):
        module = backends(STREAMING_ENV)
        answer, trace, _config, tokens = self._qwen(lambda m, p: module.QwenBackend(m, p, "q", max_new_tokens=module.DEFAULT_MAX_NEW_TOKENS))
        self.assertEqual((answer, tokens), ("answer [11, 12]", 256))
        self.assertEqual(dict(trace[-2][1])["max_new_tokens"], "256")

    def test_gemma_protocols(self):
        for env, exact, frames in ((CAMPAIGN_ENV, True, [45]), (STREAMING_ENV, False, [65])):
            module = backends(env)
            backend = module.GemmaBackend(None, None, "g", exact_frame_sampling=exact)
            trace: List[Any] = []
            backend.model, backend.processor = FakeGemmaModel(trace), FakeGemmaProcessor(trace)
            with fake_modules({"torch": fake_torch()}):
                self.assertEqual(backend.generate(ExplicitAudioGenerationTest.CONVERSATION, True), "answer [5, 6]")
            self.assertEqual(trace[0][2], frames)


class NemotronBackendTest(unittest.TestCase):
    """The Nemotron client takes its frame budget from the harness module it is handed."""

    def _config(self, base):
        client = types.SimpleNamespace(model="nemotron3_nano_omni", extra=dict(base.build_model_registry()["nemotron3_nano_omni_vllm"].extra))
        backend = nemotron.make_backend(client, None, "nemotron3_nano_omni_vllm", base)
        return backend.generation_config, backend.max_new_tokens, backend.thinking_mode

    def test_frame_budget(self):
        config, tokens, thinking = self._config(backends(CAMPAIGN_ENV).base)
        self.assertEqual((config["video_fps"], config["max_video_frames"], tokens, thinking), (2.0, 45, 256, False))
        config, _tokens, _thinking = self._config(backends(STREAMING_ENV).base)
        self.assertEqual(config["max_video_frames"], 64)

    def test_registry_backend(self):
        base = backends(CAMPAIGN_ENV).base
        self.assertIs(base._import_nemotron_backend(), sys.modules["eval.models.nemotron"])


class FakeBackend:
    name = "alias"
    generation_config = {"backend": "fake", "decoding": "greedy"}

    def __init__(self):
        self.calls = []

    def generate(self, conversation, use_aiv):
        text = json.dumps(conversation, sort_keys=True)
        if "explode" in text:
            raise RuntimeError("decoder error")
        self.calls.append((text, use_aiv))
        return f"HEARD: q\nANSWER: reply {len(self.calls)}"


def campaign_samples():
    """One dataset entry and sample per campaign dataset kind: `audioq`, `convqa`, `external` (AudioMC)."""
    audioq = MediaSettingsTest.SAMPLE
    convqa = {
        "conversation_id": "c1", "video_uid": "v1", "source": "ego4d", "required_modality": "av",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<video> first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "<video><audio> second"},
            {"role": "assistant", "content": "second answer"},
        ],
        "videos": ["/v/1.mp4", "/v/2.mp4"], "audios": ["/a/2.wav"], "questions": ["q1", ""],
    }
    audiomc = {
        "schema": "omni_streaming_v1", "benchmark": "audiomc", "task": "t", "axis": "memory", "conversation_id": "m1",
        "system_prompt": "", "history_policy": "fixed_gold", "generation_policy": "final_turn_only",
        "turns": [
            {"turn_id": "t0", "user_transcript": "hello", "reference": "hi there", "audio_path": "/a/u0.wav"},
            {"turn_id": "t1", "user_transcript": "and now?", "reference": "", "audio_path": "/a/u1.wav"},
        ],
        "audio_paths": ["/a/u0.wav", "/a/u1.wav"], "rubrics": [{"criterion": "x"}], "turn_count": 2,
    }
    return (
        ({"name": "qivd", "kind": "audioq", "include_video_audio": True}, audioq),
        ({"name": "convqa", "kind": "convqa", "include_video_audio": True, "history_mode": "predicted"}, convqa),
        ({"name": "audiomc", "kind": "external", "include_video_audio": False, "history_mode": "gold"}, audiomc),
    )


def stream_sample():
    """An OmniMMI MD conversation: turn 1 refers to the model's answer to turn 0 (`##ANSWER##`)."""
    video = TMP / "videos" / "omnimmi_clip.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"x")
    return {
        "schema": "omni_streaming_v1", "benchmark": "omnimmi", "task": "MD", "conversation_id": "md:clip:0000",
        "video_path": str(video), "system_prompt": "You are a real-time assistant.", "history_policy": "predicted",
        "media_placement": "first_user", "use_audio_in_video": True,
        "turns": [
            {"turn_id": "turn_00", "question": "What did I pick up?", "reference": "a cup", "media_strategy": "full", "metric": "semantic_accuracy"},
            {"turn_id": "turn_01", "question": "Where did ##ANSWER## go?", "question_template": "Where did ##ANSWER## go?", "reference": "sink", "media_strategy": "full"},
        ],
    }


def campaign_args(campaign: Path, out: Path, num_shards: int, shard: int) -> argparse.Namespace:
    return argparse.Namespace(
        campaign=campaign, out_root=out, num_shards=num_shards, shard_index=shard, only=[], limit=0, resume=True,
        retry_failures=True, retry_failure_regex="", dry_run=False, media_path_map=[], model="m", model_alias="alias",
        adapter=None, backend="local", use_audio_in_video=True,
    )


def merge_args(campaign: Path, out: Path, num_shards: int) -> argparse.Namespace:
    return argparse.Namespace(
        campaign=campaign, out_root=out, model_alias="alias", model_registry_name="m", base_model="", adapter="",
        num_shards=num_shards, only=[], limit=0,
    )


class CampaignRunnerTest(unittest.TestCase):
    def test_rows(self):
        module = import_fresh("eval.generate.campaign", CAMPAIGN_ENV)
        for dataset, sample in campaign_samples():
            backend = FakeBackend()
            row = module.generate_row(backend, dataset, sample)
            self.assertEqual(row["generation_config"], {**FakeBackend.generation_config, "include_video_audio": dataset["include_video_audio"]})
            self.assertTrue(backend.calls)
            failure = module.failure_row(FakeBackend(), dataset, sample)
            self.assertTrue(failure["gen_error"])

    def test_generate_and_merge(self):
        module = import_fresh("eval.generate.campaign", CAMPAIGN_ENV)
        module.core.load_backend = lambda args: FakeBackend()
        module.core.free_backend = lambda backend: None
        root = Path(tempfile.mkdtemp(dir=TMP))
        datasets = []
        for entry, sample in campaign_samples():
            broken = json.loads(json.dumps(sample))
            if entry["kind"] == "audioq":
                broken["messages"][1]["content"] = "<video> explode"
            path = root / f"{entry['name']}.jsonl"
            path.write_text(json.dumps(sample) + "\n" + json.dumps(broken) + "\n" + json.dumps(sample) + "\n")
            datasets.append({**entry, "path": str(path), "expected_rows": 3})
        campaign = root / "campaign.json"
        campaign.write_text(json.dumps({"schema": "multimodal_model_campaign/v1", "datasets": datasets}))
        out = root / "out"
        for shard in range(2):
            module.generate_campaign(campaign_args(campaign, out, 2, shard))
        shards = sorted(p.relative_to(out).as_posix() for p in out.rglob("predictions_shard_*.jsonl"))
        self.assertEqual(len(shards), 6)  # three datasets x two shards
        rows = [json.loads(line) for p in out.rglob("predictions_shard_*.jsonl") for line in p.read_text().splitlines()]
        self.assertEqual(len(rows), 9)
        self.assertEqual(sum(bool(row.get("gen_error")) for row in rows), 1)
        with self.assertRaises(ValueError) as caught:  # merge refuses a run with generation failures
            module.merge_campaign(merge_args(campaign, out, 2))
        self.assertIn("failures=[1]", str(caught.exception))

    def test_merge_complete(self):
        module = import_fresh("eval.generate.campaign", CAMPAIGN_ENV)
        module.core.load_backend = lambda args: FakeBackend()
        module.core.free_backend = lambda backend: None
        root = Path(tempfile.mkdtemp(dir=TMP))
        dataset, sample = campaign_samples()[1]
        (root / "c.jsonl").write_text(json.dumps(sample) + "\n")
        campaign = root / "campaign.json"
        campaign.write_text(json.dumps({"schema": "multimodal_model_campaign/v1", "datasets": [{**dataset, "path": str(root / "c.jsonl"), "expected_rows": 1}]}))
        module.generate_campaign(campaign_args(campaign, root / "out", 1, 0))
        module.merge_campaign(merge_args(campaign, root / "out", 1))
        summary = json.loads((root / "out" / "generation_summary.json").read_text())
        record = summary["datasets"]["convqa"]
        self.assertEqual((summary["schema"], summary["canonical_complete"], summary["num_shards"]), ("multimodal_model_campaign/v1", True, 1))
        self.assertEqual((record["expected_rows"], record["prediction_rows"]), (1, 1))
        self.assertEqual(record["generation_config"], {**FakeBackend.generation_config, "include_video_audio": True})
        predictions = (root / "out" / "convqa" / "predictions.jsonl").read_text().splitlines()
        self.assertEqual(len(predictions), 1)


class StreamingRunnerTest(unittest.TestCase):
    def test_predicted_history(self):
        module = import_fresh("eval.generate.streaming", STREAMING_ENV)
        backend = FakeBackend()
        row = module.run_sample(backend, stream_sample(), "predicted", True, TMP)
        answers = [turn["answer"] for turn in row["turn_predictions"]]
        self.assertEqual(len(answers), 2)
        self.assertEqual(len(backend.calls), 2)
        second = json.loads(backend.calls[1][0])
        self.assertEqual(second[2], {"role": "assistant", "content": [{"type": "text", "text": answers[0]}]})
        self.assertEqual(second[3]["content"][0]["text"], f"Where did {answers[0]} go?")  # MD: ##ANSWER## -> previous answer

    def test_generate_and_resume(self):
        module = import_fresh("eval.generate.streaming", STREAMING_ENV)
        module.backends.load_backend = lambda args, protocol: FakeBackend()
        module.backends.free_backend = lambda backend: None
        sample = stream_sample()
        broken = json.loads(json.dumps(sample))
        broken["conversation_id"] = "md:clip:0001"
        broken["turns"][0]["question"] = "explode"
        root = Path(tempfile.mkdtemp(dir=TMP))
        manifest = root / "manifest.jsonl"
        manifest.write_text(json.dumps(sample) + "\n" + json.dumps(broken) + "\n")
        args = argparse.Namespace(
            eval_jsonl=manifest, out_jsonl=root / "predictions_shard_000.jsonl", model="m", model_alias="alias",
            adapter=None, media_path_map=[], media_cache=root / "cache", history_mode="predicted", limit=0,
            num_shards=1, shard_index=0, resume=True, dry_run=False, use_audio_in_video=True, backend="qwen",
        )
        module.run(args)
        first = args.out_jsonl.read_text()
        module.run(args)  # resume: nothing left to generate
        self.assertEqual(args.out_jsonl.read_text(), first)
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual([row["conversation_id"] for row in rows], ["md:clip:0000", "md:clip:0001"])
        self.assertEqual([bool(row.get("gen_error")) for row in rows], [False, True])


if __name__ == "__main__":
    unittest.main(verbosity=2)
