# Models

Put model weights under `${OMNISTREAM_STORAGE}/models/`, one folder per model, named as in the table below. These
are the Hugging Face snapshots of the same name, e.g.

```bash
huggingface-cli download Qwen/Qwen3-Omni-30B-A3B-Instruct --local-dir ${OMNISTREAM_STORAGE}/models/Qwen3-Omni-30B-A3B-Instruct
```

If you keep a model somewhere else, change its path in the files listed in the last column.

| Folder under `models/` | Used for | Where the path is set |
|---|---|---|
| `Qwen3-Omni-30B-A3B-Instruct` | trained backbone; captions (data step 1); transcription check (step 5) | `configs/backbones/qwen3_omni.yaml`, `configs/data/omnistream_instruct.yaml`, `configs/rl/*_qwen3_omni.yaml`, `configs/eval/defaults.yaml` |
| `Qwen3-Omni-30B-A3B-Thinking` | teacher for OPD | `configs/rl/opd_*.yaml` |
| `gemma-4-E4B-it` | trained backbone | `configs/backbones/gemma4.yaml`, `configs/rl/*_gemma4.yaml`, `configs/eval/defaults.yaml` |
| `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | trained backbone (used in instruct mode) | `configs/backbones/nemotron.yaml`, `configs/rl/*_nemotron.yaml`, `configs/eval/defaults.yaml` |
| `gpt-oss-20b` | question generation, rewriting and checks (data); VSFT target checks; GRPO rewards; evaluation grader | `configs/data/omnistream_instruct.yaml`, `configs/sft/recipe.yaml`, `configs/rl/*.yaml`, `configs/eval/*.yaml` |
| `Qwen3-TTS-12Hz-1.7B-Base` | speech synthesis (data step 5) | `configs/data/omnistream_instruct.yaml` (`tts.model`) |
| `CosyVoice2-0.5B` | spoken questions of the paralinguistic items | `configs/data/omnistream_instruct.yaml` (`sources.paralinguistic`) |

Two more models are only reached through a vLLM server, so any copy vLLM can load works:
`Qwen/Qwen3-30B-A3B-Instruct-2507` (cross-model checks in data steps 2, 3 and 6) and `Qwen/Qwen2.5-VL-7B-Instruct`
(speaker gender in step 5, used to pick voices).

Two steps call hosted models through their OpenAI-compatible APIs: GPT-5 checks captions and frames (steps 1 and 6),
and Gemini 3.1 Pro transcribes the Ego4D conversations (step 1). The OpenAI key is read from `OPENAI_API_KEY`; for any
other endpoint add `api_key: ${YOUR_KEY_VARIABLE}` to its entry under `llm:` in the data config.

## A few extra pieces

* gpt-oss needs the `o200k_base.tiktoken` encoding file in `${OMNISTREAM_STORAGE}/tiktoken_encodings/` (vLLM's
  harmony encoder reads it from there).
* Qwen3-TTS is loaded through its own Python package (`qwen_tts`), which comes with the Qwen3-TTS release.
* CosyVoice is used from a checkout of its repository, not a pip install:

  ```bash
  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git ${OMNISTREAM_STORAGE}/code/CosyVoice
  ```

  Its requirements pin their own torch and transformers versions, so a separate environment for this step is the
  easiest.

## Serving models for the data pipeline

Every step talks to OpenAI-compatible endpoints. The defaults in `configs/data/omnistream_instruct.yaml` expect:

```bash
vllm serve ${OMNISTREAM_STORAGE}/models/gpt-oss-20b --served-model-name openai/gpt-oss-20b --port 8001
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --port 8002
vllm serve ${OMNISTREAM_STORAGE}/models/Qwen3-Omni-30B-A3B-Instruct --served-model-name Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8003
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8004
```

The `model:` of each `llm:` entry has to match the name the server reports. VSFT target building uses its own
endpoints, set in `configs/sft/recipe.yaml` and `configs/sft/vsft_*.yaml` (see `sft/README.md`). Evaluation needs no
manual serving: `python -m eval.run` starts the grader server itself.
