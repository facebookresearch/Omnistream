# Evaluation

One entry point evaluates a pretrained backbone or a LoRA checkpoint on the six benchmarks of the main results
table. Run it from the repository root:

```bash
source configs/paths.env                       # OMNISTREAM_REPO / OMNISTREAM_STORAGE / OMNISTREAM_WORKSPACE
python -m eval.run --benchmark {qivd,omnistream_st,omnistream_mt,audiomc,egoconv,omnimmi} \
    --backbone {qwen3_omni,gemma4,nemotron} [--checkpoint DIR] [--run_id ID] [--dry_run]
```

| `--benchmark` | Protocol | Evaluated items | Grader (gpt-oss-20b) | Reported score |
|---|---|---|---|---|
| `qivd` | campaign | 2,900 spoken questions | Grader A (`eval/grader.py`) | accuracy over all questions |
| `omnistream_st` | campaign | 1,334 spoken questions | Grader A | accuracy over all questions |
| `omnistream_mt` | campaign | 317 conversations, 787 turns, predicted history | semantic grader (`eval/grader.py`) | accuracy over all turns |
| `audiomc` | campaign | 452 conversations, 1,712 rubric items, reference history | AudioMC dataset-card rubric grader | passed rubric items / all rubric items |
| `egoconv` | streaming | 700 conversations, 4,415 turns, predicted history | Grader B (`eval/grader.py`) | accuracy over all turns |
| `omnimmi` | streaming | 1,400 conversations (6,074 turns); SG + MD + SI = 1,690 turns scored | Grader B | accuracy pooled over the SG, MD and SI turns |

`--checkpoint` is a LoRA checkpoint trained from `--backbone` (omit it for the pretrained model). Each run reads
`configs/eval/<benchmark>.yaml` (manifest, protocol, grader, metric, per-backbone limits) and
`configs/eval/defaults.yaml` (model directories, media budget, GPU layout, grader settings). `--dry_run` prints the
resolved plan (every command and environment variable) as JSON without running anything.

## Setup

* `pip install -e ".[eval]"` (Python 3.10; torch, transformers 5.12.1, vLLM 0.24, peft 0.19.1, decord,
  qwen-omni-utils, openai). ffmpeg / ffprobe on `PATH` (otherwise imageio-ffmpeg's binary is used).
* Weights under `${OMNISTREAM_STORAGE}/models/`: `Qwen3-Omni-30B-A3B-Instruct`, `gemma-4-E4B-it`,
  `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`, and the grader model `gpt-oss-20b` (Hugging Face snapshots; change the
  paths in `configs/eval/defaults.yaml`). On nodes without internet access put the harmony encoding
  `o200k_base.tiktoken` into `${OMNISTREAM_STORAGE}/tiktoken_encodings/`.
* GPUs (80 GB class): campaign benchmarks use 4 (two 2-GPU generation shards, then the grader server on GPU 0);
  streaming benchmarks use 8 (Qwen3-Omni: four 2-GPU shards, Gemma-4: eight 1-GPU shards, then the grader server
  on GPUs 0-1). Nemotron is served by one vLLM server per GPU (`eval/models/serve_nemotron.sh`) with 32 CPU-only
  generation clients. `--gpu_groups '0,1;2,3'` overrides the shard layout.

## Running

```bash
# QIVD and OmniStream-Bench single-turn share one model load (one campaign, two datasets)
python -m eval.run --benchmark qivd,omnistream_st --backbone qwen3_omni \
    --checkpoint /path/to/vsft_run/checkpoint-268 --run_id qwen3_vsft
python -m eval.run --benchmark omnistream_mt --backbone nemotron --run_id nemotron_pretrained
python -m eval.run --benchmark egoconv --backbone gemma4 --checkpoint /path/to/checkpoint-52 --run_id gemma_vsft
python -m eval.run --benchmark audiomc --backbone qwen3_omni --limit 8 --run_id smoke   # smoke test: no scoring
```

Stages (`--stage`, default `all`):

1. `prepare`: normalize the LoRA adapter (`sft/adapters/strip_thinker_prefix.py`; Nemotron: merge it into a
   full checkpoint under `${OMNISTREAM_WORKSPACE}/merged/<run_id>`), check the manifest and weights, verify that the
   registry entry resolves to the weights and that the adapter keys land on real parameters
   (`eval.preflight`); campaign: write the campaign table and validate it; streaming: audit the manifest
   (expected counts, every clip present) and copy it into the run directory.
2. `generate`: campaign: `eval.generate.campaign generate`, one shard per GPU group (resumable; failed rows are
   retried on rerun); streaming: `eval.generate.streaming_shards` -> `eval.generate.streaming`.
3. `merge`: campaign: `eval.generate.campaign merge` (complete, error-free coverage, one generation setting);
   streaming: `eval.benchmarks.merge_predictions`, native metrics (`eval.scoring.streaming_metrics`), and a check
   that refuses missing turns, generation errors or more than 5 % empty answers.
4. `score`: starts gpt-oss-20b (`eval/serve_grader.sh`), scores, stops it. Campaign:
   `eval.scoring.campaign`; streaming: `eval.scoring.streaming_summary` (Grader B), which also writes the
   score file.
5. `publish` (campaign): `results/<run_id>/<benchmark>/{metrics,score_summary}.json`; refuses partial coverage.

`--grader_url http://host:port/v1 [--grader_model NAME]` scores against an already running grader server of the right
profile instead of starting one. Example Slurm launchers are in `eval/slurm/`: `eval_campaign.sbatch` /
`eval_streaming.sbatch` (one node, call `python -m eval.run`), `campaign_generate.sbatch` + `campaign_worker.sh` +
`campaign_score.sbatch` (multi-node campaign generation, then scoring; `campaign_score_pair.sbatch` scores two runs
side by side), `serve_grader.sbatch` + `resolve_grader.sh` (a long-lived Grader B server).

### Outputs (under `${OMNISTREAM_WORKSPACE}`)

| Path | Content |
|---|---|
| `results/<run_id>/<benchmark>/score_summary.json` | `score_percent` (the reported number), `score_fraction`, `metric_namespace`, `scored` / `expected`, model, adapter |
| `results/<run_id>/<benchmark>/metrics.json` | full metrics of the benchmark's scorer (per family / axis / task) |
| `campaigns/<run_id>/<group>/` | campaign benchmarks: `<dataset>/predictions_shard_*.jsonl`, `<dataset>/predictions.jsonl`, `generation_summary.json`, grader caches (`judge_a_per_sample.jsonl`, `semantic_judge_per_turn.jsonl`, `judge_b_per_rubric.jsonl`), `score_summary.json`, shard logs |
| `results/<run_id>/<egoconv\|omnimmi>/` | streaming benchmarks: `manifest.jsonl`, `manifest.coverage.json`, `predictions_shard_*.jsonl`, `predictions.jsonl`, `metrics.json` (native), `generation_summary.json`, `judge_b_per_turn.jsonl`, `judge_b_summary.json`, `score_summary.json` |

`<group>` is the benchmark name, or the names joined by `-` when several campaign benchmarks run together.

## Benchmarks

All models decode greedily with up to 256 new tokens. Every verdict is cached per item, so a rerun of the score
stage only grades what is missing; a score is reported only when every item has a verdict.

### QIVD (`qivd`)

* Data: the official QIVD release (Qualcomm Interactive Video Dataset): `labels.json` (2,900 rows) and `videos/`.
  Each short first-person clip carries a spoken question in its audio track.
* Manifest:
  ```bash
  python -m eval.benchmarks.prepare --benchmark qivd --annotations /path/to/QIVD/labels.json \
      --media_root /path/to/QIVD/videos --check_media \
      --out_jsonl ${OMNISTREAM_WORKSPACE}/benchmarks/qivd/qivd_repeat_2fps.jsonl
  ```
  One single-turn row per clip: the model sees only the clip and hears the question through the clip audio; the
  system prompt asks for `HEARD: <question>` / `ANSWER: <answer>` and only the answer is graded. The reference is
  the full open-ended answer.
* Run: `python -m eval.run --benchmark qivd --backbone <backbone> [--checkpoint DIR]`
* Grader: Grader A (`eval.grader.grade_answer`) with gpt-oss-20b at temperature 0, given the question transcript,
  the reference and the answer: a declining answer is correct only when the reference also declines; a yes/no
  answer with the reference's polarity is correct unless the grader finds a contradiction; otherwise the grader
  decides. Truncated or failed verdicts are repaired with a verdict-only request.
* Metric: accuracy over the 2,900 questions (`judge_a_accuracy`); per-family accuracies in `metrics.json`.

### OmniStream-Bench single-turn (`omnistream_st`)

* Data: the held-out OmniStream-Bench split, written by the data pipeline (`python -m data_gen.run --config
  configs/data/omnistream_instruct.yaml --step export`) to
  `${OMNISTREAM_WORKSPACE}/data/export/bench/omnistream_bench_single_turn.jsonl` (1,334 questions, one clip per
  question with the spoken question mixed into its audio).
* Run: `python -m eval.run --benchmark omnistream_st --backbone <backbone>` (or together with QIVD).
* Grader and metric: as QIVD (Grader A, accuracy over the 1,334 questions).

### OmniStream-Bench multi-turn (`omnistream_mt`)

* Data: `${OMNISTREAM_WORKSPACE}/data/export/bench/omnistream_bench_multi_turn.jsonl` from the same export: the
  longest verified prefix of each held-out conversation, up to four interleaved clip + spoken-question turns
  (317 conversations, 787 turns).
* Run: `python -m eval.run --benchmark omnistream_mt --backbone <backbone>`. Turn k sees the earlier clips, the
  spoken questions and the model's own earlier answers. For Nemotron the vLLM servers accept 16 videos per prompt
  (`NEMOTRON_LIMIT_VIDEO`, set in the config).
* Grader: the semantic grader (`eval.grader.SemanticJudge`, prompt `SEMANTIC_SYSTEM`) with gpt-oss-20b
  (temperature 0, reasoning effort low): a turn is incorrect when the answer contradicts the reference, answers a
  different question, is empty, refuses, or states facts the reference does not support.
* Metric: accuracy over all 787 turns (`convqa_llm_judge_accuracy`); BLEU / token F1 diagnostics in `metrics.json`.

### AudioMC (`audiomc`)

* Data: the AudioMC test set on Hugging Face (`ScaleAI/audiomc`, `data/test-00000-of-00001.parquet`): audio-only
  multi-turn conversations with rubric items for the final response.
* Manifest (decodes the embedded audio to `<media_root>/<conversation>/user_turn_NN.wav`):
  ```bash
  python -m eval.benchmarks.prepare --benchmark audiomc \
      --annotations /path/to/audiomc/data/test-00000-of-00001.parquet --check_media \
      --out_jsonl ${OMNISTREAM_WORKSPACE}/benchmarks/audiomc/audiomc.jsonl
  ```
* Run: `python -m eval.run --benchmark audiomc --backbone <backbone>`. Each user turn is one audio input, earlier
  assistant turns are the dataset's fixed reference text, and only the final response is generated.
* Grader: the dataset card's per-rubric prompt (`eval/scoring/audiomc.py`) with gpt-oss-20b at reasoning
  effort high, temperature 0, top_p 1, 11,264 output tokens; each rubric item is graded independently, and empty or
  failed responses fail all of their items.
* Metric: criterion pass rate = passed rubric items / all 1,712 items
  (`audiomc_dataset_card_rubric_gptoss20b_pass`); per-axis rates in `metrics.json`. Report it on its own axis; it
  is not a QA accuracy.

### EgoConv (`egoconv`)

* Data: the conversation task of EgoWearBench (Wearable-AI challenge), validation split, from the Hugging Face
  dataset `facebook/wearable-ai` (gated): the annotation file with 700 conversations (questions, answers and video
  intervals per turn) and the validation videos.
* Manifest:
  ```bash
  python -m eval.benchmarks.prepare --benchmark wearable_ai \
      --annotations /path/to/egoconv_val.jsonl --media_root /path/to/egoconv/val --check_media \
      --out_jsonl ${OMNISTREAM_WORKSPACE}/benchmarks/egoconv/egoconv.jsonl
  ```
  Each turn sees the starter kit's frames: four per question interval, accumulated over the conversation and reduced
  to at most 32 (encoded at 2 fps); the public videos have no audio.
* Run: `python -m eval.run --benchmark egoconv --backbone <backbone>`. Optional: precompute and verify the causal
  clips once for all models with `python -m eval.benchmarks.materialize_media --eval_jsonl <manifest>
  --media_cache ${OMNISTREAM_WORKSPACE}/benchmarks/streaming_media_cache --workers 16 --out_json <report.json>`.
* Grader: Grader B (`eval.grader.grade_one`, `_INDOMAIN_PROMPT`): the QIVD grader's factual-consistency
  prompt adapted to streaming (staying silent is correct when the reference expects it), gpt-oss-20b at reasoning
  effort high, temperature 0, top_p 1, 11,264 output tokens; verdicts truncated twice are repaired with a
  verdict-only request. `eval.scoring.streaming_summary` checks the prompt hash before judging.
* Metric: accuracy over all 4,415 turns (`judge_b_gptoss20b_indomain_semantic_accuracy`).

### OmniMMI (`omnimmi`)

* Data: the OmniMMI release on Hugging Face (`bigai-nlco/OmniMMI`): the six task annotation files
  (`action_prediction.json`, `dynamic_state_grounding.json`, `multiturn_dependency_reasoning.json`,
  `proactive_alerting.json`, `proactive_turntaking.json`, `speaker_identification.json`) and `videos/` (optionally
  the provided `clips/`). `python -m eval.benchmarks.download_media --plan_json <map of repository:path -> bytes>
  --output_root <dir>` downloads the media of both streaming benchmarks with size checks and resume
  (`--wearable_token_file` for the gated EgoConv dataset).
* Manifest:
  ```bash
  python -m eval.benchmarks.prepare --benchmark omnimmi --annotations /path/to/OmniMMI \
      --media_root /path/to/OmniMMI --task all --poll_interval_s 5 --check_media \
      --out_jsonl ${OMNISTREAM_WORKSPACE}/benchmarks/omnimmi/omnimmi.jsonl
  ```
  SG, MD, SI and PA turns see the cumulative `[0, t]` stream; MD replaces `##ANSWER##` with the model's previous
  answer.
* Run: `python -m eval.run --benchmark omnimmi --backbone <backbone>`. For Nemotron the clip audio is passed as an
  explicit 16 kHz block of the last 600 s (`NEMOTRON_AIV_MODE=explicit`, set in the config): the clips run
  15-35 minutes, beyond vLLM's audio-in-video limit.
* Grader: Grader B as for EgoConv, on the SG, MD and SI turns; AP (choice accuracy), PA (first-alert accuracy) and PT
  (silence accuracy) keep their native metrics, reported in `metrics.json` and `judge_b_summary.json`.
* Metric: accuracy pooled over the 1,690 SG + MD + SI turns (turn-weighted, not a macro average of the three tasks).

## Grader server

`eval/serve_grader.sh <profile>` serves `gpt-oss-20b` behind vLLM's OpenAI-compatible server; `eval.run`
starts and stops it in the score stage. The two profiles are the settings behind the reported numbers (the context
length also bounds the graders' effective output budget):

| Profile | Used by | Served name | vLLM settings |
|---|---|---|---|
| `campaign` | QIVD, OmniStream-Bench ST / MT, AudioMC | `openai/gpt-oss-20b` | 1 GPU, `--max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90` |
| `stream` | EgoConv, OmniMMI (Grader B) | `gptoss` | 2 GPUs (TP 2), `--max-model-len 8192 --gpu-memory-utilization 0.85` |

To keep one grader server up across runs: `CUDA_VISIBLE_DEVICES=0,1 bash eval/serve_grader.sh stream`, then
`python -m eval.run ... --grader_url http://<host>:8911/v1`.

## Code layout

Every module runs as `python -m eval.<package>.<module>` from the repository root; the shell scripts put the
repository root first on `PYTHONPATH`.

```
eval/
  run.py          entry point (configs/eval/*.yaml)
  grader.py       the LLM graders: Grader A (answer grader), Grader B (QIVD grader prompt and its streaming
                  variant), semantic grader
  serve_grader.sh gpt-oss-20b grader server (vLLM, profiles campaign / stream)
  harness.py      model registry (Qwen3-Omni, Gemma-4, Nemotron), conversation builder, media budgets,
                  explicit-audio path, Grader A client -- the one harness of both protocols
  preflight.py    prepare-stage check of the registry entry, weights and adapter keys
  models/         backends.py (generation backends of both protocols, protocol switch, see below);
                  nemotron.py (Nemotron vLLM client), serve_nemotron.sh + nemotron_servers.sh (its vLLM servers)
  benchmarks/     manifest builders (prepare.py; qivd.py, egoconv.py, omnimmi.py, audiomc.py, common.py), causal
                  media (media.py, materialize_media.py), download_media.py, merge_predictions.py
  generate/       campaign protocol: campaign.py (generate / merge), multi_turn.py (OmniStream-Bench multi-turn),
                  external.py (AudioMC); streaming protocol: streaming_shards.py -> streaming.py
  scoring/        campaign protocol: campaign.py with single_turn.py (Grader A), multi_turn.py +
                  multi_turn_metrics.py (semantic grader, BLEU / token F1), audiomc.py (rubric grader);
                  streaming protocol: streaming_metrics.py (native metrics), streaming_judge.py (Grader B),
                  streaming_summary.py (Grader B score file), streaming.py (Grader B scorer commands)
  slurm/          example Slurm launchers
```

### Backbones and protocols

| Backbone | Registry entry (pretrained / fine-tuned) | Audio | Fine-tuned weights |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct | `qwen3_omni_30b_instruct` / `qwen3_omni_30b_sft` | audio track of the clip (`use_audio_in_video`) | PEFT LoRA on the thinker, keys normalized by `sft/adapters/strip_thinker_prefix.py` |
| Gemma-4-E4B-it | `gemma_4_e4b_it` / `gemma_4_e4b_it_sft` | clip audio as separate inputs of at most 30 s | PEFT LoRA |
| Nemotron-3-Nano-Omni-30B-A3B | `nemotron3_nano_omni_vllm` | native audio-in-video (OmniMMI: explicit block) | LoRA merged into the served weights |

The campaign protocol exports the media budget of training (`FPS=2`, `FPS_MAX_FRAMES=45`, `VIDEO_MAX_PIXELS=100352`,
`VIDEO_MIN_PIXELS=25088`, `USE_AUDIO_IN_VIDEO=true`). The streaming protocol keeps the harness defaults (2 fps,
64 frames per clip unless the manifest's `media_config` sets a budget, as EgoConv does) and takes the
audio-in-video switch from each manifest row. Long Gemma-4 inputs that run out of GPU memory are retried with half
the frames down to 8, then with the audio limited to its most recent 240 s, halved down to 30 s. Two behaviours
are protocol-specific and selected in `eval/models/backends.py`: Gemma-4 truncates the video processor's frame indices
to the requested count in the campaign protocol only, and the Qwen3-Omni campaign backend honours a
`QWEN_MAX_NEW_TOKENS` override (never set by the launchers).

## Tests

```bash
python -m pytest -q tests/test_eval_harness.py tests/test_eval_run.py tests/test_eval_judges.py
python -m unittest tests.test_eval_harness tests.test_eval_run tests.test_eval_judges   # without pytest
```

No GPU, network or model weights are needed (torch, peft, qwen-omni-utils, ffmpeg and the grader endpoints are
faked). `tests/test_eval_harness.py` covers the harness, the backends and the runners (registry, media budget of
each protocol, explicit audio, generation settings, sharded generation, merge and resume);
`tests/test_eval_judges.py` the graders and scorers (pinned Grader B prompt, Grader A rules, Grader B requests,
scorer commands, strict summary readers, score files); `tests/test_eval_run.py` the resolved plans of every
benchmark and backbone and the in-process steps of `eval.run`.
