# OmniStream-Instruct data pipeline

The six steps of the paper's data synthesis pipeline and the export that renders model inputs, removes benchmark
overlap, splits off OmniStream-Bench and writes the collection with its statistics (the paper's source and task-family
tables).

```
data_gen/
  run.py                    one driver for all steps
  step1_annotation.py ... step6_verification.py, export.py
  rebuild.py                rebuilds the released data (OmniStream-Instruct, OmniStream-Bench) from its annotations
  release.py                annotations of a collection you build with the pipeline, and their rebuild
  sources/                  one adapter per dataset (CaptainCook4D, Ego4D, Ego-Exo4D, HD-EPIC, HoloAssist,
                            Perception Test, AMI, audio-only and paralinguistic items)
  tasks.py                  task families and how every question type maps to them
  tts.py                    speech synthesis, voice bank and voice assignment (own wearer voice first)
  verify.py                 rule gates, cross-model checks and the weighted quality score
  prompts/                  every LLM prompt, named by step
  splits/                   held-out evaluation videos, excluded Ego-Exo4D takes, Ego4D live sessions, voice bank cuts
```

```bash
source configs/paths.env            # OMNISTREAM_REPO / OMNISTREAM_STORAGE (inputs) / OMNISTREAM_WORKSPACE (outputs)
python -m data_gen.run --config configs/data/omnistream_instruct.yaml --step all
```

`data_gen/run.py` runs `--step all` (1, 2, 3, 4, 5, 6, export in order) or one step (`--step 1` ... `--step 6`,
`--step export`). Every step also runs on its own (`python -m data_gen.<step> --config ...`) and accepts the same flags:
`--limit N` (smoke test on the first N items), `--dry_run` (print the plan; no model calls, no outputs) and
`--shard i --num_shards n` (process one shard; run the step once more without `--num_shards` where it publishes a
merged output). Steps are resumable: finished items are cached under the step's directory and skipped on a rerun.
All outputs go to `${OMNISTREAM_WORKSPACE}/data/<step>/`; inputs are read from `${OMNISTREAM_STORAGE}` (raw datasets,
models, benchmark downloads). The config `configs/data/omnistream_instruct.yaml` defines the model endpoints and
one section per step; unknown keys are an error.

## Steps

| Step | Paper | Command | Input -> output (under `${OMNISTREAM_WORKSPACE}/data/`) | Models |
|---|---|---|---|---|
| 1 | Basic annotation | `--step 1` | raw datasets -> `step1_annotation/`: `sources.jsonl` (one Source per recording, train split only), `timelines.jsonl` (native timestamped annotations + verified visual/audio captions) | Qwen3-Omni-30B-A3B-Instruct (captions), a GPT reasoning model (deletion-only caption verification), Gemini 3.1 Pro (Ego4D AVD speech) |
| 2 | Single-turn QA | `--step 2` | step 1 -> `step2_qa/qa.jsonl` (QA with question time and an evidence interval ending no later than it) | gpt-oss-20b and Qwen3-30B-A3B-Instruct-2507 (generation, verification by the other model) |
| 3 | Multi-turn conversations | `--step 3` | steps 1-2 -> `step3_conversation/conversations.jsonl` (chronological conversations with LLM follow-up rewrites, multi-turn video dialogues, audio-only dialogues) | gpt-oss-20b, Qwen3-30B-A3B-Instruct-2507 |
| 4 | Spoken-style rewriting | `--step 4` | step 3 -> `step4_spoken_rewrite/conversations.jsonl` (spoken wording, style, emotion per request) | gpt-oss-20b (rewrite, meaning check) |
| 5 | Speech synthesis and scene mixing | `--step 5` | step 4 -> `step5_speech_mixing/conversations.jsonl` (voice, TTS wav, gain and placement per request; the conversation span rendered with the requests mixed into the scene audio) | Qwen3-TTS-12Hz-1.7B-Base (GPU), Qwen2.5-VL-7B-Instruct (visible-speaker gender), Qwen3-Omni-30B-A3B-Instruct (transcription check) |
| 6 | Verification | `--step 6` | steps 1, 2, 5 -> `step6_verification/verified.jsonl` + `report.json` | gpt-oss-20b (judge, audio-only reference judge), Qwen3-30B-A3B-Instruct-2507 (cross-model and cross-turn re-answering), the caption-verification VLM (frame check, exo audit) |
| export | Model inputs, splits, collection, statistics | `--step export` | step 6 -> `export/` (below) | none (ffmpeg; scikit-learn for the TF-IDF near-duplicate index) |

Serve the open models with vLLM's OpenAI-compatible server (`vllm serve <model> --port <port>`) and set the
`llm:` endpoints in `configs/data/omnistream_instruct.yaml`; hosted models read their key from `OPENAI_API_KEY`.

### Step 6: verification (`data_gen/step6_verification.py`, `data_gen/verify.py`)

Every turn gets a weighted quality score over ten aspects (grounding .18, temporal alignment .15, decision
correctness .14, answer uniqueness .12, modality necessity .12, taxonomy .10, naturalness .08, source reliability
.06, no leakage of future evidence .03, diversity .02). The aspect scores come from rule-based gates (evidence
ends before the question time, proactive alerts within 3 s of the onset, silent windows at least 10 s from any
question, answer type matching the interaction mode), an LLM judge (grounding, uniqueness, naturalness, taxonomy)
and the reliability prior of the annotation source (native labels and real human questions 1.0, rules over native
labels 0.8, sampled negatives 0.7, verified LLM questions 0.6). Turns scoring at least 0.85 form the gold tier and at
least 0.75 the silver tier; 0.65-0.75 is kept for training only, lower scores are dropped. On top:

* LLM-written questions not cross-verified at generation are re-answered from the captions by the other model and
  kept only if both answers agree;
* multi-turn conversations with rewritten follow-ups: every turn is re-answered from the facts up to its own moment
  and the earlier dialogue; the longest agreeing prefix (at least two turns) is kept (cross-turn consistency);
* audio-only conversations: every reference reply is judged against the conversation and the user's standing
  instructions (correct, complete, instructions kept, score >= 7); a failing reply drops the conversation unless a
  verified prefix may be kept;
* Ego-Exo4D: a vision-language model checks contact sheets of each answer window; contradicted turns are dropped,
  nothing is published below 95% judged coverage, and a 50-turn exo audit must reach 0.80 caption and answer support;
* a dropped turn also drops the turns that depend on it.

### Export (`data_gen/export.py`, `omnistream/leakindex.py`)

* Per-question windows: 90 s before the question (back to the evidence start, at most 240 s) up to 0.5 s after the
  spoken request, 2 fps, 640x360; the clip must contain the whole request.
* Multi-turn conversations: interleaved chunks, one per turn with up to 30 s of context since the previous chunk, at
  most 12 turns per conversation; training and benchmark prefixes keep the last 4 chunks.
* Video-disjoint split: conversations on the source videos listed in `data_gen/splits/heldout_video_uids.json` (306 UIDs) form
  OmniStream-Bench and never enter training.
* OmniStream-Bench: single-turn = held-out requests that were not rewritten as follow-ups (step 3 skipped), one window
  each; multi-turn = the longest prefix of every held-out multi-turn conversation, scored with the model's own
  earlier answers as history.
* LeakIndex decontamination against QIVD, AudioMC, EgoConv, OmniMMI and OmniStream-Bench: a training request sharing
  an 8-gram with benchmark text, equal to a benchmark question, contained in one (5-grams, short questions) or a
  TF-IDF near duplicate (cosine >= 0.9), or an answer sharing an 8-gram, truncates its conversation there; benchmark
  media or UUIDs drop the conversation. Point `export.leakindex.benchmarks` at the manifests written by
  `eval/benchmarks/prepare.py`.

Outputs in `${OMNISTREAM_WORKSPACE}/data/export/`:

| File | Content |
|---|---|
| `omnistream_instruct.jsonl` | the collection, one conversation per line: dataset, view, kind, task family; per turn the spoken-request transcript, the reference answer, its placement in the audio, the per-question window (`window_video`), the multi-turn chunk (`segment_video`) or the audio-only turn wav (`audio`) |
| `views/single_turn.jsonl`, `views/interleaved.jsonl`, `views/audio_only.jsonl` | reference-target training rows (messages + media); backbone-specific rows and targets are built by `sft/` |
| `bench/omnistream_bench_single_turn.jsonl`, `bench/omnistream_bench_multi_turn.jsonl` | OmniStream-Bench |
| `census.json` | source table (videos, conversations, turns per source and view), task-family table (turns per task family), interaction modes |
| `leakindex.json`, `report.json` | the benchmark manifests of the decontamination index (reused by `sft/`), build statistics |

## Rebuilding the released data (`data_gen/rebuild.py`)

`python -m data_gen.rebuild --config ... --annotations DIR` rebuilds OmniStream-Instruct and OmniStream-Bench from
their annotations (`docs/DATA.md`) into `${OMNISTREAM_WORKSPACE}/data/export/`. `--stage all` runs everything in one
process; to spread the work over GPUs, run the stages one by one (`tts`, `asr` and `render` take `--shard i
--num_shards n`):

| Stage | |
|---|---|
| `voices` | cuts the bank voices and the camera-wearer intervals from the public videos |
| `tts` | one Qwen3-TTS take per spoken segment without a passing take, with its wording and voice |
| `asr` | transcripts of the new takes for the WER gate of step 5 |
| `render` | each segment keeps its first passing take (at most `release.max_stretch` from the recorded length, WER gate), time-scaled to the recorded length; then the paralinguistic items are rendered (CosyVoice2, GPU) and every clip, speech turn, blank video and audio track (CPU, `--workers` processes) |
| `rows` | the row files with local media paths |

Run `tts` and `asr` `release.attempts` times (default 3) before `render`. A segment whose takes all fail keeps the one
closest to its recorded length. Rerun `render` while it reports recipes waiting for a source: a window cut from a
paralinguistic render waits for the shard that renders it.

## Annotations of your own collection (`data_gen/release.py`)

`python -m data_gen.release write --config ... [--out DIR]` writes annotations of a collection you build with the
pipeline:
`omnistream_instruct.jsonl` (the step-6 conversations the export kept, cut to the kept turns, plus the held-out
ones, without media; every path becomes a reference such as `@ego4d.video_dir/<video_uid>.mp4` or
`@workspace/<path>`, and `voice_ref` records the voice of each conversation) and `wearer_voices.jsonl` (the interval
each camera-wearer voice is cut from).

`python -m data_gen.release rebuild --config ... --annotations DIR` regenerates the media from the public datasets
and exports the result. `--stage all` runs everything in one process; to spread the work over GPUs, run the stages
one by one (`tts`, `asr` and `mix` take `--shard i --num_shards n`, `export` renders in shards and assembles without
them):

| Stage | |
|---|---|
| `prepare` | cuts the voices, renders the paralinguistic clips (CosyVoice), extracts the Clotho clips, writes the step-5 inputs to `data/rebuild/` |
| `tts` | one Qwen3-TTS take per spoken request without a passing take, with the recorded wording and voice |
| `asr` | transcripts of the new takes for the WER gate of step 5 |
| `mix` | each request keeps its first passing take (at most `release.max_stretch` from the recorded duration, WER gate), time-scaled to the recorded duration; step 5 places it at its recorded time, sets its level and renders the conversation span |
| `finalize` | `data/rebuild/conversations.jsonl` |
| `export` | the export step on the rebuilt conversations; the decontamination is not repeated (the release already passed it) |

Run `tts` and `asr` `release.attempts` times (default 3) before `mix`. A request whose takes all fail keeps the one
closest to its recorded duration.

## Expected scale

Paper targets for the released collection: 94,619 turns in 63,360 conversations; audio-visual interaction 70,449 turns
over 10,961 source videos (egocentric 36,355, exocentric 23,965, third-person 9,844 turns) and audio-only spoken
conversations 24,170 turns. OmniStream-Bench: 1,334 single-turn examples and 787 scored turns in 317 multi-turn
conversations. A regenerated collection differs with the sampling of the generating models; `census.json` reports
the same tables for it.

| Source | View | Videos | Conv. | Turns |
|---|---|---:|---:|---:|
| CaptainCook4D | E | 300 | 303 | 1,729 |
| Ego4D | E | 3,299 | 3,226 | 4,797 |
| Ego4D (added ambient sounds, video QA) | -- | 212 | 285 | 285 |
| Ego-Exo4D | E | 2,548 | 23,160 | 27,979 |
| Ego-Exo4D | X | 2,282 | 20,446 | 23,965 |
| HD-EPIC | E | 37 | 37 | 556 |
| HoloAssist | E | 313 | 332 | 1,294 |
| Perception Test | T | 1,942 | 8,043 | 9,529 |
| AMI | T | 28 | 315 | 315 |
| Synthetic spoken dialogues | A | -- | 7,213 | 24,170 |

| Task family | Turns |
|---|---:|
| Spatial and object reasoning | 19,331 |
| Scene and dialogue memory | 18,212 |
| Verification and negative cases | 7,760 |
| Audio reasoning (audio-visual) | 7,614 |
| Temporal reasoning | 4,132 |
| Counting | 3,529 |
| Task guidance / proactive guidance | 2,422 / 3,204 |
| Scene description | 733 |
| Staying silent | 3,512 |
| Audio-only: corrections and edits / conversation memory / audio reasoning / general assistance | 14,593 / 8,105 / 1,173 / 299 |
