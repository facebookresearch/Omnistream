# SFT and VSFT

Every backbone (Qwen3-Omni-30B-A3B-Instruct, Gemma-4-E4B-it, Nemotron-3-Nano-Omni-30B-A3B) trains on the full
OmniStream-Instruct collection with one recipe. `configs/sft/recipe.yaml` holds the shared target rules and schedule;
`configs/sft/sft_<backbone>.yaml` and `configs/sft/vsft_<backbone>.yaml` inherit `configs/backbones/<backbone>.yaml`
(model, LoRA, optimizer), include `recipe.yaml` and add only what is backbone- or recipe-specific: the backbone endpoint for VSFT,
`targets.mode: reference` for SFT, and half an epoch for Gemma-4 (paper Appendix; one epoch otherwise). SFT and VSFT
train on the same rows with the same schedule; only the targets differ.

```
sft/
  targets.py                training targets: SFT (references) or VSFT (own -> hinted -> reference), any backbone
  mixture.py                the training file in each backbone's row format
  train.py                  LoRA training launcher (calls backbones/<backbone>/worker.sh on every node)
  backbones/qwen3_omni/     ms-swift LoRA worker and Slurm script
  backbones/gemma4/         ms-swift LoRA worker and Slurm script
  backbones/nemotron/       HF + PEFT trainer (train_lora.py, explicit_audio.py), LoRA merge, DeepSpeed configs
  adapters/                 strip_thinker_prefix.py: ms-swift Qwen3-Omni adapter -> the PEFT layout that eval and RL load
```

```bash
source configs/paths.env                       # OMNISTREAM_{REPO,STORAGE,WORKSPACE}
CFG=configs/sft/vsft_qwen3_omni.yaml           # or {sft,vsft}_{qwen3_omni,gemma4,nemotron}.yaml
python -m sft.targets --config $CFG [--shard i --num_shards n]   # 1. targets (resumable)
python -m sft.mixture --config $CFG                               # 2. training file
python -m sft.train   --config $CFG                               # 3. LoRA training (one node or a Slurm allocation)
CONFIG=$CFG sbatch sft/backbones/qwen3_omni/train.sbatch          #    or let Slurm allocate the nodes for step 3
```

Every entry point takes `--dry_run` (print the plan, write nothing) and `--limit N` (smoke test: N examples, N rows,
N optimizer steps). Outputs go to `${OMNISTREAM_WORKSPACE}/training/<recipe>/<backbone>/`: `targets*.jsonl` (one
record per example: target, its source, every attempt and verdict), `targets.report.json` (target sources and drops
per rule), `train.jsonl` (the trainer input), `train.provenance.jsonl` (line-aligned example ids, rules and target
sources) and `mixture.report.json`. Checkpoints go to `${OMNISTREAM_WORKSPACE}/checkpoints/<recipe>_<backbone>/`.

## Endpoints (VSFT only)

`sft/targets.py` talks to two OpenAI-compatible servers:

* `llm.judge` (recipe.yaml): gpt-oss-20b, e.g. `eval/serve_grader.sh` or
  `vllm serve openai/gpt-oss-20b --port 8001`.
* `llm.policy` (vsft_<backbone>.yaml): the frozen backbone, e.g.
  `vllm serve ${OMNISTREAM_STORAGE}/models/Qwen3-Omni-30B-A3B-Instruct --port 8010 --allowed-local-media-path /
  --limit-mm-per-prompt '{"video": 16, "audio": 32}'`. The served model name defaults to the config's `model:` path.
  Requests use local `file://` media, greedy decoding with 256 new tokens, 2 fps / at most 45 frames
  (`extra_body.media_io_kwargs`); Qwen3-Omni and Nemotron hear the clip's own soundtrack (`use_audio_in_video`),
  Gemma-4 gets it as explicit <= 30 s audio blocks; Nemotron runs in instruct mode (`enable_thinking: false`).

## Training rows

`sft/mixture.py` makes one example per kept turn of every kept conversation (`keep: false` conversations and
turns are skipped) and picks its target rule from how the conversation was built (`mixture.rule_for`):

| Conversation | Rule | Row |
|---|---|---|
| single-turn (`kind: single`) | `qa` | the turn on its own per-question clip |
| chronological streaming-QA conversation (`meta.builder: chronological`) | `qa` | each turn on its own per-question clip, no history |
| other multi-turn video conversations (`kind: multi`) | `dialogue` | the turn after the earlier turns as verified history; only the final answer is trained |
| audio-only conversations (`kind: audio_only`) | `audio` | the turn after its spoken history |

Every example with a target becomes a row; the rows get one seeded shuffle (`mixture.seed: 20261030`). A row whose
media cannot be produced is skipped and counted in `mixture.report.json`.

## Target rules (`sft/targets.py`)

The backbone answers exactly the training input (`sft/mixture.py` renders both); the judge sees the question
transcript, the verified reference and the candidate. Every rule ends with the reference answer when no response is
verified, so every example gets a target unless the leak policy drops it.

* `qa`: own answer -> style gate (wrong person, fragment, extra question, question echo, "the user") + judge; else
  regeneration with the reference turned into terse facts inside a note hidden from the user, appended to the
  system prompt -> near-copy / style / meta-talk / length filters + judge; else the reference. Silent turns keep the
  silence token; turns without a spoken question (proactive) go straight to the hinted answer.
* `dialogue`: the judge also sees the earlier turns and the annotated stream facts; own answer -> gate (empty, think
  or silence, CJK, > 60 words, style) + judge; else one hinted regeneration -> gate (+ note talk) + judge; else the
  reference.
* `audio`: own greedy answer -> code checks (truncated at the token cap, meta talk, echo, speaking as the user,
  standing instructions of retention conversations, leak) + judge (correct, complete, instructions kept, score >= 7);
  for implicit / ambient memory conversations three more sampled answers (temperature 0.8, top-p 0.95) and the
  accepted one with the best score; else the reference.
* Leak policy (`omnistream/leakindex.py`): a single-turn example whose spoken question hits a test benchmark is
  dropped (`question_leak`); a `qa` target sharing an 8-gram with test-benchmark text falls back to the next option,
  and the example is dropped when the reference leaks too (`reference_leak`); `audio` answers sharing an 8-gram with
  any benchmark fail the code checks (`reference_leak` when the reference also leaks); a `dialogue` target sharing an
  8-gram with any benchmark drops the example (`answer_leak`).
* Gemma-4 needs a soundtrack on every clip (explicit audio); a clip without one drops its example (`no_audio_track`).
* A backbone or judge request that fails after its retries leaves the example unfinished (rerun to complete it).

Settings (`targets:` in recipe.yaml), set to the unified values: `qa.hint_passes: [perspective]` (one hinted pass that
quotes the spoken question, lists the reference facts and asks to address the user as "you"; `[]` gives own answer
else reference, `[facts, question, perspective]` three hinted passes),
`dialogue.hint: true`, `audio.best_of_k: 4` on `implicit_memory` / `ambient_memory`, and
`leak_check.question_hits: drop` (`reference` keeps such rows with their reference target, `ignore` skips the question
check). Changing any `targets:` setting invalidates finished targets (each record carries a fingerprint of its example
and settings).

## Row formats (`sft/mixture.py`)

| Backbone | Single-turn row | Multi-turn row | Audio-only row |
|---|---|---|---|
| Qwen3-Omni (ms-swift) | `<video>`; the clip's soundtrack carries the question | one `<video>` segment per user turn; history `"loss": false` | 2 s blank clip + one `<audio>` per turn |
| Gemma-4 (ms-swift) | `<video>` + explicit <= 30 s `<audio>` blocks of its soundtrack | causal prefix clip + its audio blocks; later user turns empty | as Qwen3-Omni |
| Nemotron (HF + PEFT) | `<video>` (native audio in video) | causal prefix clip; later user turns empty | one `<audio>` per turn, no video |

## Collection fields read

The collection is `data.collection` (default `${OMNISTREAM_WORKSPACE}/data/export/omnistream_instruct.jsonl`, written
by `data_gen/export.py`); relative media paths resolve against `data.media_root`. Per conversation: `conv_id`, `kind`
(single / multi / audio_only), `meta.builder`, `dataset`, `view`, `task_family`, `keep`, optional `system`,
`perspective` (multi-turn video) and the audio-only judge context (`type`, `spec`, `ambient`, `answer_key`,
`must_account_for`, `requirements`; also accepted under `meta`). Per turn: `question` (transcript), `answer`
(reference), `window_video` (single-turn clip ending after the spoken question), `segment_video` / `prefix_video`
(multi-turn clips), `audio` (audio-only speech), `facts`, `skill`, `task_family`, `keep`, `checks`, `current_text`,
`final_intent`, `typed`. The full list with fallbacks is in the `sft/mixture.py` docstring.
