# OmniStream

Xingrui Wang<sup>1,2</sup>, Nilesh Kulkarni<sup>1</sup>, Varun Nagaraja<sup>1</sup>, Alan Yuille<sup>2</sup>

<sup>1</sup>Meta, <sup>2</sup>Johns Hopkins University

Code for **"Learning Transferable Interaction Capabilities in Omni-modal LLMs"**: the data synthesis pipeline that
builds OmniStream-Instruct, Verified Sampling Fine-Tuning (VSFT), reinforcement learning (GRPO and on-policy
distillation), and the evaluation on OmniStream-Bench and external benchmarks.

OmniStream adapts omni-modal LLMs to spoken, multi-turn interaction over audio-visual streams: the user's request is
spoken inside the scene audio, and new audio-visual segments and earlier answers alternate in temporal order.

## Repository layout

```
configs/      every setting: paths, data pipeline, backbones, SFT / VSFT, RL, evaluation
omnistream/   shared library: configs, JSONL I/O, LLM client, media tools, record schema, decontamination index
data_gen/     data synthesis: the six pipeline steps and the export of the final collection
sft/          SFT and VSFT: training targets, the training file, LoRA training for each backbone
rl/           GRPO and on-policy distillation (OPD), starting from a VSFT model
eval/         evaluation: one entry point for every benchmark and backbone, judges, scorers
patches/      two small patches to ms-swift and deepspeed, and the Gemma-4 video start-up hook
docs/         where to get the models and the datasets
```

Each code folder has its own README with the details.

## Setup

```bash
pip install -e ".[train]"                        # ".[data]" or ".[eval]" for data generation / evaluation only
cp configs/paths.example.env configs/paths.env   # set OMNISTREAM_STORAGE, OMNISTREAM_WORKSPACE, ...
source configs/paths.env
```

Run every command from the repository root. Training also needs the patched ms-swift and deepspeed site
(`patches/README.md`).

`docs/MODELS.md` lists the models and where to put them, and `docs/DATA.md` lists the datasets and where to put
them.

Models (Hugging Face names, placed under `${OMNISTREAM_STORAGE}/models/`): Qwen3-Omni-30B-A3B-Instruct,
Gemma-4-E4B-it and Nemotron-3-Nano-Omni-30B-A3B (the trained backbones); gpt-oss-20b (QA generation, rewriting and
judging), Qwen3-30B-A3B-Instruct-2507 (cross-model verification), Qwen3-TTS-12Hz-1.7B-Base (speech synthesis),
Qwen2.5-VL-7B (speaker gender for voice selection). LLMs are served behind OpenAI-compatible endpoints (vLLM); the
endpoints are set in the configs.

## 1. Data: OmniStream-Instruct

One pipeline generates the whole collection, step by step as in the paper:

| Step | Module | |
|---|---|---|
| 1 | `data_gen/step1_annotation.py` | basic annotation: native timestamped annotations, visual and audio captions |
| 2 | `data_gen/step2_qa.py` | single-turn QA with question time and evidence interval |
| 3 | `data_gen/step3_conversation.py` | multi-turn conversation construction |
| 4 | `data_gen/step4_spoken_rewrite.py` | spoken-style rewriting |
| 5 | `data_gen/step5_speech_mixing.py` | speech synthesis with context-matched voices and scene mixing |
| 6 | `data_gen/step6_verification.py` | verification: rule gates, cross-model checks, weighted quality score |
| export | `data_gen/export.py` | model inputs, decontamination, held-out split, final collection, OmniStream-Bench |

```bash
python -m data_gen.run --config configs/data/omnistream_instruct.yaml --step all
```

Raw datasets (download from their official sources, see `data_gen/README.md`): CaptainCook4D, Ego4D, Ego-Exo4D,
HD-EPIC, HoloAssist, Perception Test (train split) and AMI. The output is
`${OMNISTREAM_WORKSPACE}/data/export/omnistream_instruct.jsonl`, plus the OmniStream-Bench single-turn and multi-turn
files and the census tables. Evaluation-set videos are excluded before generation
(`data_gen/splits/heldout_video_uids.json`, `data_gen/splits/egoexo4d_excluded_takes.json`) and every item passes the
decontamination index at export.

## 2. SFT and VSFT

Every backbone trains on the full collection with the same recipe (`configs/sft/recipe.yaml`). SFT and VSFT use the
same rows and schedule; they differ only in the targets. VSFT targets are the backbone's own verified answer, else a
verified hinted answer, else the reference.

```bash
CFG=configs/sft/vsft_qwen3_omni.yaml     # or {sft,vsft}_{qwen3_omni,gemma4,nemotron}.yaml
python -m sft.targets --config $CFG      # training targets
python -m sft.mixture --config $CFG      # training file in the backbone's format
python -m sft.train   --config $CFG      # LoRA training (inside a Slurm allocation)
CONFIG=$CFG sbatch sft/backbones/qwen3_omni/train.sbatch   # or: Slurm allocates the nodes and runs sft.train
```

## 3. Reinforcement learning

GRPO and OPD continue from a VSFT model, one cycle per call (`rl/README.md`):

```bash
python -m rl.run --config configs/rl/opd_qwen3_omni.yaml --cycle 1   # or {grpo,opd}_{qwen3_omni,gemma4,nemotron}.yaml
```

## 4. Evaluation

```bash
python -m eval.run --benchmark qivd --backbone qwen3_omni --checkpoint <adapter dir>
```

Benchmarks: QIVD, EgoConv, OmniMMI, AudioMC, and OmniStream-Bench single-turn and multi-turn. `eval/README.md` lists
the data sources, the manifest builders and the metrics.

## Contributing

See the [CONTRIBUTING](CONTRIBUTING.md) file for how to help out.

## Third-party software

OmniStream does not include FFmpeg or any other media binaries. Video and audio decoding uses third-party packages that
you install yourself, each under its own license: FFmpeg and ffprobe (taken from your `PATH`), `decord`, and
`imageio-ffmpeg`, whose wheel ships its own FFmpeg binary. Some prebuilt FFmpeg binaries, including the ones in the
`decord` and `imageio-ffmpeg` wheels, are GPL builds; check that their licenses suit your use. The patches in `patches/`
change ms-swift and DeepSpeed, which are licensed under Apache-2.0; the patched files stay under that license.

## License

OmniStream is CC-BY-NC 4.0 licensed, as found in the LICENSE file.

## Citation

```bibtex
@misc{wang2026omnistream,
  title  = {Learning Transferable Interaction Capabilities in Omni-modal {LLMs}},
  author = {Wang, Xingrui and Kulkarni, Nilesh and Nagaraja, Varun and Yuille, Alan},
  year   = {2026}
}
```
