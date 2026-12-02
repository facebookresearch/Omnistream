# Data

The pipeline reads raw data from `${OMNISTREAM_STORAGE}` and writes everything it produces to
`${OMNISTREAM_WORKSPACE}`. The folders below are the defaults in `configs/data/omnistream_instruct.yaml` (training
sources) and `eval/README.md` (benchmarks). If your copy lives elsewhere, change the path in the config.

Each dataset has its own license and most need you to request access first; please follow the instructions on
the dataset's website.

## Training sources

| Dataset | Download |
|---|---|
| CaptainCook4D | https://captaincook4d.github.io/captain-cook/ |
| Ego4D | https://ego4d-data.org/ |
| Ego-Exo4D | https://ego-exo4d-data.org/ |
| HD-EPIC | https://hd-epic.github.io/site/ |
| HoloAssist | https://holoassist.github.io/ |
| Perception Test | https://github.com/google-deepmind/perception_test |
| AMI | https://huggingface.co/datasets/edinburghcstr/ami, https://groups.inf.ed.ac.uk/ami/corpus/ |
| OASST2 | https://huggingface.co/datasets/OpenAssistant/oasst2 |
| Clotho | https://huggingface.co/datasets/gijs/clotho |
| TeleEgo | https://huggingface.co/datasets/H-oliday/TeleEgo-Source |

**CaptainCook4D.** Annotations and the 360p recordings, from the official CaptainCook4D downloader.

```
${OMNISTREAM_STORAGE}/captaincook4d/
  annotation_json/                  step_annotations.json, error_annotations.json (annotations.zip also works)
  recordings/<recording_id>_360p.mp4
```

**Ego4D.** The full-scale videos and the audio-visual diarization (AV) annotations, downloaded with the Ego4D CLI
after you get access on the Ego4D website.

```
${OMNISTREAM_STORAGE}/ego4d/
  full_scale/<video_uid>.mp4
  annotations/av/av_train.json
  annotations/av/av_val.json
```

**Ego-Exo4D.** The metadata (`takes.json`), the annotations and the 448p downscaled takes, downloaded with the
Ego-Exo4D CLI. Only the official train split is used.

```
${OMNISTREAM_STORAGE}/egoexo4d/
  takes.json
  takes/<take>/frame_aligned_videos/downscaled/448/
  annotations/                      splits.json, keystep_*, expert_commentary_*, ...
```

**HD-EPIC.** The videos from the HD-EPIC release and the HD-EPIC annotations repository.

```
${OMNISTREAM_STORAGE}/hd-epic-annotations/    vqa-benchmark/, audio-annotations/, youtube-links/
${OMNISTREAM_STORAGE}/hd_epic/videos/<video_id>.mp4
```

**HoloAssist.** The annotations and the `video_compress` and `video_pitch_shifted` archives (extracted). The
pitch-shifted videos carry the recordings' audio.

```
${OMNISTREAM_STORAGE}/holoassist/annotations/                                   one JSON per recording
${OMNISTREAM_STORAGE}/holoassist/video_compress/<video_name>/Export_py/Video_compress.mp4
${OMNISTREAM_STORAGE}/holoassist/video_pitch_shifted/<video_name>/Export_py/Video_pitchshift.mp4
```

**Perception Test.** The official release in its original layout. Only the train split is used.

```
${OMNISTREAM_STORAGE}/perception_test/        annotations/, videos/, manifest/, misc/
```

**AMI.** The transcripts come from the Hugging Face dataset `edinburghcstr/ami` (the `ihm` configuration, as
Parquet); the media come from the AMI corpus (wide-view video and headset mix of each meeting). Save each meeting's
room-view camera as `raw/<meeting>.video.avi` (`<meeting>.Corner.avi` for ES and EN meetings, `<meeting>.C.avi` for
IS, IB and IN, `<meeting>.Overview1.avi` for TS) and its `<meeting>.Mix-Headset.wav` as `raw/<meeting>.mix.wav`.

```
${OMNISTREAM_STORAGE}/ami/
  ihm/*.parquet
  raw/<meeting>.video.avi
  raw/<meeting>.mix.wav
```

**Audio-only conversations.** The train split of OpenAssistant OASST2 (Hugging Face `OpenAssistant/oasst2`) seeds
the open-ended dialogues, and the train split of Clotho (the Parquet copy on Hugging Face, `gijs/clotho`) provides
the ambient sounds.

```
${OMNISTREAM_STORAGE}/oasst2/*.parquet
${OMNISTREAM_STORAGE}/clotho/data/train-*.parquet
```

**TeleEgo.** Two of the voices used for speech synthesis come from TeleEgo (participants P4 and P5).

```
${OMNISTREAM_STORAGE}/teleego/merged_P4.mp4
${OMNISTREAM_STORAGE}/teleego/merged_P5.mp4
```

Speech synthesis speaks each question in a real voice. For Ego4D videos it uses the camera wearer's own voice: step 1
finds the wearer's clean speech in the AV diarization and cuts it from the video. Other videos get one of 102 bank
voices (100 Ego4D camera wearers and the two TeleEgo speakers), matched to the gender of the person on screen; step 5
cuts these from your Ego4D and TeleEgo copies using `data_gen/splits/voice_bank_sources.jsonl`. So there is nothing
extra to download, and the same goes for the lists that keep evaluation videos out of the training data and
the Ego4D recordings that step 1 captions (`data_gen/splits/`).

## OmniStream-Instruct and OmniStream-Bench annotations

The released data holds annotations only:

* `omnistream_instruct_train.jsonl`: the training rows (ms-swift format in the Qwen3-Omni row layout: `messages` with
  the training targets, `videos`, `audios`);
* `runs/<backbone>/<version>.jsonl`: the training file of each model version in the paper (for example
  `runs/gemma-4-e4b-it/vsft.jsonl`), in the row layout of that backbone's trainer;
* `bench/omnistream_bench_single_turn.jsonl` and `bench/omnistream_bench_multi_turn.jsonl`: OmniStream-Bench;
* `media.jsonl`: a recipe for every video and audio file the rows name (`@media/<id>`).

A clip recipe gives the window of a public video, the spoken requests mixed into it (wording, voice, start time and
recorded length), the background under them and the encoding; an audio-only turn gives its wording and voice. A clip
with a typed question keeps the window's own sound, and an `audio_track` recipe gives the sound of a clip as mono 16 kHz
pieces of at most 30 s (Gemma-4 reads sound only as separate audio inputs). Paths in recipes are references into the
datasets above: `@ego4d.video_dir/<video_uid>.mp4` means `<video_uid>.mp4` under `sources.ego4d.video_dir` of the data
config. The voices are cut from the same videos (`data_gen/splits/voice_bank_sources.jsonl`), so there is nothing else
to download.

With the datasets in place and the speech models of `docs/MODELS.md`, rebuild the media in a fresh workspace:

```bash
python -m data_gen.rebuild --config configs/data/omnistream_instruct.yaml --annotations <annotation folder>
```

The rebuild cuts the voices, speaks every request with its wording and voice, fits each take to its recorded length,
renders every clip and writes the rows with local paths to `${OMNISTREAM_WORKSPACE}/data/export/`. The evaluation
configs read the two benchmark files there, and `omnistream_instruct_train.jsonl` is a ready training file for
Qwen3-Omni (`data.train_file` in its SFT config). The `runs/` files are written the same way, one training file per
model version. `data_gen/README.md` lists the stages for running it on several GPUs.

## Evaluation benchmarks

| Benchmark | Download |
|---|---|
| QIVD | https://huggingface.co/datasets/Qualcomm-AI-Research/QIVD |
| EgoConv | https://huggingface.co/datasets/facebook/wearable-ai |
| OmniMMI | https://huggingface.co/datasets/bigai-nlco/OmniMMI |
| AudioMC | https://huggingface.co/datasets/ScaleAI/audiomc |
| OmniStream-Bench | rebuilt from its annotations (above), or written by the data pipeline's export step |

`eval/README.md` shows how to turn each download into the manifest the evaluation reads (stored under
`${OMNISTREAM_WORKSPACE}/benchmarks/<benchmark>/`).
