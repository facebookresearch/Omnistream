# Training patches

Two small changes to the upstream training libraries and one start-up hook. Install the pinned packages into a
dedicated site directory and apply the diffs there:

```bash
pip install --target "${OMNISTREAM_SWIFT_SITE}" ms-swift==4.3.2 deepspeed==0.19.2
cd "${OMNISTREAM_SWIFT_SITE}"
patch -p1 < "${OMNISTREAM_REPO}/patches/ms-swift-4.3.2-tuner.patch"
patch -p1 < "${OMNISTREAM_REPO}/patches/deepspeed-0.19.2-partition_parameters.patch"
```

The training workers put `${OMNISTREAM_REPO}/patches/pth` and `${OMNISTREAM_SWIFT_SITE}` on `PYTHONPATH`.

| File | What it changes |
|---|---|
| `ms-swift-4.3.2-tuner.patch` | `swift/pipelines/train/tuner.py`: a single `target_modules` entry starting with `^` is passed to PEFT as a regex (swift's own expansion drops the MoE expert MLPs of Qwen3-Omni-30B-A3B); optional `SWIFT_INIT_LORA_STATE=<dir>` initializes a fresh LoRA from an existing adapter with the same rank and targets. |
| `deepspeed-0.19.2-partition_parameters.patch` | `deepspeed/runtime/zero/partition_parameters.py`: ZeRO-3 all-gather allocates each output buffer with its own parameter's dtype instead of the first parameter's, which fails for coalesced groups with mixed dtypes. |
| `pth/sitecustomize.py` | Imported automatically at interpreter start-up (it is on `PYTHONPATH`): the Gemma-4 video loading patches used during training. |

The two patches change ms-swift and DeepSpeed, which are licensed under Apache-2.0; the patched files stay under that license.
