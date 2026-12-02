# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Auto-imported by every python process that has this dir on PYTHONPATH (incl. torch.distributed.run
workers). Patches qwen_omni_utils frame-sampling constants from env so the fps/frame budget actually
reaches the data-loading workers (swift re-execs sft.py via torchrun, bypassing any parent-only patch).
"""
import os


def _patch(mod):
    try:
        import importlib
        vp = importlib.import_module(mod)
    except Exception:
        return None
    if os.environ.get("FPS"):
        vp.FPS = float(os.environ["FPS"])
    if os.environ.get("FPS_MAX_FRAMES"):
        vp.FPS_MAX_FRAMES = int(os.environ["FPS_MAX_FRAMES"])
    if os.environ.get("FPS_MIN_FRAMES"):
        vp.FPS_MIN_FRAMES = int(os.environ["FPS_MIN_FRAMES"])
    # cap per-frame resolution to match the eval (VIDEO_MAX_PIXELS). fetch_video derives its
    # per-frame max from VIDEO_MAX_TOKEN_NUM * (patch*merge)^2 = VIDEO_MAX_TOKEN_NUM * 784.
    if os.environ.get("VIDEO_MAX_PIXELS") and hasattr(vp, "VIDEO_MAX_TOKEN_NUM"):
        vp.VIDEO_MAX_TOKEN_NUM = max(1, int(os.environ["VIDEO_MAX_PIXELS"]) // (28 * 28))
    return vp


_done = []
for _m in ("qwen_omni_utils.v2_5.vision_process",
           "qwen_omni_utils.v3.vision_process",
           "qwen_vl_utils.vision_process"):
    _vp = _patch(_m)
    if _vp is not None:
        _done.append(f"{_m}(FPS={getattr(_vp,'FPS','?')},MAX={getattr(_vp,'FPS_MAX_FRAMES','?')})")
if _done and os.environ.get("RANK", "0") in ("0", ""):
    print("[sitecustomize] qwen fps patch:", _done, flush=True)


# --- Gemma-4 video loading -------------------------------------------------------------------
# torchvision dropped io.read_video, and Gemma does not go through qwen_omni_utils -- it uses
# transformers own BaseVideoProcessor, which ignores FORCE_QWENVL_VIDEO_READER and falls straight
# into the removed function, so every gemma4 row raises in the data loader without this patch.
# Same patch the eval harness applies in _ensure_decord_video_backend.
def _patch_decord_video_backend():
    try:
        import transformers.video_processing_utils as _vpu
        from transformers.video_utils import load_video as _load_video
    except Exception:
        return False
    if getattr(_vpu.BaseVideoProcessor, "_decord_patched", False):
        return True

    def _fetch(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(zip(*[self.fetch_videos(x, sample_indices_fn=sample_indices_fn)
                              for x in video_url_or_urls]))
        return _load_video(video_url_or_urls, backend="decord", sample_indices_fn=sample_indices_fn)

    _vpu.BaseVideoProcessor.fetch_videos = _fetch
    _vpu.BaseVideoProcessor._decord_patched = True
    return True


if _patch_decord_video_backend() and os.environ.get("RANK", "0") in ("0", ""):
    print("[sitecustomize] decord video backend patch applied", flush=True)


# --- Gemma-4 frame budget ---------------------------------------------------------------------
# num_frames is a hard REQUEST, not a cap: transformers raises
#   Video can't be sampled. num_frames=N exceeds total_num_frames=M
# whenever a clip holds fewer frames than the request. Interleaved training chunks go as low as 15
# frames while the processor asks for 32, so the request is clamped to the clip length.
# sample_frames is (self, metadata, num_frames=None, fps=None, **kw) and is handed around as a
# bound sample_indices_fn called with keywords only; the wrapper keeps that signature.
def _patch_frame_clamp():
    try:
        import transformers.video_processing_utils as _vpu
    except Exception:
        return False
    if getattr(_vpu.BaseVideoProcessor, "_clamp_patched", False):
        return True
    _orig = _vpu.BaseVideoProcessor.sample_frames

    def _sample(self, metadata, num_frames=None, fps=None, **kw):
        want = num_frames if num_frames is not None else getattr(self, "num_frames", None)
        total = getattr(metadata, "total_num_frames", None)
        if isinstance(total, int) and isinstance(want, int) and want > total:
            num_frames, fps = total, None      # fps and num_frames are mutually exclusive
        return _orig(self, metadata, num_frames=num_frames, fps=fps, **kw)

    _vpu.BaseVideoProcessor.sample_frames = _sample
    _vpu.BaseVideoProcessor._clamp_patched = True
    return True


if _patch_frame_clamp() and os.environ.get("RANK", "0") in ("0", ""):
    print("[sitecustomize] frame-clamp patch applied", flush=True)
