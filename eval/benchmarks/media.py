#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Materialize causally visible media for external streaming benchmarks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

logger: logging.Logger = logging.getLogger(__name__)


@contextmanager
def _output_lock(output: Path) -> Iterator[None]:
    """Serialize creation of one cached media artifact across worker processes."""
    import fcntl

    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(output.name + ".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _cache_path(sample: dict[str, Any], turn: dict[str, Any], cache_dir: Path) -> Path:
    """Return a deterministic media cache path for one turn."""
    identity = {
        "cache_version": 2,
        "video_path": sample["video_path"],
        "strategy": turn.get("media_strategy"),
        "intervals": turn.get("visible_intervals"),
        "media_config": sample.get("media_config"),
        "prefix_fps": 2,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]
    stem = Path(str(sample["video_path"])).stem[:48]
    return cache_dir / str(sample.get("benchmark") or "stream") / f"{stem}_{digest}.mp4"


def _run_ffmpeg(command: list[str], output: Path) -> None:
    """Run an ffmpeg materialization command atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".partial.mp4")
    command = [part.replace("__OUTPUT__", str(temporary)) for part in command]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced no media at {temporary}")
        os.replace(temporary, output)
    except subprocess.CalledProcessError as error:
        temporary.unlink(missing_ok=True)
        tail = (error.stderr or "")[-2000:]
        raise RuntimeError(f"ffmpeg failed for {output}: {tail}") from error


def _materialize_prefix(source: Path, end_s: float, output: Path) -> Path:
    """Cut an accurate audio-video prefix ending at `end_s`."""
    if end_s <= 0:
        raise ValueError(f"prefix end must be positive, got {end_s}")
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-t",
        f"{end_s:.6f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        "fps=2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        "__OUTPUT__",
    ]
    _run_ffmpeg(command, output)
    return output


def _official_frame_indices(
    intervals: list[list[float]],
    fps: float,
    total_frames: int,
    frames_per_interval: int,
    max_frames: int,
) -> list[int]:
    """Reproduce the Wearable-AI starter kit's interval frame sampling."""
    indices: list[int] = []
    for start, end in intervals:
        start_frame = int(float(start) * fps)
        end_frame = min(int(float(end) * fps), total_frames - 1)
        if end_frame <= start_frame:
            continue
        count = min(frames_per_interval, end_frame - start_frame + 1)
        step = (end_frame - start_frame) / count
        indices.extend(int(start_frame + offset * step) for offset in range(count))
    if len(indices) > max_frames:
        stride = len(indices) / max_frames
        indices = [indices[int(offset * stride)] for offset in range(max_frames)]
    return indices


def _materialize_interval_frames(
    source: Path,
    intervals: list[list[float]],
    output: Path,
    frames_per_interval: int,
    max_frames: int,
    encoded_fps: float,
) -> Path:
    """Encode exactly the official accumulated Wearable-AI frame sequence."""
    try:
        import decord
    except ImportError as error:
        raise RuntimeError(
            "decord is required for Wearable-AI frame sampling"
        ) from error

    reader = decord.VideoReader(str(source), num_threads=1)
    fps = float(reader.get_avg_fps())
    indices = _official_frame_indices(
        intervals,
        fps,
        len(reader),
        frames_per_interval,
        max_frames,
    )
    if not indices:
        raise ValueError(f"no frames selected from {source} for {intervals}")
    frames = reader.get_batch(indices).asnumpy()
    height, width = int(frames.shape[1]), int(frames.shape[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".partial.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        f"{encoded_fps:g}",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    _, stderr = process.communicate(frames.tobytes())
    if process.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg frame encoding failed for {output}: "
            f"{stderr.decode(errors='replace')[-2000:]}"
        )
    os.replace(temporary, output)
    return output


def resolve_turn_video(
    sample: dict[str, Any],
    turn: dict[str, Any],
    cache_dir: Path | None,
) -> str:
    """Return a local video containing only media visible at the current turn."""
    prepared = turn.get("prepared_video")
    if prepared and Path(str(prepared)).exists():
        return str(Path(str(prepared)).resolve())

    source = Path(str(turn.get("video_path") or sample.get("video_path") or ""))
    if not source.exists():
        raise FileNotFoundError(source)
    strategy = str(turn.get("media_strategy") or "full")
    if strategy == "full":
        return str(source.resolve())
    if cache_dir is None:
        raise ValueError(
            f"turn {turn.get('turn_id')} requires causal media materialization; "
            "pass --media_cache"
        )

    output = _cache_path(sample, turn, cache_dir)
    if output.exists() and output.stat().st_size > 0:
        return str(output)
    with _output_lock(output):
        if output.exists() and output.stat().st_size > 0:
            return str(output)
        intervals = [
            list(map(float, item)) for item in turn.get("visible_intervals") or []
        ]
        if strategy == "prefix":
            if len(intervals) != 1 or intervals[0][0] != 0.0:
                raise ValueError(
                    f"prefix media requires one [0, end] interval, got {intervals}"
                )
            return str(_materialize_prefix(source, intervals[0][1], output))
        if strategy == "sample_intervals":
            config = sample.get("media_config") or {}
            return str(
                _materialize_interval_frames(
                    source,
                    intervals,
                    output,
                    frames_per_interval=int(config.get("frames_per_interval", 4)),
                    max_frames=int(config.get("max_frames", 32)),
                    encoded_fps=float(config.get("encoded_fps", 2)),
                )
            )
    raise ValueError(f"unknown media strategy {strategy!r}")
