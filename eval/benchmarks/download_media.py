#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download an audited external benchmark media plan with file-level resume."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Download:
    """Describe one immutable Hugging Face repository file."""

    repo: str
    repo_path: str
    destination: Path
    expected_size: int
    token: str | None


def _destination_root(output_root: Path, repo: str) -> Path:
    """Map a supported dataset repository to its local directory."""
    names = {
        "facebook/wearable-ai": "wearable",
        "bigai-nlco/OmniMMI": "omnimmi",
    }
    if repo not in names:
        raise ValueError(f"no destination mapping for repository {repo!r}")
    return output_root / names[repo]


def load_plan(
    plan_json: Path,
    output_root: Path,
    wearable_token: str | None,
) -> list[Download]:
    """Load a `repo:path -> byte size` media plan."""
    raw = json.loads(plan_json.read_text(encoding="utf-8"))
    downloads: list[Download] = []
    for key, size in raw.items():
        repo, separator, repo_path = key.partition(":")
        if not separator:
            raise ValueError(f"invalid plan key {key!r}; expected REPO:PATH")
        token = wearable_token if repo == "facebook/wearable-ai" else None
        downloads.append(
            Download(
                repo=repo,
                repo_path=repo_path,
                destination=_destination_root(output_root, repo) / repo_path,
                expected_size=int(size),
                token=token,
            )
        )
    return downloads


def _request(download: Download, offset: int) -> Request:
    """Build an authenticated resolve request, optionally resuming at `offset`."""
    path = quote(download.repo_path, safe="/")
    url = f"https://huggingface.co/datasets/{download.repo}/resolve/main/{path}"
    headers = {"User-Agent": "mono-eval-downloader/1.0"}
    if download.token:
        headers["Authorization"] = f"Bearer {download.token}"
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return Request(url, headers=headers)


def download_one(download: Download, retries: int = 6) -> tuple[int, bool]:
    """Download one file atomically, resuming a partial transfer when possible."""
    destination = download.destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == download.expected_size:
        return download.expected_size, True
    partial = destination.with_name(destination.name + ".partial")
    if destination.exists():
        partial.unlink(missing_ok=True)
        destination.rename(partial)

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > download.expected_size:
                partial.unlink()
                offset = 0
            with urlopen(_request(download, offset), timeout=180) as response:
                append = offset > 0 and getattr(response, "status", 200) == 206
                with partial.open("ab" if append else "wb") as writer:
                    while chunk := response.read(8 * 1024 * 1024):
                        writer.write(chunk)
            actual_size = partial.stat().st_size
            if actual_size != download.expected_size:
                raise OSError(
                    f"size mismatch for {download.repo_path}: "
                    f"{actual_size} != {download.expected_size}"
                )
            os.replace(partial, destination)
            return download.expected_size, False
        except Exception as error:
            last_error = error
            time.sleep(min(30, 2**attempt))
    raise RuntimeError(
        f"failed {download.repo}/{download.repo_path}: {last_error}"
    ) from last_error


def run_downloads(downloads: list[Download], workers: int) -> list[str]:
    """Execute a media plan and return permanent failure messages."""
    total_size = sum(item.expected_size for item in downloads)
    existing_size = sum(
        item.expected_size
        for item in downloads
        if item.destination.exists()
        and item.destination.stat().st_size == item.expected_size
    )
    logger.info(
        "starting %d files, %.2f GiB total, %.2f GiB complete",
        len(downloads),
        total_size / 1024**3,
        existing_size / 1024**3,
    )
    started = time.time()
    completed_size = 0
    cached = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one, item): item for item in downloads}
        for completed, future in enumerate(as_completed(futures), 1):
            try:
                size, was_cached = future.result()
                completed_size += size
                cached += int(was_cached)
            except Exception as error:
                failures.append(str(error))
                logger.error("%s", error)
            if completed % 10 == 0 or completed == len(downloads):
                logger.info(
                    "progress %d/%d, %.2f GiB, %.1f min, cached=%d, failures=%d",
                    completed,
                    len(downloads),
                    completed_size / 1024**3,
                    (time.time() - started) / 60,
                    cached,
                    len(failures),
                )
    return failures


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan_json", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--wearable_token_file",
        type=Path,
        default=Path.home() / ".cache/huggingface/token",
    )
    parser.add_argument("--failures_file", type=Path)
    return parser


def main() -> None:
    """Run resumable media downloads."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_arg_parser().parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    token = (
        args.wearable_token_file.read_text(encoding="utf-8").strip()
        if args.wearable_token_file.exists()
        else None
    )
    failures = run_downloads(
        load_plan(args.plan_json, args.output_root, token), args.workers
    )
    failures_path = args.failures_file or args.output_root / "download_failures.txt"
    failures_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.write_text(
        "\n".join(failures) + ("\n" if failures else ""), encoding="utf-8"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
