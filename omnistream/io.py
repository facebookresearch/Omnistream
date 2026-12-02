# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""JSONL helpers shared by all steps: atomic writes, sharding and resumable processing."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows atomically (temp file + rename); returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def shard(rows: list[Any], index: int, count: int) -> list[Any]:
    """Deterministic round-robin shard `index` of `count` (index is 0-based)."""
    if count <= 1:
        return rows
    return rows[index::count]


def resumable_map(rows: list[dict[str, Any]], key: str, out_path: str | Path,
                  fn: Callable[[dict[str, Any]], dict[str, Any] | None]) -> list[dict[str, Any]]:
    """Apply `fn` to rows whose `key` is not yet in `out_path`, appending results as they finish.

    Lets long LLM/TTS steps resume after interruption. Returns all results (old and new) in input order.
    """
    out_path = Path(out_path)
    done: dict[Any, dict[str, Any]] = {}
    if out_path.exists():
        for row in read_jsonl(out_path):
            done[row[key]] = row
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as handle:
        for row in rows:
            if row[key] in done:
                continue
            result = fn(row)
            if result is None:
                continue
            done[row[key]] = result
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
    return [done[r[key]] for r in rows if r[key] in done]
