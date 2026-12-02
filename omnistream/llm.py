# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""OpenAI-compatible chat client used for every LLM call in the pipeline (vLLM servers or hosted APIs).

Endpoints are named in the config, e.g.

    llm:
      generator: {base_url: http://localhost:8001/v1, model: openai/gpt-oss-20b}
      verifier:  {base_url: http://localhost:8002/v1, model: Qwen/Qwen3-30B-A3B-Instruct-2507}

and resolved with `client(cfg["llm"]["generator"])`.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable



class Client:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout_s: float = 600,
                 max_retries: int = 5, **defaults: Any) -> None:
        self.model = model
        self.max_retries = max_retries
        self.defaults = defaults
        from openai import OpenAI  # imported lazily so tests run without the package

        self._client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                              timeout=timeout_s)

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Return the assistant text; retries with exponential backoff on transport errors."""
        params = {**self.defaults, **kwargs}
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(model=self.model, messages=messages, **params)
                return resp.choices[0].message.content or ""
            except Exception:  # noqa: BLE001 - transport errors are retried
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt))
        return ""

    def chat_json(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Chat and parse the first JSON object/array in the reply (None when there is none)."""
        return extract_json(self.chat(messages, **kwargs))


def client(spec: dict[str, Any]) -> Client:
    spec = dict(spec)
    return Client(spec.pop("base_url"), spec.pop("model"), **spec)


def extract_json(text: str) -> Any:
    """Parse the first JSON value in `text`, tolerating code fences and reasoning preambles."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    return None


def parallel_map(fn: Callable[[Any], Any], items: Iterable[Any], workers: int = 16) -> list[Any]:
    """Run `fn` over items with a thread pool (LLM calls are I/O bound); keeps input order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))
