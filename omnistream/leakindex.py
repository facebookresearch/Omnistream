# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LeakIndex: decontamination of training data against the evaluation benchmarks (export step; paper Appendix "Data
verification", Splits: training items that overlap the evaluation benchmarks are removed).

Fingerprints of every benchmark manifest (JSON rows):

* ids: every 36-character UUID and every media basename / stem;
* text: normalized 8-grams of every string leaf (questions, choices, references, transcripts, rubrics, context
  turns), the set of normalized benchmark QUESTIONS, and their 5-grams;
* near duplicates: a character 3-5-gram TF-IDF index (`char_wb`) over all benchmark questions (lexical
  similarity).

`check_user_text(text)` returns the reasons a training user turn must be dropped: an 8-gram shared with any benchmark
text, an exact normalized benchmark question, or 5-gram containment >= 0.6 for questions of <= 12 tokens.
`turn_reason` adds the TF-IDF gate (cosine >= 0.9 to a benchmark question) and the answer 8-gram gate;
`media_hits` / `uuid_hits` catch benchmark media basenames and UUIDs. Benchmark names follow the evaluation code:
qivd, audiomc, wearable (EgoConv), omnimmi, plus heldout / heldout_multiturn (OmniStream-Bench, built by the export).

Example:
    idx = LeakIndex.build({"qivd": "benchmarks/qivd/qivd.jsonl", "audiomc": rows})
    idx.check_user_text("what am I holding right now?")   # [] or e.g. ["exact:qivd"]
    idx.near_dup(["what color is the cup"])               # [(cosine, benchmark)]
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from omnistream.schema import SILENT

QUESTION_KEYS = {"question", "qivd_question", "question_text", "user_transcripts", "question_template"}
MEDIA_RE = re.compile(r"\.(mp4|wav|mp3|mkv|webm|jpg|png|flac)$", re.I)
UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
NEAR_DUP_THRESHOLD = 0.9   # TF-IDF cosine at or above which a user turn is a benchmark near-duplicate
CONTAINMENT_MAX_TOKENS, CONTAINMENT_MIN = 12, 0.6  # 5-gram containment gate for short questions
SPEC_FILE = "leakindex.json"  # benchmark name -> manifest, written by the export next to the collection


def norm_text(s: str) -> str:
    s = s.lower().replace("‑", "-").replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def ngrams(tokens: list[str], n: int) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _leaves(obj: Any, key: str | None = None) -> Iterator[tuple[str | None, str]]:
    """(dict key, string) for every string leaf; list items inherit the key of their list."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v, key)
    elif isinstance(obj, str):
        yield key, obj


def load_rows(path: str | Path) -> list[Any]:
    """Benchmark manifest rows: JSONL, or JSON holding a list (or a dict whose first list value is the rows)."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        return list(data)
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _char_wb(text: str, lo: int = 3, hi: int = 5) -> list[str]:
    """Character n-grams inside word boundaries, words padded with spaces (scikit-learn's `char_wb` analyzer)."""
    grams: list[str] = []
    for w in re.sub(r"\s\s+", " ", text.lower()).split():
        w = " " + w + " "
        for n in range(lo, hi + 1):
            offset = 0
            grams.append(w[offset:offset + n])
            while offset + n < len(w):
                offset += 1
                grams.append(w[offset:offset + n])
            if offset == 0:  # a short word is counted once
                break
    return grams


class _CharTfidf:
    """Dependency-free equivalent of TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)) + cosine similarity.

    Used when scikit-learn is not installed (tests, small inputs): smooth idf, raw term counts, L2-normalized rows,
    query vectors restricted to the fitted vocabulary.
    """

    def __init__(self, docs: list[str]) -> None:
        counts = [Counter(_char_wb(d)) for d in docs]
        df = Counter(g for c in counts for g in c)
        self.idf = {g: math.log((1 + len(docs)) / (1 + n)) + 1.0 for g, n in df.items()}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, c in enumerate(counts):
            for g, w in self._vector(c).items():
                self.postings[g].append((i, w))

    def _vector(self, counts: Counter) -> dict[str, float]:
        v = {g: tf * self.idf[g] for g, tf in counts.items() if g in self.idf}
        norm = math.sqrt(sum(w * w for w in v.values()))
        return {g: w / norm for g, w in v.items()} if norm else {}

    def best(self, text: str) -> tuple[float, int | None]:
        acc: dict[int, float] = defaultdict(float)
        for g, w in self._vector(Counter(_char_wb(text))).items():
            for i, dw in self.postings[g]:
                acc[i] += w * dw
        if not acc:
            return 0.0, None
        i = max(acc, key=lambda j: (acc[j], -j))
        return acc[i], i


class LeakIndex:
    """Benchmark fingerprints plus the training-text leak checks (see the module docstring)."""

    def __init__(self, threshold: float = NEAR_DUP_THRESHOLD) -> None:
        self.threshold = threshold
        self.uuids: dict[str, set[str]] = {}
        self.basenames: set[str] = set()
        self.grams8: dict[str, str] = {}
        self.questions: dict[str, str] = {}
        self.q5: dict[str, set[str]] = {}
        self.q_list: list[str] = []
        self.counts: dict[str, dict[str, int]] = {}
        self._tfidf: Any = None

    @classmethod
    def build(cls, benchmarks: dict[str, str | Path | list[Any]] | None = None,
              threshold: float | None = None) -> "LeakIndex":
        """Index every benchmark: name -> manifest path (JSONL / JSON) or rows.

        Without `benchmarks`, the benchmark list of the last export (`${OMNISTREAM_WORKSPACE}/data/export/
        leakindex.json`, written by data_gen/export.py) is used, so later steps gate against the same benchmarks.
        """
        if benchmarks is None:
            from omnistream import paths

            spec_path = paths.workspace() / "data" / "export" / SPEC_FILE
            if not spec_path.exists():
                raise FileNotFoundError(f"{spec_path} not found: run data_gen/export.py first or pass the benchmarks")
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            benchmarks, threshold = spec["benchmarks"], threshold or spec.get("near_dup_threshold")
        self = cls(threshold or NEAR_DUP_THRESHOLD)
        for bench, src in benchmarks.items():
            self.add(bench, load_rows(src) if isinstance(src, (str, Path)) else src)
        return self

    def add(self, bench: str, rows: Iterable[Any]) -> None:
        """Add one benchmark's rows (first benchmark seen wins for shared fingerprints)."""
        nq = n8 = 0
        for row in rows:
            for key, s in _leaves(row):
                for u in UUID_RE.findall(s):
                    self.uuids.setdefault(u, set()).add(bench)
                if "/" in s and MEDIA_RE.search(s):
                    b = os.path.basename(s)
                    self.basenames.add(b)
                    self.basenames.add(os.path.splitext(b)[0])
                    continue
                toks = norm_text(s).split()
                if key == "system_prompt" or len(toks) < 3:
                    continue
                for g in ngrams(toks, 8):
                    self.grams8.setdefault(g, bench)
                    n8 += 1
                if key in QUESTION_KEYS:
                    q = " ".join(toks)
                    if q not in self.questions:
                        self.questions[q] = bench
                        self.q_list.append(q)
                        nq += 1
                        for g in ngrams(toks, 5):
                            self.q5.setdefault(g, set()).add(q)
        c = self.counts.setdefault(bench, {"questions": 0, "grams8_added": 0})
        c["questions"] += nq
        c["grams8_added"] += n8
        self._tfidf = None  # refit on the next near_dup call

    def check_user_text(self, text: str) -> list[str]:
        """Reasons a training user text leaks: shared 8-gram, exact benchmark question, 5-gram containment."""
        toks = norm_text(text).split()
        reasons = []
        for g in ngrams(toks, 8):
            if g in self.grams8:
                reasons.append(f"8gram:{self.grams8[g]}")
                break
        q = " ".join(toks)
        if q in self.questions:
            reasons.append(f"exact:{self.questions[q]}")
        if 0 < len(toks) <= CONTAINMENT_MAX_TOKENS:
            mine = ngrams(toks, 5)
            if mine:
                cand: set[str] = set()
                for g in mine:
                    cand |= self.q5.get(g, set())
                for c in cand:
                    if len(mine & ngrams(c.split(), 5)) / len(mine) >= CONTAINMENT_MIN:
                        reasons.append(f"5gram_containment:{self.questions[c]}")
                        break
        return reasons

    def _fit(self) -> Any:
        if self._tfidf is None:
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
            except ImportError:
                self._tfidf = ("python", _CharTfidf(self.q_list))
            else:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
                self._tfidf = ("sklearn", vec, vec.fit_transform(self.q_list))
        return self._tfidf

    def near_dup(self, texts: list[str]) -> list[tuple[float, str | None]]:
        """Per text, (max TF-IDF cosine, benchmark) against the benchmark questions."""
        if not texts:
            return []
        if not self.q_list:
            return [(0.0, None) for _ in texts]
        fit = self._fit()
        if fit[0] == "python":
            out = []
            for t in texts:
                s, j = fit[1].best(norm_text(t))
                out.append((s, None if j is None else self.questions[self.q_list[j]]))
            return out
        _, vec, qmat = fit
        sims = vec.transform([norm_text(t) for t in texts]) @ qmat.T
        out = []
        for i in range(sims.shape[0]):
            row = sims.getrow(i)
            if row.nnz == 0:
                out.append((0.0, None))
                continue
            j = row.indices[row.data.argmax()]
            out.append((float(row.data.max()), self.questions[self.q_list[j]]))
        return out

    def turn_reason(self, user_texts: list[str], answer: str, sims: list[float]) -> str | None:
        """Why one turn leaks (None = clean): user text gates, TF-IDF near-duplicate, answer 8-gram."""
        if any(self.check_user_text(u) for u in user_texts if u):
            return "leak_question"
        if any(s >= self.threshold for s in sims):
            return "leak_question_tfidf"
        if answer and answer != SILENT and any(r.startswith("8gram") for r in self.check_user_text(answer)):
            return "leak_answer_8gram"
        return None

    def media_hits(self, paths: Iterable[str]) -> list[str]:
        """Media basenames (or stems) that are benchmark media."""
        hits = []
        for p in paths:
            b = os.path.basename(p or "")
            if b and (b in self.basenames or os.path.splitext(b)[0] in self.basenames):
                hits.append(f"basename:{b}")
        return hits

    def uuid_hits(self, texts: Iterable[str]) -> list[str]:
        """UUIDs (in ids, paths or text) that occur in a benchmark."""
        return [f"uuid:{u}" for s in texts for u in UUID_RE.findall(s or "") if u in self.uuids]

    def report(self) -> dict[str, Any]:
        return {"benchmarks": self.counts, "uuids": len(self.uuids), "basenames": len(self.basenames),
                "grams8": len(self.grams8), "questions": len(self.questions)}
