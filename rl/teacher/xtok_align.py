# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-tokenizer alignment for on-policy distillation (OPD) with a different-tokenizer teacher.

Used for the Gemma-4-E4B-it (and Nemotron) students with the Qwen3-Omni-30B-A3B-Thinking teacher.
The Qwen OPD pipeline (`rl/losses.py`) assumes the teacher scores the student's exact token ids.
With different tokenizers we instead:

1. Decode the student's answer tokens to text and record, for every student token, the character
   position where its text ends (incremental decoding; byte-fallback tokens that end inside a
   multi-byte character are merged with the token that completes the character).
2. Re-tokenize that text with the teacher tokenizer (offset mapping) and let the teacher score
   its own tokens (plus its end-of-turn token when the student stopped).
3. Cut the text only at character positions that are token boundaries for BOTH tokenizers. Each
   resulting chunk holds >= 1 student token and >= 1 teacher token, and both sides' summed
   log-probs of a chunk are log-likelihoods of the same text span given the same text prefix.
4. Give every student token in chunk k an equal share of the chunk log-ratio:
       teacher_token_logprob_i = old_logprob_i + (T_k - S_k) / n_k
   where T_k / S_k are the teacher / student summed log-probs of the chunk and n_k its number of
   student tokens. Where the tokenizations agree (n_k = m_k = 1, most word pieces) this is exactly
   the token-level OPD signal `log pi_teacher(y_t) - log pi_old(y_t)`, and in all cases the
   per-token deltas sum to the sequence-level teacher-minus-student log-likelihood (reverse-KL
   k1 estimate). The existing `losses.opd_token_advantages` then applies unchanged.

The student's stop token (Gemma `<turn|>`) is its own chunk, paired with the teacher's
`<|im_end|>`, so the teacher also rates where the student ends its answer.

Pure Python (no torch); see `rl/tests/test_xtok_align.py`.
"""

from __future__ import annotations

import bisect
from typing import Any, Sequence

REPLACEMENT_CHAR = "�"


def student_char_ends(tokenizer: Any, token_ids: Sequence[int]) -> tuple[str, list[int], list[bool]]:
    """Return the decoded text, per-token character end positions, and clean-boundary flags.

    `ends[i]` is the length of the decoded text once token `i` is emitted. A token whose prefix
    decode ends in an incomplete UTF-8 character (U+FFFD that is not in the final text) gets the
    end of the next token that completes the character and is flagged `clean[i] = False`, so no
    chunk boundary is placed inside the character.
    """

    ids = [int(token) for token in token_ids]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    raw_ends: list[int | None] = []
    for index in range(len(ids)):
        prefix = tokenizer.decode(ids[: index + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        pending = prefix.endswith(REPLACEMENT_CHAR) and not text[: len(prefix)].endswith(REPLACEMENT_CHAR)
        if pending or not text.startswith(prefix):
            raw_ends.append(None)
        else:
            raw_ends.append(len(prefix))
    ends: list[int] = [0] * len(ids)
    clean: list[bool] = [False] * len(ids)
    following = len(text)
    for index in range(len(ids) - 1, -1, -1):
        value = raw_ends[index]
        if value is None:
            ends[index] = following
        else:
            following = min(value, following)
            ends[index] = following
            clean[index] = True
    # Enforce monotone ends (a later token can never end before an earlier one).
    for index in range(1, len(ids)):
        if ends[index] < ends[index - 1]:
            ends[index - 1] = ends[index]
            clean[index - 1] = False
    return text, ends, clean


def teacher_char_ends(offsets: Sequence[Sequence[int]], text_length: int) -> tuple[list[int], list[bool]]:
    """Per-teacher-token character ends and whether a chunk cut is allowed right after each token.

    A cut after token j is allowed when the next token starts at or after token j's end (byte-level
    BPE gives every byte-piece of one character the same span, which blocks cuts inside it).
    """

    ends = [int(end) for _, end in offsets]
    cuts: list[bool] = []
    for index, (_, end) in enumerate(offsets):
        if index + 1 < len(offsets):
            cuts.append(int(offsets[index + 1][0]) >= int(end) and int(offsets[index + 1][1]) > int(end))
        else:
            cuts.append(True)
    if ends:
        ends[-1] = max(ends[-1], 0)
    for index in range(1, len(ends)):
        if ends[index] < ends[index - 1]:
            ends[index] = ends[index - 1]
    if ends and ends[-1] != text_length:
        ends[-1] = text_length
    return ends, cuts


def common_cuts(
    student_ends: Sequence[int], student_clean: Sequence[bool], teacher_ends: Sequence[int],
    teacher_cuts: Sequence[bool], text_length: int,
) -> list[int]:
    """Sorted character positions (> 0) that are clean token boundaries on both sides, plus the end."""

    left = {end for end, ok in zip(student_ends, student_clean) if ok and 0 < end < text_length}
    right = {end for end, ok in zip(teacher_ends, teacher_cuts) if ok and 0 < end < text_length}
    return sorted(left & right) + [text_length]


def chunk_index(ends: Sequence[int], cuts: Sequence[int]) -> list[int]:
    """Assign each token (by its character end) to the first chunk whose right cut is >= the end."""

    return [min(bisect.bisect_left(cuts, end), len(cuts) - 1) for end in ends]


def align_teacher_logprobs(
    *,
    student_old_logprobs: Sequence[float],
    student_ends: Sequence[int],
    student_clean: Sequence[bool],
    teacher_logprobs: Sequence[float],
    teacher_ends: Sequence[int],
    teacher_cuts: Sequence[bool],
    text_length: int,
) -> dict[str, Any]:
    """Map teacher token log-probs onto student tokens by common-boundary chunks (equal share).

    Returns per-student-token `teacher_token_logprobs` (= old + chunk delta / n_k), the chunk id of
    every student token, and per-chunk student/teacher sums.
    """

    if len(student_old_logprobs) != len(student_ends) or len(teacher_logprobs) != len(teacher_ends):
        raise ValueError("log-prob and span lengths differ")
    if not student_ends or not teacher_ends:
        raise ValueError("empty student or teacher token sequence")
    cuts = common_cuts(student_ends, student_clean, teacher_ends, teacher_cuts, text_length)
    s_chunk = chunk_index(student_ends, cuts)
    t_chunk = chunk_index(teacher_ends, cuts)
    n_chunks = len(cuts)
    s_sum = [0.0] * n_chunks
    t_sum = [0.0] * n_chunks
    s_count = [0] * n_chunks
    t_count = [0] * n_chunks
    for value, chunk in zip(student_old_logprobs, s_chunk):
        s_sum[chunk] += float(value)
        s_count[chunk] += 1
    for value, chunk in zip(teacher_logprobs, t_chunk):
        t_sum[chunk] += float(value)
        t_count[chunk] += 1
    # A chunk that ended up empty on one side (degenerate spans) is merged into its right neighbour.
    for chunk in range(n_chunks - 1):
        if s_count[chunk] == 0 or t_count[chunk] == 0:
            s_sum[chunk + 1] += s_sum[chunk]
            t_sum[chunk + 1] += t_sum[chunk]
            s_count[chunk + 1] += s_count[chunk]
            t_count[chunk + 1] += t_count[chunk]
            s_sum[chunk] = t_sum[chunk] = 0.0
            s_count[chunk] = t_count[chunk] = 0
            s_chunk = [chunk + 1 if c == chunk else c for c in s_chunk]
            t_chunk = [chunk + 1 if c == chunk else c for c in t_chunk]
    if s_count[-1] == 0 or t_count[-1] == 0:
        # Merge an empty final chunk into the last non-empty one.
        last = max(c for c in range(n_chunks - 1) if s_count[c] and t_count[c]) if n_chunks > 1 else None
        if last is None:
            raise ValueError("alignment produced no non-empty chunk")
        s_sum[last] += s_sum[-1]
        t_sum[last] += t_sum[-1]
        s_count[last] += s_count[-1]
        t_count[last] += t_count[-1]
        s_chunk = [last if c == n_chunks - 1 else c for c in s_chunk]
        t_chunk = [last if c == n_chunks - 1 else c for c in t_chunk]
        s_sum[-1] = t_sum[-1] = 0.0
        s_count[-1] = t_count[-1] = 0
    teacher_per_student = [
        float(old) + (t_sum[chunk] - s_sum[chunk]) / s_count[chunk]
        for old, chunk in zip(student_old_logprobs, s_chunk)
    ]
    used = sorted({c for c in s_chunk})
    return {
        "teacher_token_logprobs": teacher_per_student,
        "student_chunk_ids": s_chunk,
        "teacher_chunk_ids": t_chunk,
        "chunks": len(used),
        "chunk_student_logprobs": [s_sum[c] for c in used],
        "chunk_teacher_logprobs": [t_sum[c] for c in used],
        "chunk_student_tokens": [s_count[c] for c in used],
        "chunk_teacher_tokens": [t_count[c] for c in used],
        "student_seq_logprob": float(sum(student_old_logprobs)),
        "teacher_seq_logprob": float(sum(teacher_logprobs)),
    }


def single_chunk(student_old_logprobs: Sequence[float], teacher_logprobs: Sequence[float]) -> dict[str, Any]:
    """Sequence-level fallback: one chunk covering the whole answer (used when spans disagree)."""

    n = len(student_old_logprobs)
    s_total = float(sum(student_old_logprobs))
    t_total = float(sum(teacher_logprobs))
    return {
        "teacher_token_logprobs": [float(old) + (t_total - s_total) / n for old in student_old_logprobs],
        "student_chunk_ids": [0] * n,
        "teacher_chunk_ids": [0] * len(teacher_logprobs),
        "chunks": 1,
        "chunk_student_logprobs": [s_total],
        "chunk_teacher_logprobs": [t_total],
        "chunk_student_tokens": [n],
        "chunk_teacher_tokens": [len(teacher_logprobs)],
        "student_seq_logprob": s_total,
        "teacher_seq_logprob": t_total,
    }
