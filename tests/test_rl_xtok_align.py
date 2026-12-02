# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for `rl/teacher/xtok_align.py` (cross-tokenizer OPD alignment; CPU only)."""

from __future__ import annotations

import math
import os
import unittest

from rl.teacher.xtok_align import (
    align_teacher_logprobs,
    single_chunk,
    student_char_ends,
    teacher_char_ends,
)

# The real-tokenizer tests run only when the model weights are under ${OMNISTREAM_STORAGE}/models.
STORAGE = os.environ.get("OMNISTREAM_STORAGE", "")
GEMMA = os.path.join(STORAGE, "models", "gemma-4-E4B-it") if STORAGE else ""
QWEN = os.path.join(STORAGE, "models", "Qwen3-Omni-30B-A3B-Thinking") if STORAGE else ""


class AlignPureTest(unittest.TestCase):
    def test_identical_tokenization_is_token_level_opd(self) -> None:
        # "ab cd": student and teacher both split as "ab" | " cd".
        result = align_teacher_logprobs(
            student_old_logprobs=[-1.0, -2.0], student_ends=[2, 5], student_clean=[True, True],
            teacher_logprobs=[-0.5, -3.0], teacher_ends=[2, 5], teacher_cuts=[True, True], text_length=5,
        )
        self.assertEqual(result["chunks"], 2)
        self.assertAlmostEqual(result["teacher_token_logprobs"][0], -0.5)
        self.assertAlmostEqual(result["teacher_token_logprobs"][1], -3.0)

    def test_split_word_shares_chunk_delta_and_conserves_sum(self) -> None:
        # Student "ab" | "c" | " d"; teacher "abc" | " d": chunk 0 holds 2 student tokens.
        old = [-1.0, -1.0, -0.2]
        result = align_teacher_logprobs(
            student_old_logprobs=old, student_ends=[2, 3, 5], student_clean=[True, True, True],
            teacher_logprobs=[-4.0, -0.1], teacher_ends=[3, 5], teacher_cuts=[True, True], text_length=5,
        )
        self.assertEqual(result["student_chunk_ids"], [0, 0, 1])
        tl = result["teacher_token_logprobs"]
        self.assertAlmostEqual(tl[0] - old[0], (-4.0 - -2.0) / 2)
        self.assertAlmostEqual(tl[1] - old[1], (-4.0 - -2.0) / 2)
        self.assertAlmostEqual(sum(tl), -4.1)
        self.assertAlmostEqual(result["teacher_seq_logprob"], -4.1)

    def test_unclean_student_boundary_is_not_cut(self) -> None:
        # Token 0 ends inside a multi-byte char (not clean): no cut at its end.
        result = align_teacher_logprobs(
            student_old_logprobs=[-1.0, -1.0], student_ends=[2, 2], student_clean=[False, True],
            teacher_logprobs=[-1.5], teacher_ends=[2], teacher_cuts=[True], text_length=2,
        )
        self.assertEqual(result["chunks"], 1)
        self.assertAlmostEqual(sum(result["teacher_token_logprobs"]), -1.5)

    def test_single_chunk_fallback(self) -> None:
        result = single_chunk([-1.0, -3.0], [-2.0, -2.0, -2.0])
        self.assertAlmostEqual(sum(result["teacher_token_logprobs"]), -6.0)


@unittest.skipUnless(GEMMA and os.path.isdir(GEMMA) and os.path.isdir(QWEN), "model weights not available")
class AlignRealTokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from transformers import AutoTokenizer

        cls.student = AutoTokenizer.from_pretrained(GEMMA)
        cls.teacher = AutoTokenizer.from_pretrained(QWEN)

    def check(self, text: str) -> dict:
        ids = self.student(text, add_special_tokens=False).input_ids
        decoded, ends, clean = student_char_ends(self.student, ids)
        self.assertEqual(decoded, text)
        self.assertEqual(ends[-1], len(text))
        enc = self.teacher(decoded, add_special_tokens=False, return_offsets_mapping=True)
        self.assertEqual(self.teacher.decode(enc.input_ids), decoded)
        t_ends, t_cuts = teacher_char_ends(enc.offset_mapping, len(decoded))
        old = [-0.1 * (i + 1) for i in range(len(ids))]
        tea = [-0.2 * (j + 1) for j in range(len(enc.input_ids))]
        result = align_teacher_logprobs(
            student_old_logprobs=old, student_ends=ends, student_clean=clean,
            teacher_logprobs=tea, teacher_ends=t_ends, teacher_cuts=t_cuts, text_length=len(decoded),
        )
        self.assertTrue(math.isclose(sum(result["teacher_token_logprobs"]), sum(tea), abs_tol=1e-6))
        self.assertEqual(sum(result["chunk_student_tokens"]), len(ids))
        self.assertEqual(sum(result["chunk_teacher_tokens"]), len(enc.input_ids))
        return result

    def test_english(self) -> None:
        result = self.check("The sofa is grey, and the lamp's shade is white. It costs $12,345.")
        self.assertGreater(result["chunks"], 10)

    def test_unicode(self) -> None:
        self.check("café — naïve 😀 日本語のテキスト, ok\n\n- item 1\n- item 2")

    def test_leading_space_and_newlines(self) -> None:
        self.check(" Hello\n\nWorld  ")


if __name__ == "__main__":
    unittest.main()
