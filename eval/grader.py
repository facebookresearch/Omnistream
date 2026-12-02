# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LLM graders of the evaluation: three graders, each served by gpt-oss-20b behind an OpenAI-compatible endpoint.

Grader A, the answer grader (QIVD, OmniStream-Bench single-turn; used through `eval.harness.Judge` by
`eval.scoring.single_turn`). `grade_answer({question, ref, pred})` returns `(correct, rule)`:

  1. The question is always passed to the grader.
  2. Deterministic decline rule: a silent / declining prediction is correct only when the reference also
     declines (never sent to the LLM).
  3. Deterministic polarity rule for yes/no references: an opposite verdict is wrong; a matching verdict
     is correct unless the LLM finds that the extra detail CONTRADICTS the reference (`CONTRADICT_SYSTEM`).
  4. Otherwise the LLM decides correctness (`JUDGE_SYSTEM`); the prompt states that added grounded detail
     is correct, not a mismatch.

  Predictions in the repeat-then-answer format ("HEARD: ..." / "ANSWER: ...") are graded on the text after
  "ANSWER:". `JUDGE_URL` / `JUDGE_MODEL` are set by `eval.scoring.single_turn` to the scoring job's server
  (temperature 0, 512 output tokens).

Grader B (EgoConv, OmniMMI; `eval.scoring.streaming_judge`) follows the QIVD benchmark's answer-correctness
prompt: gpt-oss at reasoning effort high judges factual consistency and ends with a `{'score': 0|1}`
dictionary. `grade_one(record)` returns `(score or None, output)`.

  * `_JUDGE_PROMPT` is the QIVD grader prompt (question category and short reference answer included).
  * `_INDOMAIN_PROMPT` is the variant for the streaming benchmarks, whose items have neither a category nor
    a short answer and where staying silent can be the correct behaviour (see the comment above it). Its
    sha256 is pinned by `eval.scoring.streaming_summary`.
  * Decoding: temperature 0.0, top_p 1.0, one sample, reasoning effort high (`_DEFAULT_GRADER_ARGS`);
    `URL` / `MODEL` / `MAX_TOKENS` are set by the scorer (`eval/serve_grader.sh stream` serves the model).

The semantic grader (OmniStream-Bench multi-turn; `eval.scoring.multi_turn`):
`SemanticJudge(endpoint).score(question, reference, prediction)` asks for a correctness verdict with
`SEMANTIC_SYSTEM` at temperature 0 and reasoning effort low.

`python -m eval.grader records.jsonl` grades a JSONL file of {question, ref, pred} records with Grader A and
prints the accuracy.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

try:  # Grader B posts with requests; Grader A and the semantic grader only need the standard library.
    import requests
except ImportError:
    requests = None

logger: logging.Logger = logging.getLogger(__name__)


# =========================================================================================================
# Grader A: answer grader (QIVD, OmniStream-Bench single-turn)
# =========================================================================================================

JUDGE_URL = "http://127.0.0.1:8901/v1/chat/completions"
JUDGE_MODEL = "judge"

JUDGE_SYSTEM = (
    "You grade a first-person AI assistant's ANSWER to a spoken question asked over an egocentric "
    "video, against a REFERENCE answer.\n"
    "Mark CORRECT when the prediction conveys the same essential answer as the reference — the same "
    "object / action / place / sound / count / state, or the same yes-no verdict. Wording may differ "
    "completely.\n"
    "IMPORTANT: extra grounded detail is CORRECT, not a mismatch. The reference is often terse "
    "(e.g. \"No, you haven't done that yet.\") while a good prediction is specific "
    "(e.g. \"No, you have not pressed the reset button yet.\"). Both express the same answer -> CORRECT. "
    "Naming the concrete object the question is about is elaboration, NOT a different object.\n"
    "Mark INCORRECT only when the prediction contradicts the reference (opposite yes/no verdict, a "
    "genuinely different object/action/place, a different count), or is empty / refuses / answers a "
    "different question.\n"
    'Return ONLY JSON: {"correct": true|false}.'
)

_ANSWER_MARK = re.compile(r"answer\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_YES = re.compile(r"^\s*(yes|yeah|yep|yup|correct|that's right|right)\b", re.I)
_NO = re.compile(r"^\s*(no|nope|not yet|negative)\b", re.I)


def answer_of(pred):
    """Strip the HEARD line: grade only what follows 'ANSWER:'."""
    m = _ANSWER_MARK.search(pred or "")
    return (m.group(1).strip() if m else (pred or "").strip())


def is_decline(s):
    s = (s or "").strip().lower().strip("<> ")
    return s == "" or "no need to respon" in s or s == "(none)" or s.startswith("__err__")


def polarity(s):
    """yes / no / None for a yes-no style answer."""
    s = (s or "").strip()
    if _NO.match(s):
        return "no"
    if _YES.match(s):
        return "yes"
    return None


def llm_verdict(question, ref, pred, timeout=120, url=None):
    user = f'QUESTION: "{question}"\nREFERENCE: "{ref}"\nPREDICTION: "{pred}"\n\nReturn ONLY the JSON verdict.'
    body = json.dumps({
        "model": JUDGE_MODEL, "temperature": 0, "max_tokens": 512,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(url or JUDGE_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        txt = r["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        return bool(json.loads(m.group(0)).get("correct")) if m else None
    except Exception:
        return None


CONTRADICT_SYSTEM = (
    "The REFERENCE and the PREDICTION both answer the same yes/no question and both give the SAME "
    "yes/no verdict. Your only job: decide whether the PREDICTION's extra detail CONTRADICTS the "
    "reference.\n"
    "Answer contradicts=false when the detail merely elaborates, names the specific object the "
    "question asks about, describes the current scene, or adds information the reference omits. A "
    "terse reference like \"No, you haven't done that yet.\" is CONSISTENT with any specific "
    "restatement of the same negative fact.\n"
    "Answer contradicts=true ONLY when the prediction asserts something incompatible with the "
    "reference — a different object/action actually being described as the answer, or a claim the "
    "reference rules out.\n"
    "Describing what IS happening instead, in order to justify a 'No', is NOT a contradiction.\n\n"
    "Examples:\n"
    'REF "No, you haven\'t done that yet." / PRED "No, the GoPro is currently on, and you are '
    'viewing the language settings." -> {"contradicts": false}  (justifies the same No)\n'
    'REF "No, you haven\'t done that yet." / PRED "No, the egg is still in the cup. You are '
    'currently adding lettuce to the muffin." -> {"contradicts": false}  (describes current state)\n'
    'REF "Yes, you put the macaroni box back a few seconds ago." / PRED "Yes, the packet of tom yum '
    'is still in my hands." -> {"contradicts": true}  (different object, incompatible claim)\n'
    'Return ONLY JSON: {"contradicts": true|false}.'
)


def llm_contradicts(question, ref, pred, timeout=120, url=None):
    """Narrow check used when reference and prediction already share a yes/no verdict."""
    user = f'QUESTION: "{question}"\nREFERENCE: "{ref}"\nPREDICTION: "{pred}"\n\nReturn ONLY the JSON verdict.'
    body = json.dumps({
        "model": JUDGE_MODEL, "temperature": 0, "max_tokens": 512,
        "messages": [{"role": "system", "content": CONTRADICT_SYSTEM},
                     {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(url or JUDGE_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        txt = r["choices"][0]["message"]["content"] or ""
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        return bool(json.loads(m.group(0)).get("contradicts")) if m else None
    except Exception:
        return None


def grade_answer(rec, url=None):
    """rec: {question, ref, pred}. Returns (correct: bool, rule: str)."""
    ans = answer_of(rec.get("pred"))
    ref = (rec.get("ref") or "").strip()
    q = (rec.get("question") or "").strip()

    ad, rd = is_decline(ans), is_decline(ref)
    if ad or rd:
        return (ad and rd), "decline"

    pa, pr = polarity(ans), polarity(ref)
    if pa and pr:
        if pa != pr:
            # Opposite yes/no verdict is unambiguously wrong -- no LLM needed.
            return False, "polarity-mismatch"
        # Matching polarity is not sufficient (elaboration can contradict: ref "Yes, you put
        # the macaroni box back" vs pred "Yes, the tom yum is still in my hands"), but asking
        # the LLM "is this correct?" makes it over-reject verbose-but-right answers. Ask the
        # strictly narrower question instead: does the detail CONTRADICT?
        v = llm_contradicts(q, ref, ans, url=url)
        if v is None:
            return True, "polarity-match"  # verdict agrees, judge unavailable -> accept
        return (not v), "polarity+contradiction"

    v = llm_verdict(q, ref, ans, url=url)
    if v is None:
        return False, "judge-error"
    return v, "llm"


def grade_answers(records, workers=16, urls=None):
    """Grade records, round-robining LLM calls across `urls` (judge replicas) for throughput."""
    urls = urls or [JUDGE_URL]
    jobs = [(r, urls[i % len(urls)]) for i, r in enumerate(records)]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda t: grade_answer(t[0], t[1]), jobs))


# =========================================================================================================
# Grader B: QIVD grader prompt and its streaming variant (EgoConv, OmniMMI)
# =========================================================================================================

# --- grader decoding settings --------------------------------------------------------------------

_DEFAULT_GRADER_ARGS = {
    "model_name": "gpt-oss",
    "mods": ("reasoning-high",),
    "temperature": 0.0,
    "top_p": 1.0,
    "k": 1,
}

# --- QIVD grader prompt ----------------------------------------------------------------------------

_JUDGE_PROMPT = (
    "You are an intelligent chatbot that is an unmatched world expert at "
    "evaluating the factual accuracy of generative outputs for video-based "
    "question-answer pairs. You are tasked with evaluating the correctness "
    "of a predicted answer by comparing it to a reference answer. The "
    "answers are to the same question. You perfectly compare the predicted "
    "answer to the reference answer and determine if they are factually "
    "consistent. As needed, you expertly consider the short version of the "
    "reference answer which contains only the relevant details, and the "
    "question category.\n\n"
    "You are a perfectionist at adhering to these criteria for correctness. "
    "Follow these steps:\n"
    "- You are given the Question, the Category, the Reference Answer "
    "(short), the Reference Answer, and the Predicted Answer.\n"
    "- Read the Question: Carefully read and understand the question "
    "provided.\n"
    "- Read the Category: Take note of the category of the question to "
    "understand the context.\n"
    "- Read the Reference Answer (short): Carefully read and understand the "
    "reference short answer that contains the key point.\n"
    "    - If the short answer is 'NA', IGNORE the short answer.\n"
    "- Read the Reference Answer: Carefully read and understand the "
    "reference answer provided.\n"
    "- Read the Predicted Answer: Carefully read and understand the "
    "predicted answer that needs to be evaluated.\n"
    "- Compare the Statements: Compare the predicted answer to the "
    "reference answer, focusing on the accuracy of the information and the "
    "presence of key details. Pay VERY CLOSE attention to the following "
    "notes:\n"
    "    - Ensure the predicted answer directly addresses the question and "
    "aligns with the reference answer's key information.\n"
    "    - Verify that the predicted answer does not contradict the "
    "reference answer.\n"
    "    - Check for logical consistency between the question and the "
    "predicted answer.\n"
    "    - The reference answer or the predicted answer may include extra "
    "details that are not requested in the question. Only consider the "
    "answer details relevant to the question.\n"
    "    - The predicted answer MUST be factually accurate and consistent "
    "with the reference answer.\n"
    "    - Consider synonyms or paraphrases as valid matches.\n"
    "    - If the predicted answer is a refusal to answer, treat it as "
    "INCORRECT.\n"
    "- Provide a Judgment: Based on your comparison make a decision if the "
    "predicted answer is CORRECT or INCORRECT.\n\n"
    "Please evaluate the following video-based question-answer pair:\n"
    "Question: {question}\n"
    "Question category: {category}\n"
    "Reference Answer: {ground_truth}\n"
    "Reference Answer (short): {short_answer}\n"
    "Predicted Answer: {final_response}\n\n"
    "Output format (STRICT):\n"
    "- First, write a single short line of reasoning prefixed with "
    "'REASONING:' that briefly justifies your decision.\n"
    "- Then, on a new and final line, output a Python dictionary literal "
    "with a single key 'score' whose value is an INTEGER (0 for INCORRECT, "
    "1 for CORRECT).\n"
    "- The final line MUST be a valid Python dict, e.g. {{'score': 1}} or "
    "{{'score': 0}}. Do not return invalid dictionaries.\n"
    "- Example output:\n"
    "REASONING: The predicted answer matches the key fact in the reference.\n"
    "{{'score': 1}}"
)

# --- streaming variant ---------------------------------------------------------------------------

# The streaming benchmarks have neither a question category nor a short reference answer, so the two
# corresponding lines are removed from the prompt rather than filled with "NA" -- feeding the grader
# placeholder fields it is explicitly told to reason over invites it to invent a justification for them.
# Two other clauses change because the task is not the same task as QIVD:
#
#   * QIVD is always-answer, so its prompt hard-codes "a refusal to answer is INCORRECT". In a streaming
#     assistant benchmark a large part of the label space IS silence ("<no need to response>"), and
#     answering there is the error. That clause is therefore replaced with a symmetric rule keyed on what
#     the reference does.
#   * Predictions can carry a "HEARD: <transcript>" / "ANSWER: <answer>" scaffold that the QIVD prompt
#     knows nothing about, so the grader is told to score the ANSWER only.
#
# Everything else -- the persona, the comparison criteria, the strict output contract -- is the QIVD
# wording verbatim, so the two rulers stay as close as the task difference allows.

_INDOMAIN_PROMPT = (
    "You are an intelligent chatbot that is an unmatched world expert at "
    "evaluating the factual accuracy of generative outputs for video-based "
    "question-answer pairs. You are tasked with evaluating the correctness "
    "of a predicted answer by comparing it to a reference answer. The "
    "answers are to the same question. You perfectly compare the predicted "
    "answer to the reference answer and determine if they are factually "
    "consistent.\n\n"
    "This is a streaming assistant benchmark: the assistant watches a video "
    "and must speak only when it should. Staying silent is a real and often "
    "correct behaviour, and the reference answer tells you which is "
    "expected.\n\n"
    "You are a perfectionist at adhering to these criteria for correctness. "
    "Follow these steps:\n"
    "- You are given the Question, the Reference Answer, and the Predicted "
    "Answer.\n"
    "- Read the Question: Carefully read and understand the question "
    "provided.\n"
    "- Read the Reference Answer: Carefully read and understand the "
    "reference answer provided.\n"
    "- Read the Predicted Answer: Carefully read and understand the "
    "predicted answer that needs to be evaluated.\n"
    "    - The predicted answer may be wrapped in a scaffold of the form "
    "'HEARD: <transcript>' followed by 'ANSWER: <answer>'. Judge ONLY the "
    "text after ANSWER:. The HEARD line is the assistant echoing what it "
    "heard and is not part of the answer.\n"
    "- Compare the Statements: Compare the predicted answer to the "
    "reference answer, focusing on the accuracy of the information and the "
    "presence of key details. Pay VERY CLOSE attention to the following "
    "notes:\n"
    "    - Ensure the predicted answer directly addresses the question and "
    "aligns with the reference answer's key information.\n"
    "    - Verify that the predicted answer does not contradict the "
    "reference answer.\n"
    "    - Check for logical consistency between the question and the "
    "predicted answer.\n"
    "    - The reference answer or the predicted answer may include extra "
    "details that are not requested in the question. Only consider the "
    "answer details relevant to the question.\n"
    "    - The predicted answer MUST be factually accurate and consistent "
    "with the reference answer.\n"
    "    - Consider synonyms or paraphrases as valid matches.\n"
    "    - Silence is judged symmetrically against the reference. If the "
    "reference declines to speak (for example '<no need to response>', or "
    "any statement that no response is warranted), then a predicted answer "
    "that also declines to speak is CORRECT, and a predicted answer that "
    "volunteers content is INCORRECT. If the reference does give a "
    "substantive answer, then a predicted answer that declines to speak is "
    "INCORRECT.\n"
    "- Provide a Judgment: Based on your comparison make a decision if the "
    "predicted answer is CORRECT or INCORRECT.\n\n"
    "Please evaluate the following video-based question-answer pair:\n"
    "Question: {question}\n"
    "Reference Answer: {ground_truth}\n"
    "Predicted Answer: {final_response}\n\n"
    "Output format (STRICT):\n"
    "- First, write a single short line of reasoning prefixed with "
    "'REASONING:' that briefly justifies your decision.\n"
    "- Then, on a new and final line, output a Python dictionary literal "
    "with a single key 'score' whose value is an INTEGER (0 for INCORRECT, "
    "1 for CORRECT).\n"
    "- The final line MUST be a valid Python dict, e.g. {{'score': 1}} or "
    "{{'score': 0}}. Do not return invalid dictionaries.\n"
    "- Example output:\n"
    "REASONING: The predicted answer matches the key fact in the reference.\n"
    "{{'score': 1}}"
)

# --- Grader B endpoint (set by eval.scoring.streaming_judge) ---------------------------------------

URL = os.environ.get("GPTOSS_URL", "http://127.0.0.1:8911/v1/chat/completions")
MODEL = os.environ.get("GPTOSS_MODEL", "gptoss")
MAX_TOKENS = int(os.environ.get("GPTOSS_MAX_TOKENS", "4096"))
LOCAL_NOTE = "gpt-oss-20b served locally by vLLM"

_DICT_RE = re.compile(r"\{[^{}]*['\"]score['\"]\s*:\s*([01])[^{}]*\}")


def parse_score(text):
    """Recover the trailing `{'score': 0|1}`; returns None when the model did not emit one."""
    if not text:
        return None
    for line in reversed([l.strip() for l in text.strip().splitlines() if l.strip()]):
        try:
            v = ast.literal_eval(line)
            if isinstance(v, dict) and "score" in v:
                return int(v["score"])
        except Exception:
            pass
    m = None
    for m in _DICT_RE.finditer(text):
        pass
    return int(m.group(1)) if m else None


def grade_one(rec, retries=3):
    if rec.get("bench") == "indomain":
        prompt = _INDOMAIN_PROMPT.format(
            question=rec["question"],
            ground_truth=rec["ground_truth"],
            final_response=rec["final_response"],
        )
    else:
        prompt = _JUDGE_PROMPT.format(
            question=rec["question"],
            category=rec["category"],
            ground_truth=rec["ground_truth"],
            short_answer=rec["short_answer"],
            final_response=rec["final_response"],
        )
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": _DEFAULT_GRADER_ARGS["temperature"],
        "top_p": _DEFAULT_GRADER_ARGS["top_p"],
        "n": _DEFAULT_GRADER_ARGS["k"],
        # Harmony emits the chain of thought inline ahead of the verdict, so the budget has to
        # cover both or the trailing score dict is cut off and the row is lost.
        "max_tokens": MAX_TOKENS,
        # "reasoning-high" from the grader settings. This must be a top-level field: under
        # chat_template_kwargs the server accepts and ignores it.
        "reasoning_effort": "high",
    }
    text = ""
    for attempt in range(retries):
        try:
            r = requests.post(URL, json=body, timeout=600)
            r.raise_for_status()
            ch = r.json()["choices"][0]
            text = (ch["message"].get("content") or "").strip()
            if not text:                      # separate channel, when a reasoning parser is loaded
                text = (ch["message"].get("reasoning_content") or "").strip()
            s = parse_score(text)
            if s is not None:
                return s, text
            if ch.get("finish_reason") == "length":
                text = "TRUNCATED: " + text
        except Exception as e:
            if attempt == retries - 1:
                return None, f"ERROR: {e}"
    return None, text or "ERROR: unparseable"


def grade_all(recs, workers=64):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(grade_one, recs))


# =========================================================================================================
# Semantic grader (OmniStream-Bench multi-turn)
# =========================================================================================================

SEMANTIC_SYSTEM = """\
You grade a first-person AI assistant's answer against a reference answer for a question asked over an
egocentric audio-video stream. Decide whether the prediction conveys the same essential answer as the
reference, even if worded differently. Mark incorrect if it contradicts the reference, answers a
different question, is empty, refuses, or hallucinates facts unsupported by the reference. Return ONLY
JSON: {"correct": true|false, "reason": "<short>"}."""


def _make_client(base_url: str) -> Any | None:
    """Build an OpenAI-compatible client, returning None when dependencies are unavailable."""
    try:
        import httpx
        from openai import OpenAI
    except ImportError as err:
        logger.warning("openai/httpx unavailable (%s); judge disabled", err)
        return None
    http_client = httpx.Client(trust_env=False, timeout=120.0)
    return OpenAI(base_url=base_url, api_key="EMPTY", http_client=http_client)


def _parse_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a judge response."""
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


class SemanticJudge:
    """Score predictions with an OpenAI-compatible semantic judge."""

    def __init__(self, endpoint: dict[str, Any] | None) -> None:
        self.endpoint = endpoint or {}
        self.client = None
        self.enabled = False
        if self.endpoint:
            self.client = _make_client(str(self.endpoint.get("base_url") or ""))
            self.enabled = self.client is not None and self._probe()
        logger.info(
            "semantic judge enabled=%s endpoint=%s",
            self.enabled,
            self.endpoint.get("base_url"),
        )

    def _probe(self) -> bool:
        """Return True when the configured judge endpoint accepts a tiny request."""
        try:
            self.client.chat.completions.create(
                model=self.endpoint["model"],
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0.0,
            )
            return True
        except Exception as err:
            logger.warning("judge probe failed (%s); disabling LLM judge", err)
            return False

    def score(self, question: str, reference: str, prediction: str) -> bool | None:
        """Return an LLM correctness verdict, or None on unavailable/transient failure."""
        if not self.enabled:
            return None
        user = (
            f'QUESTION: "{question}"\n'
            f'REFERENCE: "{reference}"\n'
            f'PREDICTION: "{prediction}"\n\n'
            "Return ONLY the JSON verdict."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.endpoint["model"],
                temperature=0.0,
                max_tokens=2048,
                messages=[
                    {"role": "system", "content": SEMANTIC_SYSTEM},
                    {"role": "user", "content": user},
                ],
                extra_body={"reasoning_effort": "low"},
            )
            message = response.choices[0].message
            text = (
                message.content
                or getattr(message, "reasoning_content", None)
                or ""
            )
        except Exception as err:
            logger.warning("judge call failed (%s)", err)
            return None
        parsed = _parse_json(text)
        if parsed is None or "correct" not in parsed:
            logger.warning("judge response was not parseable JSON: %s", text[:200])
            return None
        return bool(parsed["correct"])


if __name__ == "__main__":
    recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    out = grade_answers(recs)
    for r, (c, rule) in zip(recs, out):
        r["correct_fair"] = c
        r["rule"] = rule
    n = len(recs)
    print(json.dumps({"n": n, "acc": round(sum(1 for _, (c, _) in zip(recs, out) if c) / max(1, n), 4)}))
