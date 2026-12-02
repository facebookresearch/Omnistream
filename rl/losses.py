# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Objectives of the two RL recipes and the token log-prob helpers their updates share.

GRPO (`grpo_objective`): every completion of a prompt group carries the group-relative reward advantage
`(r - mean_group) / std_group` (`normalize_group_advantages`; groups with fewer than two scores or zero variance
are skipped); the loss is the masked token mean of the clipped PPO surrogate plus `kl_coefficient` x the k3
estimator of the KL to the frozen SFT reference.

OPD (`opd_objective`): the student samples completions on its own prompts (unwarped old-policy token log-probs). A
frozen teacher scores the SAME student tokens (`teacher/score.py`, or `teacher/score_xtok.py` across tokenizers).
The update then maximises a clipped PPO surrogate with a per-token advantage

    A_t = clamp(log pi_teacher(y_t) - log pi_old(y_t), -advantage_clip, +advantage_clip),

i.e. the per-token reverse-KL reward of on-policy distillation (no discounting: each token is
credited only with its own teacher/student log-ratio). Tokens outside the answer mask get no
advantage and are excluded from the mean.

Design notes:
* Clipped surrogate (instead of a direct reverse-KL loss on the current policy) lets one rollout
  batch be reused for many optimizer steps while bounding the policy change, and reuses the GRPO
  numerics that are already validated on this stack.
* Advantages use the OLD (sampling) log-probs, so the reward is fixed per rollout; the importance
  ratio corrects for the policy moving during the update.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Mapping, Sequence

THINK_END = "</think>"


def selected_token_log_probs(logits: Any, token_ids: Any) -> Any:
    """Return log probabilities for an already position-aligned token-id tensor."""

    import torch

    if logits.shape[:2] != token_ids.shape:
        raise ValueError("selected logits and token IDs have different shapes")
    return torch.log_softmax(logits.float(), dim=-1).gather(
        -1, token_ids.to(dtype=torch.long).unsqueeze(-1)
    ).squeeze(-1)


@contextlib.contextmanager
def completion_logits_only(
    unwrapped_model: Any, prompt_length: int, completion_length: int
) -> Any:
    """Slice hidden states before the LM head to avoid prompt-sized vocabulary logits."""

    output_head = unwrapped_model.get_output_embeddings()
    start = prompt_length - 1
    end = start + completion_length

    def slice_hidden(_module: Any, arguments: tuple[Any, ...]) -> tuple[Any, ...]:
        if not arguments:
            raise RuntimeError("LM head received no hidden states")
        return (arguments[0][:, start:end], *arguments[1:])

    handle = output_head.register_forward_pre_hook(slice_hidden)
    try:
        yield
    finally:
        handle.remove()


def normalize_group_advantages(
    rewards: Sequence[float], epsilon: float = 1e-8
) -> list[float] | None:
    """Normalize rewards within one prompt group; return None for unusable groups."""

    if len(rewards) < 2:
        return None
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    if variance <= epsilon:
        return None
    scale = math.sqrt(variance + epsilon)
    return [(reward - mean) / scale for reward in rewards]


compute_group_advantages = normalize_group_advantages


def grpo_objective(
    new_log_probs: Any,
    old_log_probs: Any,
    reference_log_probs: Any,
    completion_mask: Any,
    advantages: Any,
    *,
    clip_epsilon: float,
    kl_coefficient: float,
) -> tuple[Any, dict[str, Any]]:
    """Compute clipped GRPO plus a non-negative reference-policy KL estimator."""

    import torch

    if completion_mask.dtype != torch.bool:
        completion_mask = completion_mask.bool()
    if not completion_mask.any():
        raise ValueError("completion mask selects no tokens")
    if advantages.ndim == 1:
        advantages = advantages[:, None]
    log_ratio = (new_log_probs - old_log_probs).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    surrogate = torch.minimum(unclipped, clipped)
    ref_delta = (reference_log_probs - new_log_probs).clamp(-20.0, 20.0)
    kl = ref_delta.exp() - ref_delta - 1.0
    selected_surrogate = surrogate.masked_select(completion_mask)
    selected_kl = kl.masked_select(completion_mask)
    policy_loss = -selected_surrogate.mean()
    kl_loss = selected_kl.mean()
    loss = policy_loss + kl_coefficient * kl_loss
    clip_fraction = (
        ((ratio - 1.0).abs() > clip_epsilon)
        .masked_select(completion_mask)
        .float()
        .mean()
    )
    return loss, {
        "policy_loss": policy_loss.detach(),
        "kl": kl_loss.detach(),
        "clip_fraction": clip_fraction.detach(),
        "ratio_mean": ratio.masked_select(completion_mask).mean().detach(),
    }


def answer_token_mask(completion_token_ids: Sequence[int], think_end_id: int | None) -> list[bool]:
    """Return a mask selecting answer tokens of a student completion.

    A non-thinking (Instruct) completion is all answer, so every token is selected. If the
    completion contains `</think>`, everything up to and including the last `</think>` token is
    reasoning and is masked out; tokens after it are the answer.
    """

    ids = [int(token) for token in completion_token_ids]
    if think_end_id is None or think_end_id not in ids:
        return [True] * len(ids)
    last = len(ids) - 1 - ids[::-1].index(int(think_end_id))
    return [index > last for index in range(len(ids))]


def opd_token_advantages(
    teacher_log_probs: Sequence[float],
    old_log_probs: Sequence[float],
    mask: Sequence[bool],
    *,
    advantage_clip: float,
) -> list[float]:
    """Per-token OPD advantages `clamp(teacher - old)`; masked-out tokens get 0."""

    if not len(teacher_log_probs) == len(old_log_probs) == len(mask):
        raise ValueError("teacher/old log-prob and mask lengths differ")
    if advantage_clip <= 0:
        raise ValueError("advantage_clip must be positive")
    advantages: list[float] = []
    for teacher, old, keep in zip(teacher_log_probs, old_log_probs, mask):
        if not keep:
            advantages.append(0.0)
            continue
        delta = float(teacher) - float(old)
        advantages.append(max(-advantage_clip, min(advantage_clip, delta)))
    return advantages


def opd_objective(
    new_log_probs: Any,
    old_log_probs: Any,
    token_advantages: Any,
    mask: Any,
    *,
    clip_epsilon: float,
    reference_log_probs: Any = None,
    kl_coefficient: float = 0.0,
) -> tuple[Any, dict[str, Any]]:
    """Token-level clipped surrogate with per-token advantages, optional KL to a reference."""

    import torch

    if mask.dtype != torch.bool:
        mask = mask.bool()
    if not mask.any():
        raise ValueError("answer mask selects no tokens")
    log_ratio = (new_log_probs - old_log_probs).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    unclipped = ratio * token_advantages
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * token_advantages
    surrogate = torch.minimum(unclipped, clipped).masked_select(mask)
    policy_loss = -surrogate.mean()
    loss = policy_loss
    kl_value = torch.zeros((), device=new_log_probs.device)
    if kl_coefficient > 0.0:
        if reference_log_probs is None:
            raise ValueError("kl_coefficient > 0 needs reference log-probs")
        ref_delta = (reference_log_probs - new_log_probs).clamp(-20.0, 20.0)
        kl_value = (ref_delta.exp() - ref_delta - 1.0).masked_select(mask).mean()
        loss = loss + kl_coefficient * kl_value
    # Reverse-KL estimate student||teacher on the sampled tokens (k1, new policy).
    clip_fraction = ((ratio - 1.0).abs() > clip_epsilon).masked_select(mask).float().mean()
    return loss, {
        "policy_loss": policy_loss.detach(),
        "kl_ref": kl_value.detach(),
        "clip_fraction": clip_fraction.detach(),
        "advantage_mean": token_advantages.masked_select(mask).mean().detach(),
    }


def tokenizer_fingerprint(tokenizer: Any) -> dict[str, Any]:
    """Return the vocab and special-token map that token-level KL relies on."""

    return {
        "vocab": dict(tokenizer.get_vocab()),
        "added": {str(token): int(index) for token, index in tokenizer.get_added_vocab().items()},
        "special": {
            key: str(value) for key, value in sorted(tokenizer.special_tokens_map.items())
        },
    }


def assert_same_tokenizer(student: Any, teacher: Any) -> dict[str, int]:
    """Raise if student and teacher tokenizers differ in vocab, added or special tokens."""

    left = tokenizer_fingerprint(student)
    right = tokenizer_fingerprint(teacher)
    for key in ("vocab", "added", "special"):
        if left[key] != right[key]:
            raise ValueError(f"student/teacher tokenizer {key} differ")
    return {"vocab_size": len(left["vocab"]), "added_tokens": len(left["added"])}


def summarize_teacher_records(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Mean per-token student/teacher log-probs and reverse KL (k1) over answer tokens."""

    tokens = 0
    student_sum = 0.0
    teacher_sum = 0.0
    for record in records:
        for old, teacher, keep in zip(
            record["old_token_logprobs"], record["teacher_token_logprobs"], record["answer_mask"]
        ):
            if keep:
                tokens += 1
                student_sum += float(old)
                teacher_sum += float(teacher)
    if not tokens:
        return {"answer_tokens": 0}
    return {
        "answer_tokens": tokens,
        "student_logprob_mean": student_sum / tokens,
        "teacher_logprob_mean": teacher_sum / tokens,
        "reverse_kl_k1_mean": (student_sum - teacher_sum) / tokens,
    }
