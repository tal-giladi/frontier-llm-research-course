"""Lab 14.5 — Score centering. Fill in the TODOs; run `pytest labs/module-14/lesson-05` to check.

Notation: p = trainer probabilities, q = sampler probabilities at one prefix, s_v = grad log p_v.
B responses, T tokens each, V vocabulary entries, k logged head tokens. Objectives are *maximised*.
Everything that comes from the sampler, and every coefficient, is a constant for autograd: use .detach().
"""

from __future__ import annotations

import torch


def drift_signal_decomposition(p: torch.Tensor, q: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(drift, signal) with respect to the logits of one softmax. p, q, R: (V,).

    drift = E_q[R] * s_bar, where s_bar = q - p for softmax logits; signal_v = q_v * (R_v - E_q[R]).
    """
    raise NotImplementedError("TODO 1: split the uncorrected update into drift and signal")


def score_centered_objective(train_logp: torch.Tensor, sampler_logp: torch.Tensor, tokens: torch.Tensor,
                             advantages: torch.Tensor) -> torch.Tensor:
    """Mean over all tokens of R * (log p_y - sum_v sg[q_v] log p_v).

    train_logp, sampler_logp: (B, T, V); tokens: (B, T); advantages: (B,), one per response.
    """
    raise NotImplementedError("TODO 2: exact score centering")


def top_k_score_centered_objective(train_logp: torch.Tensor, head_ids: torch.Tensor, head_sampler_logp: torch.Tensor,
                                   tokens: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Mean over all tokens of R * (log p_y - sum_{v in head} sg[q_v - lam * p_v] log p_v).

    head_ids, head_sampler_logp: (B, T, k), logged by the engine.
    lam = (1 - sum_head q) / (1 - sum_head p); clamp the numerator at 0 and the denominator at 1e-6.
    """
    raise NotImplementedError("TODO 3: top-k score centering")


def centered_bandit_gradient(theta: torch.Tensor, rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float,
                             sampler_logp: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    """Exact expected centered update of a one-step softmax policy pi = softmax(theta). All vectors (K,).

    R = rewards - beta * (log pi - ref_logp)
    m = sampler_prob * w, with w = 1 if cap is None else min(pi / sampler_prob, cap)
    update = sum_a m_a * (R_a - E_sampler[R]) * (e_a - pi)          (e_a: one at action a, zero elsewhere)
    """
    raise NotImplementedError("TODO 4: expected centered update on the bandit")


def tail_model_error(train_logits: torch.Tensor, sampler_logits: torch.Tensor, k: int) -> tuple[float, float]:
    """(error, head_mass) of the top-k reconstruction. Logits (..., V).

    q_hat = q on the sampler's k most likely tokens, lam * p elsewhere (lam rescales p's tail to q's tail mass).
    error = mean over positions of sum_v |q_hat_v - q_v|; head_mass = mean over positions of sum_head q.
    """
    raise NotImplementedError("TODO 5: how wrong is the modelled tail?")
