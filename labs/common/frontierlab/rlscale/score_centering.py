"""Score centering: removing the drift term of the off-policy policy gradient (lesson 14.5).

With trainer next-token probabilities ``p``, sampler probabilities ``q`` and scores ``s_v = grad log p_v``,
the uncorrected policy-gradient update splits at every prefix into

    E_q[R s_y] = E_q[R] * s_bar  +  Cov_q(R, s_y),     s_bar = sum_v q_v s_v.

The first term ("drift") pushes the trainer toward the sampler whatever the rewards are. Subtracting ``s_bar``
from each sampled score removes it. Reference: Marek and Ryabinin, "Score Centering Stabilizes Off-policy
Reinforcement Learning", arXiv 2609.20807 (equations 3-5, 8-14).

The objectives are to be *maximised*. A ``weight_fn`` maps importance ratios ``p / q`` to weights
(:func:`tis_weight`, :func:`masked_is_weight`); weighting is applied first and centering on top of it.

The ``*bandit*`` functions work on a one-step softmax policy whose actions can all be enumerated, so they
return exact expected updates with no sampling noise. Moved from the parent course (``llmre.rl``) on 2026-12-07.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

WeightFn = Callable[[torch.Tensor], torch.Tensor]


def tis_weight(cap: float = 2.0) -> WeightFn:
    """Truncated importance weight ``f(r) = min(r, cap)``."""
    if cap <= 0:
        raise ValueError("cap must be positive")
    return lambda r: r.clamp(max=cap)


def masked_is_weight(low: float = 0.5, high: float = 5.0) -> WeightFn:
    """Masked importance weight: ``f(r) = r`` inside ``[low, high]``, else 0 (bounds: TRL's AsyncGRPO defaults)."""
    if not 0 <= low < high:
        raise ValueError("need 0 <= low < high")
    return lambda r: torch.where((r >= low) & (r <= high), r, torch.zeros_like(r))


def _unit_weight(r: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(r)


def _reduce(per_token: torch.Tensor, mask: torch.Tensor, reduction: str) -> torch.Tensor:
    per_token = per_token.masked_fill(~mask, 0.0)
    if reduction == "none":
        return per_token
    if reduction == "sum":
        return per_token.sum()
    if reduction == "mean":
        return per_token.sum() / mask.sum().clamp_min(1)
    raise ValueError(f"unknown reduction {reduction!r}")


def _mask_and_rewards(tokens: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor | None):
    if advantages.dim() != 1 or advantages.shape[0] != tokens.shape[0]:
        raise ValueError("advantages must have shape (B,)")
    m = torch.ones_like(tokens, dtype=torch.bool) if mask is None else mask.bool()
    return m, advantages.detach().unsqueeze(-1)


def score_centered_objective(train_logp: torch.Tensor, sampler_logp: torch.Tensor, tokens: torch.Tensor,
                             advantages: torch.Tensor, mask: torch.Tensor | None = None,
                             weight_fn: WeightFn | None = None, reduction: str = "mean") -> torch.Tensor:
    """Exact score centering, with the sampler's full next-token distribution.

    train_logp, sampler_logp: (B, T, V); tokens: (B, T) int64; advantages: (B,); mask: (B, T), True on response.
    Per token: ``R * (sg[w_y] log p_y - sum_v sg[q_v w_v] log p_v)``, whose gradient is
    ``R * (w_y s_y - sum_v q_v w_v s_v)``.
    """
    f = weight_fn or _unit_weight
    m, R = _mask_and_rewards(tokens, advantages, mask)
    q = sampler_logp.detach().exp()
    w = f((train_logp.detach() - sampler_logp.detach()).exp())
    sampled = train_logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    w_y = w.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    correction = ((q * w).detach() * train_logp).sum(dim=-1)
    return _reduce(R * (w_y.detach() * sampled - correction), m, reduction)


def tail_coefficient(p_tail: torch.Tensor, q_tail: torch.Tensor, weight_fn: WeightFn | None = None,
                     eps: float = 1e-6) -> torch.Tensor:
    """``alpha = lam * f(1 / lam)`` with ``lam = q_tail / p_tail``: what multiplies ``p_v`` for head tokens.

    The ratio handed to ``f`` uses the raw masses. Flooring both masses at ``eps`` first would turn
    ``2e-6 / 2e-8 = 100`` into ``2e-6 / 1e-6 = 2``, and a masked weight would keep a tail it should drop
    (the bug fixed in TRL PR #8373, v1.19.0). ``eps`` only bounds the division by ``p_tail``.
    """
    f = weight_fn or _unit_weight
    p_tail, q_tail = p_tail.clamp_min(0.0), q_tail.clamp_min(0.0)
    ratio = p_tail / q_tail.clamp_min(torch.finfo(q_tail.dtype).tiny)
    alpha = q_tail / p_tail.clamp_min(eps) * f(ratio.clamp(max=torch.finfo(ratio.dtype).max))
    return torch.where(q_tail > 0, alpha, torch.zeros_like(alpha))


def top_k_score_centered_objective(train_logp: torch.Tensor, head_ids: torch.Tensor,
                                   head_sampler_logp: torch.Tensor, tokens: torch.Tensor,
                                   sampled_sampler_logp: torch.Tensor, advantages: torch.Tensor,
                                   mask: torch.Tensor | None = None, weight_fn: WeightFn | None = None,
                                   reduction: str = "mean") -> torch.Tensor:
    """Score centering when the engine logged only its top-k tokens per step.

    train_logp: (B, T, V); head_ids, head_sampler_logp: (B, T, k) from the engine; tokens: (B, T);
    sampled_sampler_logp: (B, T), ``log q`` of the sampled token, which may lie outside the head; advantages: (B,).

    The sampler's unknown tail is modelled as the trainer's tail rescaled to the right mass. Per token:
    ``R * (sg[w_y] log p_y - sum_{v in head} sg[q_v w_v - alpha p_v] log p_v)``, ``alpha`` from
    :func:`tail_coefficient`.
    """
    f = weight_fn or _unit_weight
    m, R = _mask_and_rewards(tokens, advantages, mask)
    train_head = train_logp.gather(-1, head_ids)
    q_head = head_sampler_logp.detach().exp()
    p_head = train_head.detach().exp()
    alpha = tail_coefficient(1.0 - p_head.sum(dim=-1, keepdim=True), 1.0 - q_head.sum(dim=-1, keepdim=True), f)
    w_head = f((train_head.detach() - head_sampler_logp.detach()).exp())
    coef = (q_head * w_head - alpha * p_head).detach()
    correction = (coef * train_head).sum(dim=-1)
    sampled = train_logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    w_y = f((sampled.detach() - sampled_sampler_logp.detach()).exp())
    return _reduce(R * (w_y.detach() * sampled - correction), m, reduction)


def drift_signal_decomposition(train_probs: torch.Tensor, sampler_probs: torch.Tensor,
                               rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(drift, signal)`` for one softmax step, enumerated over its V actions. All inputs (V,).

    Since ``grad_theta log p_a = e_a - p``, ``s_bar = q - p``. ``drift + signal`` is the uncorrected update.
    """
    mean_r = (sampler_probs * rewards).sum()
    return mean_r * (sampler_probs - train_probs), sampler_probs * (rewards - mean_r)


def tail_model_error(train_logits: torch.Tensor, sampler_logits: torch.Tensor, k: int) -> tuple[float, float]:
    """``(error, head_mass)``: mean over positions of ``sum_v |q_hat_v - q_v|`` and of the sampler's top-k mass.

    ``q_hat`` is the top-k reconstruction: the true ``q`` on the sampler's k most likely tokens, the trainer's
    probabilities rescaled to the missing mass elsewhere. Logits (..., V).
    """
    p, q = train_logits.softmax(-1), sampler_logits.softmax(-1)
    head = torch.zeros_like(q, dtype=torch.bool).scatter(-1, q.topk(k, dim=-1).indices, True)
    q_tail = (q * ~head).sum(-1, keepdim=True)
    p_tail = (p * ~head).sum(-1, keepdim=True).clamp_min(torch.finfo(p.dtype).tiny)
    q_hat = torch.where(head, q, q_tail / p_tail * p)
    return float((q_hat - q).abs().sum(-1).mean()), float((q * head).sum(-1).mean())


# --- exactly enumerable bandit -------------------------------------------------------------------------------

def kl_regularized_value(theta: torch.Tensor, rewards: torch.Tensor, ref_logp: torch.Tensor,
                         beta: float) -> torch.Tensor:
    """``J(theta) = E_pi[r] - beta * KL(pi || pi_ref)`` with ``pi = softmax(theta)``."""
    logp = torch.log_softmax(theta, dim=-1)
    p = logp.exp()
    return (p * rewards).sum() - beta * (p * (logp - ref_logp)).sum()


def kl_regularized_optimum(rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float) -> torch.Tensor:
    """Log-probabilities of the maximiser of :func:`kl_regularized_value`: ``pi* ∝ pi_ref e^{r/beta}``."""
    return torch.log_softmax(ref_logp + rewards / beta, dim=-1)


def bandit_gradient(theta: torch.Tensor, rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float,
                    sampler_logp: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    """Expected policy-gradient update when actions come from the sampler, without centering.

    ``g = sum_a mu(a) w(a) R(a) (e_a - pi)`` with ``R(a) = r(a) - beta (log pi(a) - log pi_ref(a))``.
    ``cap=None``: ``w = 1`` (no correction); a number: ``w = min(pi / mu, cap)``.
    """
    logp = torch.log_softmax(theta, dim=-1)
    p, mu = logp.exp(), sampler_logp.exp()
    mw = mu if cap is None else torch.minimum(p, cap * mu)
    coef = mw * (rewards - beta * (logp - ref_logp))
    return coef - p * coef.sum()


def centered_bandit_gradient(theta: torch.Tensor, rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float,
                             sampler_logp: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    """Expected score-centered update on the same bandit; arguments as in :func:`bandit_gradient`."""
    logp = torch.log_softmax(theta, dim=-1)
    p, mu = logp.exp(), sampler_logp.exp()
    R = rewards - beta * (logp - ref_logp)
    mw = mu if cap is None else torch.minimum(p, cap * mu)
    centre = mw - p * mw.sum()                      # sum_a mu w (e_a - p), the expected weighted score
    return bandit_gradient(theta, rewards, ref_logp, beta, sampler_logp, cap) - (mu * R).sum() * centre


def train_bandit(gradient, rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float, sampler_bias: torch.Tensor,
                 cap: float | None = None, lr: float = 0.5, steps: int = 2000) -> torch.Tensor:
    """Exact gradient ascent with ``gradient`` (one of the two functions above); returns the final log pi.

    The sampler's logits are the policy's plus a fixed ``sampler_bias``: a systematic engine difference that
    follows the policy as it learns. Starts from ``theta = ref_logp``.
    """
    ref, rewards, bias = (x.to(torch.float64) for x in (ref_logp, rewards, sampler_bias))
    theta = ref.clone()
    for _ in range(steps):
        theta = theta + lr * gradient(theta, rewards, ref, beta, torch.log_softmax(theta + bias, dim=-1), cap)
    return torch.log_softmax(theta, dim=-1)
