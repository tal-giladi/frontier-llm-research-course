"""Reference solution for lab 14.5. Check it with `LAB_TARGET=solution pytest labs/module-14/lesson-05`."""

from __future__ import annotations

import torch


def drift_signal_decomposition(p: torch.Tensor, q: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean_r = (q * R).sum()
    return mean_r * (q - p), q * (R - mean_r)


def score_centered_objective(train_logp: torch.Tensor, sampler_logp: torch.Tensor, tokens: torch.Tensor,
                             advantages: torch.Tensor) -> torch.Tensor:
    sampled = train_logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    correction = (sampler_logp.detach().exp() * train_logp).sum(-1)
    return (advantages.detach()[:, None] * (sampled - correction)).mean()


def top_k_score_centered_objective(train_logp: torch.Tensor, head_ids: torch.Tensor, head_sampler_logp: torch.Tensor,
                                   tokens: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    train_head = train_logp.gather(-1, head_ids)
    q_head = head_sampler_logp.detach().exp()
    p_head = train_head.detach().exp()
    lam = (1 - q_head.sum(-1, keepdim=True)).clamp_min(0) / (1 - p_head.sum(-1, keepdim=True)).clamp_min(1e-6)
    correction = ((q_head - lam * p_head) * train_head).sum(-1)
    sampled = train_logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return (advantages.detach()[:, None] * (sampled - correction)).mean()


def centered_bandit_gradient(theta: torch.Tensor, rewards: torch.Tensor, ref_logp: torch.Tensor, beta: float,
                             sampler_logp: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    logp = torch.log_softmax(theta, -1)
    pi, mu = logp.exp(), sampler_logp.exp()
    R = rewards - beta * (logp - ref_logp)
    m = mu if cap is None else torch.minimum(pi, cap * mu)
    coef = m * (R - (mu * R).sum())
    return coef - pi * coef.sum()


def tail_model_error(train_logits: torch.Tensor, sampler_logits: torch.Tensor, k: int) -> tuple[float, float]:
    p, q = train_logits.softmax(-1), sampler_logits.softmax(-1)
    head = torch.zeros_like(q, dtype=torch.bool).scatter(-1, q.topk(k, dim=-1).indices, True)
    q_tail = (q * ~head).sum(-1, keepdim=True)
    p_tail = (p * ~head).sum(-1, keepdim=True).clamp_min(torch.finfo(p.dtype).tiny)
    q_hat = torch.where(head, q, q_tail / p_tail * p)
    return float((q_hat - q).abs().sum(-1).mean()), float((q * head).sum(-1).mean())
