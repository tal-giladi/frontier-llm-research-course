"""Reference solution for lab 17.6."""

from __future__ import annotations

import torch


def _unit(u):
    u = u.double()
    return u / u.norm()


def ablate_direction(W, u, alpha=1.0):
    uu, W64 = _unit(u), W.double()
    return (W64 - alpha * torch.outer(uu, uu @ W64)).to(W.dtype)


def ablate_columns(W, u, cols, alpha=1.0):
    cols = torch.as_tensor(cols, dtype=torch.long)
    out = W.clone()
    out[:, cols] = ablate_direction(W[:, cols], u, alpha)
    return out


def writer_scores(W, u, act_diff):
    return (_unit(u) @ W.double()) * act_diff.double()


def matched_alpha(W, u, r, cols, alpha):
    cols = torch.as_tensor(cols, dtype=torch.long)
    Wj = W[:, cols].double()
    return float(abs(alpha) * (_unit(u) @ Wj).norm() / (_unit(r) @ Wj).norm())
