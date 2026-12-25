"""Lesson 23.5 reference: V4.1's schedule, Sinkhorn-balanced update, per-modality balancing and FP4 cache format."""

import math

import torch


def lr_at(tokens, batch=100.6e6, warm_steps=2000, peak=2.6e-4, floor=2.6e-5, hold=28e12, end=40e12):
    if tokens < warm_steps * batch:
        return peak * tokens / (warm_steps * batch)
    if tokens <= hold:
        return peak
    if tokens >= end:
        return floor
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * (tokens - hold) / (end - hold)))


def sinkhorn_balance(u, steps=11, mask_below=1e-3, eps=1e-20):
    """Alternate row and column L2 normalisation, rows first and last; then unit row RMS."""
    z = torch.where(u.norm(dim=1, keepdim=True) <= mask_below, 0.0, u)
    for k in range(steps):
        z = z / (z.norm(dim=1 if k % 2 == 0 else 0, keepdim=True) + eps)
    return z * math.sqrt(u.shape[1])


def balanced_step(p, grad, m, lr, mu=0.95, alpha=0.18, **kw):
    m = mu * m + (1 - mu) * grad
    u = mu * m + (1 - mu) * grad
    return p - alpha * lr * sinkhorn_balance(u, **kw), m


def update_bias(bias, counts, speed=1e-3):
    """bias, counts: [modalities, experts]. Under-used experts go up, over-used go down."""
    counts = counts.float()
    return bias + speed * torch.sign(counts.mean(1, keepdim=True) - counts)


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def quantize_e2m1(x, group=16):
    """Fake-quantise the last dimension: one scale per ``group`` values, each value to the nearest E2M1 level."""
    levels = torch.tensor(E2M1, dtype=x.dtype)
    g = x.unflatten(-1, (-1, group))
    scale = g.abs().amax(-1, keepdim=True) / 6
    scale = torch.where(scale == 0, 1.0, scale)
    near = levels[((g.abs() / scale)[..., None] - levels).abs().argmin(-1)]
    return (near * scale * g.sign()).flatten(-2)


def ste(x, quantize):
    return x + (quantize(x) - x).detach()
