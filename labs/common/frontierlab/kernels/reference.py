"""Plain-PyTorch float64 references for the Module 21 kernels. No Triton needed.

A kernel is checked against these, never against another kernel: the reference is the slow, obvious
code whose correctness you can see by reading it.
"""

from __future__ import annotations

import torch


def ce_reference(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100, reduction: str = "mean",
                 lse_square_scale: float = 0.0, softcap: float | None = None, with_grad: bool = True):
    """Cross-entropy with optional z-loss and logit soft-capping, in float64.

    Per non-ignored row i (z = logits, optionally z <- c * tanh(z / c)):

        loss_i = (lse_i - z_i,y_i) + lse_square_scale * lse_i ** 2

    "mean" divides the sum by the number of non-ignored rows n (z-loss included, as Liger does);
    "sum" does not. An all-ignored batch gives 0 (not NaN), matching the kernel's convention.
    Returns ``(loss, grad)`` with ``grad = dloss/dlogits`` in float64 (zeros on ignored rows), or
    ``(loss, None)`` when ``with_grad`` is False.
    """
    z = logits.detach().to(torch.float64).clone().requires_grad_(with_grad)
    zc = softcap * torch.tanh(z / softcap) if softcap is not None else z
    valid = target != ignore_index
    safe_t = torch.where(valid, target, torch.zeros_like(target))
    lse = torch.logsumexp(zc, dim=-1)
    per_row = lse - zc.gather(1, safe_t[:, None]).squeeze(1) + lse_square_scale * lse * lse
    per_row = torch.where(valid, per_row, torch.zeros_like(per_row))
    n = int(valid.sum().item())
    if reduction == "mean":
        loss = per_row.sum() / max(n, 1)
    elif reduction == "sum":
        loss = per_row.sum()
    else:
        raise ValueError("reduction must be 'mean' or 'sum' for the reference")
    if not with_grad:
        return loss.detach(), None
    (grad,) = torch.autograd.grad(loss, z)
    return loss.detach(), grad


def rmsnorm_reference(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm in float64: x / sqrt(mean(x^2) + eps) * w over the last dimension."""
    x64, w64 = x.to(torch.float64), w.to(torch.float64)
    return x64 * torch.rsqrt(x64.pow(2).mean(-1, keepdim=True) + eps) * w64


def softmax_reference(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x.to(torch.float64), dim=-1)
