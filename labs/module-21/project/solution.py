"""Reference solution for the Module 21 project: logit soft-capping in the course cross-entropy kernel."""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import torch
import triton
import triton.language as tl

from frontierlab.kernels.cross_entropy import block_size


@triton.jit
def _tanh(u):
    # tanh(u) = 2 * sigmoid(2u) - 1: works compiled AND in the interpreter (libdevice.tanh does not).
    return 2.0 * tl.sigmoid(2.0 * u) - 1.0


@triton.jit
def ce_softcap_kernel(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index, softcap,
                      MEAN: tl.constexpr, HAS_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)
    if y == ignore_index:
        if HAS_GRAD:
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                tl.store(X_ptr + cols, 0.0, mask=cols < n_cols)
        return
    z_y = softcap * _tanh(tl.load(X_ptr + y).to(tl.float32) / softcap)
    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
        z = softcap * _tanh(x / softcap)
        z = tl.where(cols < n_cols, z, float("-inf"))        # re-mask: tanh(-inf) would be -1, not -inf
        m_new = tl.maximum(m, tl.max(z, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
        m = m_new
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
            t = _tanh(x / softcap)
            p = tl.exp(softcap * t - m) / d
            g = tl.where(cols == y, p - 1.0, p)
            # chain rule: d(c tanh(x/c))/dx = 1 - tanh^2(x/c). Written as 4 sigmoid(2u) sigmoid(-2u)
            # (u = x/c), because 1 - t*t cancels when |t| -> 1 and loses most of its digits in fp32.
            g = g * (4.0 * tl.sigmoid(2.0 * x / softcap) * tl.sigmoid(-2.0 * x / softcap))
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - z_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


def ce_softcap(logits, target, ignore_index: int = -100, reduction: str = "mean", softcap: float = 30.0,
               block: int | None = None):
    """Harness signature: returns (loss, grad); overwrites ``logits`` with the gradient."""
    assert logits.dim() == 2 and logits.stride(1) == 1
    n, v = logits.shape
    n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    ce_softcap_kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                            ignore_index, softcap, MEAN=reduction == "mean", HAS_GRAD=True,
                            BLOCK=block or block_size(v))
    return per_row.sum(), logits


_ = triton
