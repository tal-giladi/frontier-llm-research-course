"""Module 21 project — add logit soft-capping to the course cross-entropy kernel (forward and gradient).

Soft-capping (Gemma 2's final-logit cap, Liger's ``softcap``): every logit x is replaced by
z = c * tanh(x / c) before the softmax, so |z| < c. Derive the gradient before you type:

    loss = lse(z) - z_y,      d loss / d x_j = (p_j - [j == y]) * (1 - tanh(x_j / c)^2),   p = softmax(z)

Run `pytest labs/module-21/project` and `python labs/module-21/project/run_project.py`.
"""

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
    """Today: the plain course kernel. TODO 1: cap x_y, cap every loaded block in the first pass
    (watch what happens to the masked lanes), and in the second pass use the capped logits for p and
    multiply the gradient by the chain-rule factor."""
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)
    if y == ignore_index:
        if HAS_GRAD:
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                tl.store(X_ptr + cols, 0.0, mask=cols < n_cols)
        return
    x_y = tl.load(X_ptr + y).to(tl.float32)                        # TODO 1: cap it
    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        # TODO 1: cap the block here
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            p = tl.exp(x - m) / d                                    # TODO 1: softmax of the CAPPED logits
            g = tl.where(cols == y, p - 1.0, p)
            # TODO 1: the chain-rule factor
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


def ce_softcap(logits, target, ignore_index: int = -100, reduction: str = "mean", softcap: float = 30.0,
               block: int | None = None):
    """Harness signature: returns (loss, grad); overwrites ``logits`` with the gradient."""
    raise NotImplementedError("TODO 1: add soft-capping to ce_softcap_kernel, then delete this line")
    assert logits.dim() == 2 and logits.stride(1) == 1
    n, v = logits.shape
    n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    ce_softcap_kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                            ignore_index, softcap, MEAN=reduction == "mean", HAS_GRAD=True,
                            BLOCK=block or block_size(v))
    return per_row.sum(), logits


_ = triton
