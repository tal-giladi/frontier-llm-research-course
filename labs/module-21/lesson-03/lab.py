"""Lab 21.3 — change a kernel and prove it is still right. Fill in the TODOs; run `pytest labs/module-21/lesson-03`.

TODO 1 adds z-loss (PaLM's auxiliary loss, Liger's ``lse_square_scale``) to a copy of the course
cross-entropy kernel, forward and gradient. TODO 2 and TODO 3 are the debugging exercise on
``buggy.py``: run ``python labs/module-21/lesson-03/run_harness.py --buggy`` first.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import torch
import triton
import triton.language as tl

from frontierlab.kernels.cross_entropy import block_size


@triton.jit
def ce_zloss_kernel(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index, lse_square_scale,
                    MEAN: tl.constexpr, HAS_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    """The course kernel plus z-loss. Per non-ignored row, with s = lse_square_scale:

        loss = (lse - x_y) + s * lse^2            d loss / d x_j = p_j - [j == y] + 2 * s * lse * p_j

    (p = softmax(x)); both divided by n_non_ignore for "mean". Today this kernel computes only the
    plain cross-entropy: add the two z-loss terms where the TODO comments are.
    """
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)
    if y == ignore_index:
        if HAS_GRAD:
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                tl.store(X_ptr + cols, 0.0, mask=cols < n_cols)
        return
    x_y = tl.load(X_ptr + y).to(tl.float32)
    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(d)
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            p = tl.exp(x - m) / d
            g = p                                  # TODO 1 (gradient): add the z-loss term here
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d)                   # TODO 1 (forward): add the z-loss term here
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


def ce_zloss(logits, target, ignore_index: int = -100, reduction: str = "mean", lse_square_scale: float = 0.0,
             block: int | None = None):
    """Harness signature: returns (loss, grad); overwrites ``logits`` with the gradient."""
    raise NotImplementedError("TODO 1: add z-loss to ce_zloss_kernel (forward and gradient), then delete this line")
    assert logits.dim() == 2 and logits.stride(1) == 1
    n, v = logits.shape
    n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    ce_zloss_kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                          ignore_index, lse_square_scale, MEAN=reduction == "mean", HAS_GRAD=True,
                          BLOCK=block or block_size(v))
    return per_row.sum(), logits


def bug_diagnosis() -> dict:
    """For each bug k in buggy.py (1-5): ``k: (case, fix)`` where ``case`` is a substring of the name of
    a harness case that FAILS on it (or None if no case fails at interpreter sizes) and ``fix`` is your
    one-line fix. Example entry: ``1: ("V < BLOCK", "...")``."""
    raise NotImplementedError("TODO 2: diagnose the five planted bugs from run_harness.py --buggy")


def int32_safe(n_rows: int, row_stride: int, n_cols: int) -> bool:
    """True if every element offset ``row * row_stride + col`` a row-wise kernel computes fits in int32.
    This is the check that catches the bug the harness cannot."""
    raise NotImplementedError("TODO 3: the int32 offset check")
