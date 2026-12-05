"""Reference solution for lab 21.3: z-loss added to the course cross-entropy kernel, plus the
debugging answers."""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import torch
import triton
import triton.language as tl

from frontierlab.kernels.cross_entropy import block_size


@triton.jit
def ce_zloss_kernel(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index, lse_square_scale,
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
            g = p + 2.0 * lse_square_scale * lse * p                     # z-loss: d(s lse^2)/dx = 2 s lse p
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d) + lse_square_scale * lse * lse          # z-loss: + s lse^2
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


def ce_zloss(logits, target, ignore_index: int = -100, reduction: str = "mean", lse_square_scale: float = 0.0,
             block: int | None = None):
    """Harness signature: returns (loss, grad); overwrites ``logits`` with the gradient."""
    assert logits.dim() == 2 and logits.stride(1) == 1
    n, v = logits.shape
    n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    ce_zloss_kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                          ignore_index, lse_square_scale, MEAN=reduction == "mean", HAS_GRAD=True,
                          BLOCK=block or block_size(v))
    return per_row.sum(), logits


# Which harness case first catches each planted bug in buggy.py (a substring of the case name), or
# None if no case can catch it at interpreter sizes; and the fix.
_DIAGNOSIS = {
    1: ("not a multiple", "the first-pass load has no mask: add mask=cols < n_cols, other=-inf"),
    2: ("strided", "the row offset uses n_cols: use row * X_stride"),
    3: (None, "program_id is int32, so row * X_stride can wrap: cast with .to(tl.int64)"),
    4: ("float16", "the running sum d is kept in the input dtype: keep d (and x) in fp32"),
    5: ("V = 2 * BLOCK", "each chunk divides by its own count: pass the global n_non_ignore"),
}


def bug_diagnosis() -> dict:
    return dict(_DIAGNOSIS)


def int32_safe(n_rows: int, row_stride: int, n_cols: int) -> bool:
    """True if every element offset (row * row_stride + col) fits in int32."""
    return (n_rows - 1) * row_stride + n_cols - 1 <= 2**31 - 1
