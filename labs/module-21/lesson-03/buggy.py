"""Five copies of the course cross-entropy kernel, each with one planted bug (lesson 21.3).

Do not read the answers in the lesson first. Diff each kernel against
``labs/common/frontierlab/kernels/cross_entropy.py`` (``ce_kernel``), run the harness on it with

    python labs/module-21/lesson-03/run_harness.py --buggy

and write down, for each bug: which harness case catches it (if any), what the error looks like, and
the one-line fix. One of the five passes every case at the sizes the interpreter can run.

The kernels are written for the interpreter (``TRITON_INTERPRET=1``); the low-precision one is not
meant to compile on a GPU. Each is launched through :func:`as_fn` (or :func:`chunked_fn` for the last
one) so it has the harness signature.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (sets TRITON_INTERPRET before triton is imported)

import torch
import triton
import triton.language as tl

from frontierlab.kernels.cross_entropy import block_size

# ---- bug 1 ------------------------------------------------------------------------------------


@triton.jit
def ce_kernel_1(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index,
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
        x = tl.load(X_ptr + cols).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) / d
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


# ---- bug 2 ------------------------------------------------------------------------------------


@triton.jit
def ce_kernel_2(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index,
                MEAN: tl.constexpr, HAS_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * n_cols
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
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) / d
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


# ---- bug 3 ------------------------------------------------------------------------------------


@triton.jit
def ce_kernel_3(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index,
                MEAN: tl.constexpr, HAS_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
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
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) / d
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


# ---- bug 4 ------------------------------------------------------------------------------------


@triton.jit
def ce_kernel_4(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index,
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
    d = tl.zeros([], X_ptr.dtype.element_ty)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = (d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)).to(X_ptr.dtype.element_ty)
        m = m_new
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) / d
            g = tl.where(cols == y, g - 1.0, g)
            if MEAN:
                g = g / n_non_ignore
            tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - x_y) + tl.log(d.to(tl.float32))
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


# ---- launchers --------------------------------------------------------------------------------

KERNELS = {1: ce_kernel_1, 2: ce_kernel_2, 3: ce_kernel_3, 4: ce_kernel_4}


def as_fn(kernel, block: int | None = None):
    """Wrap one of the kernels above in the harness signature ``fn(logits, target, ignore_index, reduction)``."""
    def fn(logits, target, ignore_index=-100, reduction="mean"):
        n, v = logits.shape
        n_non_ignore = int((target != ignore_index).sum().item())
        per_row = torch.zeros(n, dtype=torch.float32)
        kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                     ignore_index, MEAN=reduction == "mean", HAS_GRAD=True, BLOCK=block or block_size(v))
        return per_row.sum(), logits
    return fn


# ---- bug 5 (in the launcher, not in a kernel) ---------------------------------------------------


def chunked_fn(chunk_rows: int = 2, block: int | None = None):
    """The correct kernel, launched on chunks of rows as a fused linear cross-entropy would do."""
    from frontierlab.kernels.cross_entropy import ce_kernel

    def fn(logits, target, ignore_index=-100, reduction="mean"):
        n, v = logits.shape
        per_row = torch.zeros(n, dtype=torch.float32)
        for s in range(0, n, chunk_rows):
            chunk, t = logits[s:s + chunk_rows], target[s:s + chunk_rows].contiguous()
            n_non_ignore = int((t != ignore_index).sum().item())
            ce_kernel[(chunk.shape[0],)](chunk, chunk.stride(0), t, per_row[s:s + chunk_rows], v,
                                         max(n_non_ignore, 1), ignore_index, MEAN=reduction == "mean",
                                         HAS_GRAD=True, BLOCK=block or block_size(v))
        return per_row.sum(), logits
    return fn


def all_buggy(block: int = 64) -> dict:
    """Name -> harness function for the five planted bugs."""
    out = {f"bug {k}": as_fn(kern, block) for k, kern in KERNELS.items()}
    out["bug 5"] = chunked_fn(2, block)
    return out
