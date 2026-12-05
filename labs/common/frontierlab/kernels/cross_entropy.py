"""The course cross-entropy kernel (lessons 21.2-21.4): Liger Kernel's design, our own clean code.

What it computes, for logits ``X`` of shape (N, V) and targets ``y`` of shape (N,):

    lse_i  = log sum_j exp(X_ij)                         (online, over blocks of BLOCK columns)
    loss_i = lse_i - X_i,y_i                             (0 for rows whose target is ignore_index)
    dX_ij  = (softmax(X_i)_j - [j == y_i]) / n           (n = n_non_ignore for "mean", 1 for "sum")

It has the same shape as ``liger_cross_entropy_kernel`` in Liger Kernel v0.8.6
(``src/liger_kernel/ops/cross_entropy.py``): one program per row, an int64 row offset, the target
loaded first so ignored rows return early, a first pass over the vocabulary keeping a running max
``m`` and a running sum ``d`` (online softmax, Milakov and Gimelshein 2018, Algorithm 3), a second
pass that writes the gradient **in place over the logits**, and the global count of non-ignored rows
passed in from outside. It leaves out what Liger adds on top (class weights, label smoothing, z-loss,
soft-capping, token accuracy, predicted tokens, the separate fp32 recomputation of the target-class
gradient, exp2 instead of exp, and per-architecture ``num_warps``). Lesson 21.3 adds z-loss; the
module project adds soft-capping.

Nothing here is copied from Liger; the structure is the documented algorithm.
"""

from __future__ import annotations

from frontierlab.kernels import _env  # noqa: F401

import torch
import triton
import triton.language as tl

MAX_BLOCK = 32768        # Liger uses 65536 // 2 on CUDA (MAX_FUSED_SIZE); an upper bound on BLOCK


@triton.jit
def ce_kernel(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index,
              MEAN: tl.constexpr, HAS_GRAD: tl.constexpr, BLOCK: tl.constexpr, COUNT_PTR: tl.constexpr = False):
    # 1. Which row is mine. int64 so that row * X_stride cannot overflow for N * V >= 2**31.
    row = tl.program_id(0).to(tl.int64)
    n = n_non_ignore                       # the GLOBAL count of non-ignored rows, a scalar ...
    if COUNT_PTR:                          # ... or, for the torch.library op (21.4), a 1-element tensor
        n = tl.load(n_non_ignore)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)

    # 2. Ignored row: zero gradient, loss stays 0 (the loss buffer is zero-initialised), done.
    if y == ignore_index:
        if HAS_GRAD:
            for start in range(0, n_cols, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                tl.store(X_ptr + cols, 0.0, mask=cols < n_cols)
        return

    # 3. First pass: running max m and running sum d = sum exp(x - m), one block at a time.
    x_y = tl.load(X_ptr + y).to(tl.float32)
    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)   # rescale old sum, add block
        m = m_new
    lse = m + tl.log(d)                    # log-sum-exp of the row (lesson 21.3's z-loss uses it)

    # 4. Second pass: overwrite the logits with the gradient.
    if HAS_GRAD:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) / d                                         # softmax, fp32
            g = tl.where(cols == y, g - 1.0, g)                           # minus the one-hot
            if MEAN:
                g = g / n
            tl.store(X_ptr + cols, g, mask=cols < n_cols)                 # cast to X's dtype on store

    # 5. The loss of this row: (m - x_y) + log d, not lse - x_y. With logits near 1e4, lse = m + log d
    #    rounds to fp32's spacing there (about 1e-3); m - x_y is a difference of two stored values and
    #    is exact when they are close, so the loss keeps its small digits.
    loss = (m - x_y) + tl.log(d)
    if MEAN:
        loss = loss / n
    tl.store(loss_ptr + row, loss)


def block_size(n_cols: int) -> int:
    """Columns per block: the next power of two of V, capped (the same rule as Liger's)."""
    return min(MAX_BLOCK, triton.next_power_of_2(n_cols))


def ce_forward(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100, reduction: str = "mean",
               compute_grad: bool = True, n_non_ignore: int | None = None, block: int | None = None):
    """Run the kernel. Returns ``(loss, per_row_loss, logits)``.

    ``logits`` (N, V), any float dtype, last dimension contiguous; rows may be strided (padded vocab).
    With ``compute_grad=True`` the logits tensor is OVERWRITTEN with dLoss/dlogits (Liger's memory
    trick) and returned as the third element. ``n_non_ignore`` defaults to the count in ``target``;
    pass the global count when you call this on a chunk of rows (see :func:`fused_linear_ce`).
    ``loss`` is the fp32 sum of the per-row losses (already divided by ``n_non_ignore`` for "mean").
    An all-ignored batch gives loss 0 and a zero gradient (PyTorch's ``F.cross_entropy`` gives NaN).
    """
    assert logits.dim() == 2 and logits.stride(1) == 1, "need (N, V) logits with contiguous columns"
    assert reduction in ("mean", "sum", "none")
    N, V = logits.shape
    target = target.contiguous()
    if n_non_ignore is None:
        n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(N, dtype=torch.float32, device=logits.device)
    BLOCK = block or block_size(V)
    ce_kernel[(N,)](logits, logits.stride(0), target, per_row, V, max(n_non_ignore, 1), ignore_index,
                    MEAN=reduction == "mean", HAS_GRAD=compute_grad, BLOCK=BLOCK)
    loss = per_row if reduction == "none" else per_row.sum()
    return loss, per_row, logits


class CourseCrossEntropy(torch.autograd.Function):
    """Autograd wrapper: the gradient is computed in the forward pass and only scaled in backward."""

    @staticmethod
    def forward(ctx, logits, target, ignore_index: int = -100, reduction: str = "mean", inplace: bool = True):
        assert reduction in ("mean", "sum")
        buf = logits.detach() if inplace else logits.detach().clone()
        loss, _, grad = ce_forward(buf, target, ignore_index, reduction, compute_grad=logits.requires_grad)
        ctx.save_for_backward(grad)
        return loss.to(logits.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (grad,) = ctx.saved_tensors
        return (grad * grad_out.to(grad.dtype)), None, None, None, None


def cross_entropy(logits, target, ignore_index: int = -100, reduction: str = "mean", inplace: bool = True):
    """Mean (or summed) cross-entropy through the course kernel; ``inplace=True`` destroys ``logits``."""
    return CourseCrossEntropy.apply(logits, target, ignore_index, reduction, inplace)


def fused_linear_ce(h: torch.Tensor, weight: torch.Tensor, target: torch.Tensor, chunk_rows: int,
                    ignore_index: int = -100):
    """Loss and gradients of ``CE(h @ weight.T, target)`` without the full (N, V) logits.

    The structure of Liger's ``fused_linear_cross_entropy_forward``: for each chunk of rows, one GEMM
    makes the chunk's logits, the CE kernel overwrites them with their gradient (using the GLOBAL
    non-ignore count), then ``grad_h[chunk] = g @ weight`` and ``grad_w += g.T @ h[chunk]``. Returns
    ``(loss, grad_h, grad_w)``; no autograd. Peak extra memory: one (chunk_rows, V) block of logits.
    """
    N = h.shape[0]
    n_non_ignore = int((target != ignore_index).sum().item())
    grad_h = torch.zeros_like(h)
    grad_w = torch.zeros(weight.shape, dtype=torch.float32, device=h.device)
    loss = torch.zeros((), dtype=torch.float32, device=h.device)
    for s in range(0, N, chunk_rows):
        hc = h[s:s + chunk_rows]
        logits = (hc @ weight.t()).contiguous()
        lc, _, g = ce_forward(logits, target[s:s + chunk_rows], ignore_index, "mean", True, n_non_ignore)
        loss = loss + lc
        grad_h[s:s + chunk_rows] = (g @ weight).to(h.dtype)
        grad_w += g.t().float() @ hc.float()
    return loss, grad_h, grad_w.to(weight.dtype)


def harness_fn(logits, target, ignore_index: int = -100, reduction: str = "mean", **kw):
    """The course kernel with the signature :func:`frontierlab.kernels.harness.check_ce` expects."""
    if kw:
        raise TypeError(f"the course kernel has no options {sorted(kw)} (lesson 21.3 adds z-loss)")
    loss, _, grad = ce_forward(logits, target, ignore_index, reduction, compute_grad=True)
    return loss, grad
