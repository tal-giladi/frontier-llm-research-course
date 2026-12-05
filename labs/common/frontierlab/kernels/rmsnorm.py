"""RMSNorm forward as one fused kernel (lesson 21.1; the lab asks you to write it from TODOs).

    y = x / sqrt(mean(x^2) + eps) * w

One program per row; the whole row (``n_cols`` <= BLOCK) is loaded once, reduced in fp32, scaled and
stored once. The unfused PyTorch version reads and writes the row several times (see
:func:`frontierlab.kernels.cost.rmsnorm_bytes`). Liger Kernel's ``_rms_norm_forward_kernel``
(``src/liger_kernel/ops/rms_norm.py``, v0.8.6) has the same shape plus an ``offset`` on the weight
(Gemma's ``1 + w``) and three casting modes.
"""

from __future__ import annotations

from frontierlab.kernels import _env  # noqa: F401

import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_fwd_kernel(Y_ptr, Y_row_stride, X_ptr, X_row_stride, W_ptr, RSTD_ptr, n_cols, eps,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)             # int64: row * stride must not overflow int32
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(X_ptr + row * X_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols        # padded lanes are 0, so they add nothing
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    tl.store(RSTD_ptr + row, rstd)                  # saved for a backward pass
    tl.store(Y_ptr + row * Y_row_stride + cols, x * rstd * w, mask=mask)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, return_rstd: bool = False):
    """RMSNorm over the last dimension of ``x`` (any leading shape), weight ``w`` of shape (C,)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    n_rows, n_cols = x2.shape
    y = torch.empty_like(x2)
    rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(n_cols)
    rmsnorm_fwd_kernel[(n_rows,)](y, y.stride(0), x2, x2.stride(0), w, rstd, n_cols, eps, BLOCK=block)
    y = y.reshape(shape)
    return (y, rstd) if return_rstd else y
