"""Reference solution for lab 21.1."""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (must come before triton)

import torch
import triton
import triton.language as tl

from frontierlab.perf.roofline import HARDWARE


def add_program_elements(pid: int, block: int, n_elements: int) -> list[int]:
    return [i for i in range(pid * block, pid * block + block) if i < n_elements]


@triton.jit
def rmsnorm_kernel(Y_ptr, Y_row_stride, X_ptr, X_row_stride, W_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(X_ptr + row * X_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(mean_sq + eps)
    tl.store(Y_ptr + row * Y_row_stride + cols, x * rstd * w, mask=mask)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    assert x.dim() == 2 and x.stride(1) == 1
    n_rows, n_cols = x.shape
    y = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    rmsnorm_kernel[(n_rows,)](y, y.stride(0), x, x.stride(0), w, n_cols, eps,
                              BLOCK=triton.next_power_of_2(n_cols))
    return y


def fusion_saving(n_rows: int, n_cols: int, elem_bytes: int, hw: str = "H100-SXM") -> dict:
    elems = n_rows * n_cols
    fused = 2 * elems * elem_bytes + n_cols * elem_bytes + 4 * n_rows
    unfused = 7 * elems * elem_bytes + n_cols * elem_bytes + 3 * n_rows * elem_bytes
    bw = HARDWARE[hw].mem_bw
    return {"fused_bytes": fused, "unfused_bytes": unfused, "ratio": unfused / fused,
            "fused_s": fused / bw, "unfused_s": unfused / bw}
