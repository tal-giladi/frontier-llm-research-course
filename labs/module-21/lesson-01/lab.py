"""Lab 21.1 — the Triton programming model. Fill in the TODOs; run `pytest labs/module-21/lesson-01`.

Kernels in this file run through the Triton interpreter on a CPU (``frontierlab.kernels`` sets
``TRITON_INTERPRET=1`` when there is no CUDA device). Keep that import first.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (must come before triton)

import torch
import triton
import triton.language as tl

from frontierlab.perf.roofline import HARDWARE


def add_program_elements(pid: int, block: int, n_elements: int) -> list[int]:
    """Read ``frontierlab/kernels/basics.py::add_kernel``. Which element indices does program ``pid``
    actually load (masked-off lanes excluded)? Example: pid=2, block=4, n_elements=10 -> [8, 9]."""
    raise NotImplementedError("TODO 1: the indices program pid loads in add_kernel")


@triton.jit
def rmsnorm_kernel(Y_ptr, Y_row_stride, X_ptr, X_row_stride, W_ptr, n_cols, eps, BLOCK: tl.constexpr):
    """y = x / sqrt(mean(x^2) + eps) * w for ONE row per program; BLOCK >= n_cols (whole row in one block).

    Steps (each is one or two lines):
      a. row = this program's id, as int64.
      b. cols = 0..BLOCK-1 and mask = cols < n_cols.
      c. load the row of X (row * X_row_stride + cols) with the mask and other=0.0, cast to fp32;
         load W (cols) the same way.
      d. mean of squares over the row (padded lanes are 0, so divide by n_cols, not BLOCK).
      e. rstd = 1 / sqrt(mean + eps).
      f. store x * rstd * w at row * Y_row_stride + cols, with the mask.
    """
    row = tl.program_id(0).to(tl.int64)
    # TODO 2: steps b-f. (Then delete the `raise` line in rmsnorm() below.)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Launch rmsnorm_kernel on a 2-D x (n_rows, n_cols) whose last dimension is contiguous."""
    raise NotImplementedError("TODO 2: finish rmsnorm_kernel above, then delete this line")
    assert x.dim() == 2 and x.stride(1) == 1
    n_rows, n_cols = x.shape
    y = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    rmsnorm_kernel[(n_rows,)](y, y.stride(0), x, x.stride(0), w, n_cols, eps,
                              BLOCK=triton.next_power_of_2(n_cols))
    return y


def fusion_saving(n_rows: int, n_cols: int, elem_bytes: int, hw: str = "H100-SXM") -> dict:
    """What fusing RMSNorm saves, by lesson 02.1's byte counting.

    Count HBM bytes for the fused kernel (read x, write y, read w once, write one fp32 rstd per row —
    your kernel above skips rstd, count it anyway: the production one stores it) and for the unfused
    eager chain (pow, mean, mul by rstd, mul by w: 7 full passes over the tensor, plus w once and
    3 per-row values in the input dtype). Both are memory-bound, so time = bytes / bandwidth.

    Return {"fused_bytes", "unfused_bytes", "ratio" (unfused / fused),
            "fused_s", "unfused_s" (seconds on HARDWARE[hw])}.
    """
    raise NotImplementedError("TODO 3: bytes and roofline times, fused vs unfused")


_ = HARDWARE  # used by your TODO 3
