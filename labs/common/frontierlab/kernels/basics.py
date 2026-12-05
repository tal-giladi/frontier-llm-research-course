"""Two first kernels to read line by line (lesson 21.1): vector add and a row-wise softmax.

Both follow the Triton tutorials (01-vector-add, 02-fused-softmax) in their simplest form: the
softmax keeps a whole row in one block and launches one program per row, without the tutorial's
persistent loop over rows and ``num_stages`` tuning (that tuning is kernel-engineer work, out of scope).

Runs compiled on a CUDA GPU (compute capability 8.0+) or through the interpreter on a CPU; see
:mod:`frontierlab.kernels._env`.
"""

from __future__ import annotations

from frontierlab.kernels import _env  # noqa: F401  (sets TRITON_INTERPRET before triton is imported)

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                     # which block of the 1-D grid this program is
    offsets = pid * BLOCK + tl.arange(0, BLOCK)     # BLOCK element indices this program owns
    mask = offsets < n_elements                     # the last block may run past the end
    x = tl.load(x_ptr + offsets, mask=mask)         # masked lanes are not read
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)   # masked lanes are not written


def add(x: torch.Tensor, y: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """``x + y`` for two contiguous 1-D tensors of the same shape, dtype and device."""
    assert x.shape == y.shape and x.is_contiguous() and y.is_contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, block),)                 # ceil(n / block) programs
    add_kernel[grid](x, y, out, n, BLOCK=block)
    return out


@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                          # one program per row
    cols = tl.arange(0, BLOCK)                      # BLOCK >= n_cols: the whole row in one block
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)                       # subtract the row max: exp() cannot overflow
    num = tl.exp(x)                                 # padded lanes: exp(-inf) = 0, so they add nothing
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, num / den, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Row-wise softmax of a 2-D tensor (rows may be strided; columns must be contiguous)."""
    assert x.dim() == 2 and x.stride(1) == 1
    n_rows, n_cols = x.shape
    out = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    block = triton.next_power_of_2(n_cols)          # tl.arange needs a power-of-two length
    softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols, BLOCK=block)
    return out
