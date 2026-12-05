"""Trace the course cross-entropy kernel on the lesson's worked example, then check it (lesson 21.2).

    python labs/module-21/lesson-02/read_kernel.py

Part 1 runs a copy of ``ce_kernel`` with ``print`` calls (interpreter only) on two rows of V = 4
with BLOCK = 2, so you can follow m and d block by block and see the gradient overwrite the logits.
Part 2 runs the real kernel through the correctness harness against the float64 reference.
Part 3 prints the kernel's HBM bytes and Liger's chunk size at Baseline-0's main-path shape.
"""

import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import frontierlab.kernels  # noqa: E402,F401

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from frontierlab.kernels import cost  # noqa: E402
from frontierlab.kernels.cross_entropy import harness_fn  # noqa: E402
from frontierlab.kernels.harness import ce_cases, check_ce, report  # noqa: E402


@triton.jit
def ce_kernel_traced(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)
    if y == ignore_index:
        print("program", row, ": target is ignore_index -> zero the row and return")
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
        print("program", row, "block at", start, "x", x, "-> m", m, "d", d)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        g = tl.where(cols == y, tl.exp(x - m) / d - 1.0, tl.exp(x - m) / d) / n_non_ignore
        tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = ((m - x_y) + tl.log(d)) / n_non_ignore
    print("program", row, "lse", m + tl.log(d), "loss / n", loss)
    tl.store(loss_ptr + row, loss)


def main():
    print("Part 1: rows (1, 3, 2, 5) with target 1, and an ignored row; BLOCK = 2; n_non_ignore = 1")
    x = torch.tensor([[1.0, 3.0, 2.0, 5.0], [0.5, 0.5, 0.5, 0.5]])
    t = torch.tensor([1, -100])
    per_row = torch.zeros(2)
    ce_kernel_traced[(2,)](x, x.stride(0), t, per_row, 4, 1, -100, BLOCK=2)
    print("logits after the kernel (now the gradient):\n", x)

    print("\nPart 2: the course kernel against the float64 reference (BLOCK = 64)")
    print(report(check_ce(harness_fn, ce_cases(block=64))))

    print("\nPart 3: Baseline-0 main path, B x T = 8 x 1024 = 8192 rows, V = 32768, bf16 logits")
    k, e = cost.ce_kernel_bytes(8192, 32768, 2), cost.eager_ce_bytes(8192, 32768, 2)
    print(f"  kernel {k / 1e9:.2f} GB -> {k / 3.35e12 * 1e3:.2f} ms at 3.35 TB/s; eager model {e / 1e9:.2f} GB "
          f"-> {e / 3.35e12 * 1e3:.2f} ms (PROJECTED lower bounds)")
    print(f"  Liger fused-linear chunk at B x T = 32768, H = 768: {cost.liger_chunk_size(32768, 32768, 768)} rows; "
          f"BLOCK = {min(32768, triton.next_power_of_2(32768))}")


if __name__ == "__main__":
    main()
