"""Watch the programs of two kernels run, one at a time, in the Triton interpreter (lesson 21.1).

    python labs/module-21/lesson-01/explore.py

Part 1 launches a vector add with BLOCK = 4 on 10 elements and prints, from inside the kernel, what
each program computes (Python ``print`` works inside a kernel only in interpreter mode). Part 2 runs
the course's row-wise softmax and the fused RMSNorm (``frontierlab.kernels``) against float64
references. Part 3 prints the byte counts of fused vs unfused RMSNorm at a Baseline-0 shape.
On a GPU set TRITON_INTERPRET=1 to run this script; it is about reading, not speed.
"""

import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import frontierlab.kernels  # noqa: E402,F401

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from frontierlab.kernels import cost  # noqa: E402
from frontierlab.kernels.basics import softmax  # noqa: E402
from frontierlab.kernels.reference import rmsnorm_reference, softmax_reference  # noqa: E402
from frontierlab.kernels.rmsnorm import rmsnorm  # noqa: E402
from frontierlab.perf.roofline import HARDWARE  # noqa: E402


@triton.jit
def add_kernel_verbose(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    print("program", pid, "offsets", offsets, "mask", mask)        # interpreter only
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main():
    print("Part 1: vector add, n = 10, BLOCK = 4 -> grid = cdiv(10, 4) =", triton.cdiv(10, 4), "programs")
    x, y = torch.arange(10, dtype=torch.float32), 100 * torch.ones(10)
    out = torch.full((10,), -1.0)
    add_kernel_verbose[(triton.cdiv(10, 4),)](x, y, out, 10, BLOCK=4)
    print("out:", out.tolist())

    print("\nPart 2: row-wise softmax and fused RMSNorm vs float64 references")
    torch.manual_seed(0)
    a = torch.randn(4, 37) * 3
    print(f"  softmax (4, 37) fp32, BLOCK = {triton.next_power_of_2(37)}: max |err| = "
          f"{(softmax(a).double() - softmax_reference(a)).abs().max().item():.2e}")
    w = torch.randn(37)
    print(f"  rmsnorm (4, 37) fp32: max |err| = {(rmsnorm(a, w).double() - rmsnorm_reference(a, w)).abs().max().item():.2e}")

    print("\nPart 3: RMSNorm bytes at Baseline-0's shape (8 x 1024 tokens, C = 768, bf16), H100 SXM")
    n, c, b = 8 * 1024, 768, 2
    f, u = cost.rmsnorm_bytes(n, c, b), cost.rmsnorm_bytes(n, c, b, fused=False)
    bw = HARDWARE["H100-SXM"].mem_bw
    print(f"  fused   {f / 1e6:7.2f} MB -> {f / bw * 1e6:5.2f} us at 3.35 TB/s")
    print(f"  unfused {u / 1e6:7.2f} MB -> {u / bw * 1e6:5.2f} us   ({u / f:.2f}x the bytes)")
    print("  (roofline lower bounds, PROJECTED; interpreter timings mean nothing)")


if __name__ == "__main__":
    main()
