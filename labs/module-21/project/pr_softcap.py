"""The debugging task of the Module 21 project: a pull request to review.

PR description, as submitted:

    "Adds logit soft-capping to our fused CE kernel (Gemma-2 style, c = 30). Tests pass
    (test_softcap_loss below, V = 128 and 256). Benchmarked with triton.testing.do_bench on our
    A100: 0.41 ms vs 0.88 ms for eager F.cross_entropy -> 2.1x faster. Ready to merge."

Review it the way lesson 21.3 and 21.4 taught. Run

    python labs/module-21/project/run_project.py --review

which runs the author's test and then the course harness on this kernel. List every flaw — in the
kernel, in the test and in the performance claim — with the evidence for each. The reference list is
in the project brief, in a collapsed block.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import torch
import triton.language as tl
import triton

from frontierlab.kernels.cross_entropy import block_size


@triton.jit
def _tanh(u):
    return 2.0 * tl.sigmoid(2.0 * u) - 1.0


@triton.jit
def ce_softcap_pr_kernel(X_ptr, X_stride, Y_ptr, loss_ptr, n_cols, n_non_ignore, ignore_index, softcap,
                         MEAN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    X_ptr += row * X_stride
    y = tl.load(Y_ptr + row)
    if y == ignore_index:
        for start in range(0, n_cols, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            tl.store(X_ptr + cols, 0.0, mask=cols < n_cols)
        return
    z_y = softcap * _tanh(tl.load(X_ptr + y).to(tl.float32) / softcap)
    m = float("-inf")
    d = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        z = softcap * _tanh(x / softcap)
        m_new = tl.maximum(m, tl.max(z, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
        m = m_new
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        z = softcap * _tanh(x / softcap)
        p = tl.exp(z - m) / d
        g = tl.where(cols == y, p - 1.0, p)
        if MEAN:
            g = g / n_non_ignore
        tl.store(X_ptr + cols, g, mask=cols < n_cols)
    loss = (m - z_y) + tl.log(d)
    if MEAN:
        loss = loss / n_non_ignore
    tl.store(loss_ptr + row, loss)


def ce_softcap_pr(logits, target, ignore_index: int = -100, reduction: str = "mean", softcap: float = 30.0,
                  block: int | None = None):
    n, v = logits.shape
    n_non_ignore = int((target != ignore_index).sum().item())
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    ce_softcap_pr_kernel[(n,)](logits, logits.stride(0), target.contiguous(), per_row, v, max(n_non_ignore, 1),
                               ignore_index, softcap, MEAN=reduction == "mean", BLOCK=block or block_size(v))
    return per_row.sum(), logits


def test_softcap_loss():
    """The author's test."""
    for v in (128, 256):
        torch.manual_seed(0)
        x = torch.randn(4, v)
        t = torch.randint(0, v, (4,))
        loss, _ = ce_softcap_pr(x.clone(), t, block=64)
        ref = torch.nn.functional.cross_entropy(30.0 * torch.tanh(x / 30.0), t)
        assert abs(float(loss) - float(ref)) < 1e-4, v
    print("author's test: PASS")
