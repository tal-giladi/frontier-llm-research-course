"""Lab 21.2 — reading a production kernel. Fill in the TODOs; run `pytest labs/module-21/lesson-02`.

Every TODO is a question about ``ce_kernel`` in ``labs/common/frontierlab/kernels/cross_entropy.py``
(and about Liger's ``liger_cross_entropy_kernel`` at v0.8.6, which has the same shape), answered as
code. Do not call ``frontierlab.kernels.cost`` from your answers; the tests compare against it.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import torch


def program_reads(program_id: int, x_stride: int, n_cols: int, block: int) -> list[tuple[int, int]]:
    """The first pass of ``ce_kernel`` for program ``program_id``: one entry per loop iteration,
    ``(element offset of the block's first lane from the tensor's base pointer, number of unmasked lanes)``.

    Example: program 1, stride 10, n_cols 10, block 4 -> [(10, 4), (14, 4), (18, 2)].
    """
    raise NotImplementedError("TODO 1: which addresses one program reads")


def kernel_hbm_bytes(n_rows: int, n_cols: int, elem_bytes: int, n_ignored: int = 0, grad: bool = True) -> int:
    """HBM bytes ``ce_kernel`` moves: per row the int64 target (8 bytes); a non-ignored row reads its
    logits once in pass 1, and with ``grad`` reads them again and writes the gradient over them in
    pass 2, and writes one fp32 loss; an ignored row writes zeros over its logits when ``grad`` is
    set. Ignore the single extra load of x[y]."""
    raise NotImplementedError("TODO 2: bytes the kernel moves")


def liger_chunk_size(bt: int, v: int, h: int, chunk_mem_const: int = 1) -> int:
    """Rows per chunk in Liger v0.8.6's fused linear cross-entropy (read
    ``fused_linear_cross_entropy.py`` lines 103-105 at the tag; the lesson quotes them)."""
    raise NotImplementedError("TODO 3: Liger's chunk size")


def online_lse(row: list[float], block: int) -> list[tuple[float, float]]:
    """Replay the first pass of ``ce_kernel`` on one row in plain Python (float64): return the
    running ``(m, d)`` after every block, where ``m`` is the running max and ``d = sum exp(x - m)``.
    The last entry gives lse = m + log(d)."""
    raise NotImplementedError("TODO 4: the online max/sum recurrence")


def gradient_row(row: list[float], target: int, n_non_ignore: int) -> list[float]:
    """What the second pass writes over this row (reduction "mean"): (softmax - onehot) / n_non_ignore."""
    raise NotImplementedError("TODO 5: the gradient the kernel stores in place")


_ = torch
