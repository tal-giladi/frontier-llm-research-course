"""Byte counts and small arithmetic for reading kernels (lessons 21.1, 21.2, 21.4). No Triton needed.

Every count follows lesson 02.1's convention: each tensor a kernel touches is read once and written
once from HBM, caches are ignored. These are models of what the code asks for, not measurements.
"""

from __future__ import annotations

INT32_MAX = 2**31 - 1


def next_power_of_2(n: int) -> int:
    """Smallest power of two >= n (what ``triton.next_power_of_2`` returns for n >= 1)."""
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def cdiv(a: int, b: int) -> int:
    """Ceiling division, ``triton.cdiv``."""
    return -(-a // b)


# ---- 21.1: what fusion saves --------------------------------------------------------------------

def rmsnorm_bytes(n_rows: int, n_cols: int, elem_bytes: int, fused: bool = True) -> int:
    """HBM bytes of an RMSNorm forward over an (n_rows, n_cols) tensor.

    Fused (one kernel): read x, write y (``n_rows * n_cols * elem_bytes`` each), read the weight once
    (``n_cols * elem_bytes``), write one fp32 rstd per row.

    Unfused (eager PyTorch, every op its own kernel, all in the input dtype), full passes over the
    (n_rows, n_cols) tensor: ``t1 = x.pow(2)`` reads x and writes t1 (2); ``t1.mean(-1)`` reads t1 (1);
    ``t2 = x * rstd`` reads x and writes t2 (2); ``y = t2 * w`` reads t2 and writes y (2). Seven passes,
    plus the weight once and three per-row values (the mean written, then ``+ eps`` and ``rsqrt``
    counted as one more write and one read): ``3 * n_rows * elem_bytes``.
    """
    elems = n_rows * n_cols
    if fused:
        return 2 * elems * elem_bytes + n_cols * elem_bytes + 4 * n_rows
    full_passes = 7                                  # pow r+w, mean r, mul r+w, mul-w r+w
    return full_passes * elems * elem_bytes + n_cols * elem_bytes + n_rows * elem_bytes * 3


# ---- 21.2: the cross-entropy kernel -------------------------------------------------------------

def ce_kernel_bytes(n_rows: int, n_cols: int, elem_bytes: int, n_ignored: int = 0, grad: bool = True,
                    target_bytes: int = 8) -> int:
    """HBM bytes of the course (and Liger) cross-entropy kernel over (n_rows, n_cols) logits.

    Every row reads its target (int64: 8 bytes). A non-ignored row reads its logits once in the first
    pass; with ``grad`` it reads them again in the second pass and writes the gradient over them; it
    writes one fp32 loss. An ignored row writes zeros over its logits when ``grad`` is set, and
    nothing else. The single extra load of ``x[y]`` per row is ignored.
    """
    row = n_cols * elem_bytes
    kept = n_rows - n_ignored
    per_kept = row * (3 if grad else 1) + 4
    per_ignored = row if grad else 0
    return n_rows * target_bytes + kept * per_kept + n_ignored * per_ignored


def eager_ce_bytes(n_rows: int, n_cols: int, elem_bytes: int) -> int:
    """HBM bytes of the usual eager loss ``F.cross_entropy(logits.float(), y)`` plus its backward.

    Model, per logit: ``.float()`` reads b and writes 4; ``log_softmax`` reads 4 and writes 4 (it
    saves its output); its backward reads the incoming gradient (4) and the saved output (4) and
    writes 4; the cast of the gradient back to the logits dtype reads 4 and writes b. Total
    ``2 * b + 24`` bytes per logit; targets and per-row values are ignored. A compiled or fused
    implementation moves fewer bytes; this is the unfused upper reference.
    """
    return n_rows * n_cols * (2 * elem_bytes + 24)


def program_columns(program_id: int, n_cols: int, block: int) -> list[tuple[int, int, int]]:
    """For a one-program-per-row kernel that loops over columns in blocks: (start, n_valid, n_masked)
    per loop iteration. The row a program owns is ``program_id``; the columns do not depend on it."""
    out = []
    for start in range(0, n_cols, block):
        valid = min(block, n_cols - start)
        out.append((start, valid, block - valid))
    return out


def row_element_offsets(program_id: int, row_stride: int, n_cols: int) -> tuple[int, int]:
    """First and last element offset (from the tensor's base pointer) a row program reads."""
    first = program_id * row_stride
    return first, first + n_cols - 1


def max_element_offset(n_rows: int, row_stride: int, n_cols: int) -> int:
    """Largest element offset any program computes: ``(n_rows - 1) * row_stride + n_cols - 1``."""
    return (n_rows - 1) * row_stride + n_cols - 1


def overflows_int32(n_rows: int, row_stride: int, n_cols: int) -> bool:
    """True if ``program_id * row_stride`` computed in int32 would wrap for some row.

    ``tl.program_id`` is int32; ``row * X_stride`` stays int32 when both are int32, so offsets above
    2**31 - 1 wrap to negative numbers and the kernel reads and writes the wrong memory. The fix in
    Liger (and here) is ``tl.program_id(0).to(tl.int64)``.
    """
    return max_element_offset(n_rows, row_stride, n_cols) > INT32_MAX


def liger_chunk_size(bt: int, v: int, h: int, chunk_mem_const: int = 1) -> int:
    """Rows per chunk in Liger's fused linear cross-entropy (v0.8.6, ``fused_linear_cross_entropy.py``).

        inc_factor = cdiv(V, chunk_mem_const * H)
        chunk_size = min(next_power_of_2(cdiv(BT, inc_factor)), BT)

    The aim: a chunk of logits (chunk_size x V) about as large as the hidden states (BT x H) times
    ``chunk_mem_const`` (default 1).
    """
    inc = cdiv(v, chunk_mem_const * h)
    return min(next_power_of_2(cdiv(bt, inc)), bt)


# ---- 21.4: measured time -> bandwidth -----------------------------------------------------------

def achieved_bandwidth(nbytes: float, seconds: float) -> float:
    """Bytes per second the kernel would have needed if it moved exactly ``nbytes``."""
    return nbytes / seconds


def roofline_fraction(nbytes: float, seconds: float, mem_bw: float) -> float:
    """Achieved bandwidth as a fraction of the GPU's datasheet bandwidth (1.0 = at the roof)."""
    return achieved_bandwidth(nbytes, seconds) / mem_bw
