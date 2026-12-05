"""Reference solution for lab 21.2."""

from __future__ import annotations

import math


def program_reads(program_id: int, x_stride: int, n_cols: int, block: int) -> list[tuple[int, int]]:
    base = program_id * x_stride
    return [(base + start, min(block, n_cols - start)) for start in range(0, n_cols, block)]


def kernel_hbm_bytes(n_rows: int, n_cols: int, elem_bytes: int, n_ignored: int = 0, grad: bool = True) -> int:
    row = n_cols * elem_bytes
    kept = n_rows - n_ignored
    return 8 * n_rows + kept * (row * (3 if grad else 1) + 4) + n_ignored * (row if grad else 0)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def liger_chunk_size(bt: int, v: int, h: int, chunk_mem_const: int = 1) -> int:
    inc_factor = -(-v // (chunk_mem_const * h))
    return min(_next_pow2(-(-bt // inc_factor)), bt)


def online_lse(row: list[float], block: int) -> list[tuple[float, float]]:
    m, d, out = -math.inf, 0.0, []
    for s in range(0, len(row), block):
        x = row[s:s + block]
        m_new = max(m, max(x))
        d = d * math.exp(m - m_new) + sum(math.exp(v - m_new) for v in x)
        m = m_new
        out.append((m, d))
    return out


def gradient_row(row: list[float], target: int, n_non_ignore: int) -> list[float]:
    m = max(row)
    d = sum(math.exp(v - m) for v in row)
    return [(math.exp(v - m) / d - (1.0 if j == target else 0.0)) / n_non_ignore for j, v in enumerate(row)]
