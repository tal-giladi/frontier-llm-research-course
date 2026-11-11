"""Reference solution for lab 02.5 (FlashAttention-2, 3 and 4)."""

from __future__ import annotations

import math

import numpy as np
import torch

LOG2E = 1.0 / math.log(2.0)


# ---- TODO 1: the FlashAttention-2 forward loop -------------------------------------------------

def fa2_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_q: int, block_k: int,
                causal: bool = True, tau: float | None = None):
    n, d = q.shape
    scale = LOG2E / math.sqrt(d)                       # scores in base 2, as the kernels do
    o = torch.empty_like(q)
    lse = torch.empty(n, dtype=q.dtype)
    stats = {"tiles": 0, "rescales": 0, "row_updates": 0}
    for qs in range(0, n, block_q):                    # outer loop: query blocks (one thread block each)
        qe = min(qs + block_q, n)
        qi = q[qs:qe]
        m = torch.full((qe - qs,), -math.inf, dtype=q.dtype)    # running max (log2 units)
        l = torch.zeros(qe - qs, dtype=q.dtype)                  # running sum of 2^(s - m)
        acc = torch.zeros(qe - qs, d, dtype=q.dtype)             # un-normalised output
        k_end = qe if causal else n                    # causal: skip blocks entirely in the future
        for ks in range(0, k_end, block_k):            # inner loop: key/value blocks
            ke = min(ks + block_k, n)
            stats["tiles"] += 1
            s = (qi @ k[ks:ke].T) * scale
            if causal and ke - 1 > qs:                 # only blocks that cross the diagonal get a mask
                rows = torch.arange(qs, qe)[:, None]
                cols = torch.arange(ks, ke)[None, :]
                s = s.masked_fill(cols > rows, -math.inf)
            m_blk = s.max(dim=1).values
            m_new = torch.maximum(m, m_blk)
            first = torch.isinf(m)
            if tau is None:
                do = ~first                            # FA-2: rescale every row on every later block
            else:
                do = (~first) & (m_new - m > tau)      # FA-4: only when the max grew by more than tau
                m_new = torch.where(first | do, m_new, m)   # otherwise keep the stale max
            alpha = torch.exp2(m - m_new)
            alpha = torch.where(first, torch.zeros_like(alpha), alpha)
            p = torch.exp2(s - m_new[:, None])
            stats["rescales"] += int(do.sum())
            stats["row_updates"] += int((~first).sum())
            l = alpha * l + p.sum(dim=1)
            acc = alpha[:, None] * acc + p @ v[ks:ke]
            m = m_new
        o[qs:qe] = acc / l[:, None]                    # deferred normalisation: once, at the end
        lse[qs:qe] = (m + torch.log2(l)) / LOG2E       # store only the logsumexp (natural log)
    return o, lse, stats


# ---- TODO 2: HBM traffic of one forward pass ---------------------------------------------------

def hbm_bytes(variant: str, n: int, d: int, block_q: int, block_k: int, bytes_per: int = 2) -> float:
    stat = 4                                           # softmax statistics are fp32
    if variant == "standard":
        return bytes_per * (4 * n * d + 4 * n * n)
    if variant == "fa1":
        tc = math.ceil(n / block_k)
        return bytes_per * 2 * n * d + tc * (bytes_per * 3 * n * d + stat * 4 * n)
    if variant == "fa2":
        tr = math.ceil(n / block_q)
        return bytes_per * (2 * n * d + tr * 2 * n * d) + stat * n
    if variant == "compulsory":
        return bytes_per * 4 * n * d + stat * n
    raise ValueError(variant)


# ---- TODO 3: FLOPs and exponentials, the papers' convention ------------------------------------

def attention_flops(batch: int, heads: int, n: int, d: int, causal: bool, backward: bool = False) -> float:
    f = 4.0 * batch * heads * n * n * d
    if causal:
        f /= 2
    return 2.5 * f if backward else f


def exp_count(batch: int, heads: int, n: int, causal: bool) -> float:
    e = float(batch * heads * n * n)
    return e / 2 if causal else e


# ---- TODO 4: how long the exponentials take next to the matmuls --------------------------------

def exp_to_mma_ratio(mma_flops_per_s: float, exp_per_s: float, d: int) -> float:
    return mma_flops_per_s / (4.0 * d * exp_per_s)


def utilisation(achieved_flops_per_s: float, peak_flops_per_s: float) -> float:
    return achieved_flops_per_s / peak_flops_per_s


# ---- TODO 5: 2^x on FMA units -----------------------------------------------------------------

def fit_exp2_coeffs(degree: int, samples: int = 4096) -> np.ndarray:
    f = (np.arange(samples) + 0.5) / samples
    basis = np.stack([f ** i for i in range(1, degree + 1)], axis=1)
    w = 1.0 / np.exp2(f)                               # relative error
    sol, *_ = np.linalg.lstsq(basis * w[:, None], (np.exp2(f) - 1.0) * w, rcond=None)
    return np.concatenate([[1.0], sol])


def exp2_poly(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float32), np.float32(-127.0))
    xi = np.floor(x)
    f = (x - xi).astype(np.float32)
    p = np.full_like(f, np.float32(coeffs[-1]))
    for c in coeffs[-2::-1]:                           # Horner: one FMA per coefficient
        p = (p * f + np.float32(c)).astype(np.float32)
    return np.ldexp(p, xi.astype(np.int32)).astype(np.float32)


# ---- TODO 6: FP8 with block scaling and incoherent processing ----------------------------------

FP8_MAX = 448.0                                        # largest finite float8_e4m3fn value


def quantize_fp8(x: torch.Tensor, block_rows: int | None = None) -> torch.Tensor:
    x = x.to(torch.float64)
    if block_rows is None:
        groups = x.reshape(1, -1)
    else:
        groups = x.reshape(-1, block_rows * x.shape[-1])
    amax = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = FP8_MAX / amax
    q = (groups * scale).to(torch.float32).to(torch.float8_e4m3fn)
    return (q.to(torch.float64) / scale).reshape(x.shape)


def random_hadamard(d: int, seed: int = 0) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != d:
        raise ValueError("d must be a power of two")
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (d,), generator=g).to(torch.float64) * 2 - 1
    return (signs[:, None] * h) / math.sqrt(d)
