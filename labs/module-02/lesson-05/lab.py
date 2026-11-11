"""Lab 02.5 — FlashAttention-2, 3 and 4. Fill in the TODOs; run `pytest labs/module-02/lesson-05` to check.

Everything here runs on a CPU. It rebuilds the algorithmic ideas of the three kernels in plain PyTorch
and NumPy (not their speed): the FlashAttention-2 loop order with deferred normalisation and causal
block skipping (TODO 1), FlashAttention-4's conditional rescaling (TODO 1, ``tau``) and software 2^x
(TODO 5), FlashAttention-3's FP8 block quantisation and random Hadamard rotation (TODO 6), and the
byte, FLOP and exponential counts that explain why each version exists (TODOs 2-4).
"""

from __future__ import annotations

import math

import numpy as np
import torch

LOG2E = 1.0 / math.log(2.0)
FP8_MAX = 448.0                                        # largest finite float8_e4m3fn value


def fa2_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_q: int, block_k: int,
                causal: bool = True, tau: float | None = None):
    """Exact attention for ONE head, FlashAttention-2 style.

    q, k, v: (N, d) tensors (float64 in the tests). Scores in base 2, as the kernels compute them:
    s = (q kᵀ) · log2(e) / sqrt(d); probabilities 2^(s - m).
    Outer loop over query blocks of ``block_q`` rows; inner loop over key/value blocks of ``block_k``
    rows. Per query row keep a running max m, a running sum l and an UN-normalised accumulator; divide
    by l once, after the inner loop. With ``causal``, end the inner loop at the query block's last row
    and apply the mask only to blocks that cross the diagonal.

    ``tau=None``: FlashAttention-2. Every row is multiplied by 2^(m_old - m_new) on every block after
    its first. ``tau`` a number: FlashAttention-4's conditional rescaling. Rescale a row only when its
    max grew by more than ``tau`` (log2 units); otherwise keep the old (stale) max for that row.

    Returns ``(o, lse, stats)``: o (N, d); lse (N,) the natural-log logsumexp of the scaled scores
    q kᵀ / sqrt(d); stats a dict with "tiles" (score tiles computed), "rescales" (row rescales
    executed) and "row_updates" (row updates after each row's first block, i.e. what FA-2 executes).
    """
    raise NotImplementedError("TODO 1: the FlashAttention-2 forward loop (with the tau option)")


def hbm_bytes(variant: str, n: int, d: int, block_q: int, block_k: int, bytes_per: int = 2) -> float:
    """HBM bytes of one forward pass for ONE head, if nothing is served from cache.

    Q, K, V, O, S, P use ``bytes_per`` bytes per element; softmax statistics (m, l, L) use 4.
    "standard":   read Q, K; write S (N×N); read S, write P; read P and V; write O.
    "fa1":        outer loop over T_c = ceil(N / block_k) key/value blocks: K and V read once; on every
                  outer iteration all of Q, O, l, m are read and O, l, m written (FlashAttention, Alg. 1).
    "fa2":        outer loop over T_r = ceil(N / block_q) query blocks: Q read once; every query block
                  reads all of K and V; O and the logsumexp L written once.
    "compulsory": the floor any exact kernel needs: Q, K, V read once, O and L written once.
    """
    raise NotImplementedError("TODO 2: HBM bytes per variant")


def attention_flops(batch: int, heads: int, n: int, d: int, causal: bool, backward: bool = False) -> float:
    """The FlashAttention papers' convention: forward 4·N²·d per head (QKᵀ and PV), halved when causal;
    backward 2.5 × forward (5 matmuls instead of 2)."""
    raise NotImplementedError("TODO 3a: attention FLOPs")


def exp_count(batch: int, heads: int, n: int, causal: bool) -> float:
    """Exponentials in one forward pass: one per score that is computed (halved when causal)."""
    raise NotImplementedError("TODO 3b: exponentials per forward pass")


def exp_to_mma_ratio(mma_flops_per_s: float, exp_per_s: float, d: int) -> float:
    """Time the exponential unit needs ÷ time the tensor cores need, per score (4·d matmul FLOPs and
    one exponential per score)."""
    raise NotImplementedError("TODO 4a: exponential vs matmul time")


def utilisation(achieved_flops_per_s: float, peak_flops_per_s: float) -> float:
    """Achieved ÷ dense peak."""
    raise NotImplementedError("TODO 4b: utilisation")


def fit_exp2_coeffs(degree: int, samples: int = 4096) -> np.ndarray:
    """Coefficients c (lowest power first, c[0] = 1) of a polynomial p(f) ≈ 2^f on [0, 1).
    Least squares on the relative error is enough (the paper uses minimax coefficients from Sollya)."""
    raise NotImplementedError("TODO 5a: fit the 2^f polynomial")


def exp2_poly(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """2^x in float32 the way FlashAttention-4 does it on FMA units: clamp x to at least -127, split
    x = floor(x) + f, evaluate p(f) with Horner's rule in float32, then put floor(x) into the exponent
    (``np.ldexp``)."""
    raise NotImplementedError("TODO 5b: software 2^x")


def quantize_fp8(x: torch.Tensor, block_rows: int | None = None) -> torch.Tensor:
    """Round-trip ``x`` (rows, d) through float8_e4m3fn and back to float64.

    ``block_rows=None``: one scale for the whole tensor (per-tensor). Otherwise one scale per group of
    ``block_rows`` consecutive rows (FlashAttention-3's block quantisation). Scale = 448 / amax of the
    group, so the largest element maps to the largest e4m3 value.
    """
    raise NotImplementedError("TODO 6a: FP8 round trip with per-tensor or per-block scales")


def random_hadamard(d: int, seed: int = 0) -> torch.Tensor:
    """An orthogonal (d, d) float64 matrix M = diag(random ±1) · H / sqrt(d), with H the Sylvester
    Hadamard matrix (d a power of two). Then (QM)(KM)ᵀ = QKᵀ."""
    raise NotImplementedError("TODO 6b: random Hadamard rotation")
