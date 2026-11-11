import math

import numpy as np
import pytest
import torch

from frontierlab.labkit import load_target

lab = load_target(__file__)


def naive(q, k, v, causal):
    n, d = q.shape
    s = q @ k.T / math.sqrt(d)
    if causal:
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -math.inf)
    return torch.softmax(s, -1) @ v, torch.logsumexp(s, -1)


def qkv(n=200, d=16, seed=0, spread=1.0):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(n, d, generator=g, dtype=torch.float64) for _ in range(3))
    return q * spread, k, v


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("blocks", [(32, 48), (64, 64), (200, 7)])
def test_fa2_matches_naive(causal, blocks):
    q, k, v = qkv()
    o, lse, _ = lab.fa2_forward(q, k, v, *blocks, causal=causal)
    o_ref, lse_ref = naive(q, k, v, causal)
    assert torch.allclose(o, o_ref, atol=1e-12, rtol=0)
    assert torch.allclose(lse, lse_ref, atol=1e-12, rtol=0)


def test_causal_skips_future_blocks():
    q, k, v = qkv(n=256)
    _, _, causal = lab.fa2_forward(q, k, v, 64, 64, causal=True)
    _, _, full = lab.fa2_forward(q, k, v, 64, 64, causal=False)
    assert full["tiles"] == 16 and causal["tiles"] == 10           # 4 + 3 + 2 + 1 blocks below the diagonal


@pytest.mark.parametrize("causal", [True, False])
def test_conditional_rescaling_is_exact_and_skips_work(causal):
    q, k, v = qkv(n=256, spread=6.0, seed=1)                       # spread makes the running max move
    o_ref, lse_ref = naive(q, k, v, causal)
    _, _, fa2 = lab.fa2_forward(q, k, v, 32, 32, causal=causal, tau=None)
    assert fa2["rescales"] == fa2["row_updates"] > 0
    counts = []
    for tau in (0.0, 8.0):
        o, lse, st = lab.fa2_forward(q, k, v, 32, 32, causal=causal, tau=tau)
        assert torch.allclose(o, o_ref, atol=1e-12, rtol=0)
        assert torch.allclose(lse, lse_ref, atol=1e-12, rtol=0)
        counts.append(st["rescales"])
    assert fa2["rescales"] > counts[0] >= counts[1]


def test_hbm_bytes():
    n, d = 4096, 128
    assert lab.hbm_bytes("standard", n, d, 128, 128) == 2 * (4 * n * d + 4 * n * n)
    assert lab.hbm_bytes("compulsory", n, d, 128, 128) == 2 * 4 * n * d + 4 * n
    assert lab.hbm_bytes("fa2", n, d, 128, 128) == 2 * (2 * n * d + 32 * 2 * n * d) + 4 * n
    assert lab.hbm_bytes("fa1", n, d, 128, 128) == 2 * 2 * n * d + 32 * (2 * 3 * n * d + 4 * 4 * n)
    assert lab.hbm_bytes("fa2", 1000, 64, 128, 64, bytes_per=4) == 4 * (2 * 1000 * 64 + 8 * 2 * 1000 * 64) + 4 * 1000
    order = [lab.hbm_bytes(x, n, d, 128, 128) for x in ("compulsory", "fa2", "fa1", "standard")]
    assert order == sorted(order)


def test_flops_and_exps():
    assert lab.attention_flops(1, 1, 4, 2, causal=False) == 4 * 16 * 2
    assert lab.attention_flops(2, 16, 8192, 128, causal=True) == pytest.approx(4 * 2 * 16 * 8192**2 * 128 / 2)
    assert lab.attention_flops(1, 1, 1024, 64, causal=False, backward=True) == pytest.approx(2.5 * 4 * 1024**2 * 64)
    assert lab.exp_count(1, 2, 10, causal=False) == 200
    assert lab.exp_count(1, 2, 10, causal=True) == 100


def test_exp_vs_mma():
    h100 = lab.exp_to_mma_ratio(989e12, 16 * 132 * 1.83e9, 128)   # FlashAttention-3 paper section 3.1: "50%"
    b200 = lab.exp_to_mma_ratio(2.25e15, 16 * 148 * 1.85e9, 128)   # FlashAttention-4 paper Table 1: equal
    assert h100 == pytest.approx(0.50, abs=0.01)
    assert b200 == pytest.approx(1.00, abs=0.01)
    assert lab.exp_to_mma_ratio(1.0, 1.0, 64) == pytest.approx(2 * lab.exp_to_mma_ratio(1.0, 1.0, 128))
    assert lab.utilisation(740e12, 989e12) == pytest.approx(0.748, abs=1e-3)


def test_exp2_polynomial():
    x = np.random.default_rng(0).uniform(-40, 0, 200_000).astype(np.float32)
    ref = np.exp2(x.astype(np.float64))
    for degree, bound in ((3, 3e-4), (5, 1e-6)):
        c = lab.fit_exp2_coeffs(degree)
        assert len(c) == degree + 1 and c[0] == 1.0
        y = lab.exp2_poly(x, c)
        assert y.dtype == np.float32
        assert np.max(np.abs(y - ref) / ref) < bound
    assert lab.exp2_poly(np.array([3.0], np.float32), lab.fit_exp2_coeffs(3))[0] == pytest.approx(8.0, rel=1e-3)
    assert np.all(lab.exp2_poly(np.array([-500.0], np.float32), lab.fit_exp2_coeffs(3)) >= 0)


def test_fp8_and_hadamard():
    m = lab.random_hadamard(64, seed=3)
    assert m.dtype == torch.float64 and m.shape == (64, 64)
    assert torch.allclose(m @ m.T, torch.eye(64, dtype=torch.float64), atol=1e-12)
    assert not torch.allclose(m, lab.random_hadamard(64, seed=4))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(256, 64, generator=g, dtype=torch.float64)
    y = lab.quantize_fp8(x)
    assert y.dtype == torch.float64 and y.shape == x.shape
    assert (y - x).abs().max() <= x.abs().max() / 16                 # e4m3 has 3 mantissa bits
    x[:64] *= 1e-5                          # one block far smaller than the rest: per-tensor scaling flushes it
    rel = lambda y: ((y[:64] - x[:64]).norm() / x[:64].norm()).item()    # noqa: E731
    assert rel(lab.quantize_fp8(x, block_rows=64)) < 0.1 < rel(lab.quantize_fp8(x))
