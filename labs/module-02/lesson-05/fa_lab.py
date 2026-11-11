"""FlashAttention-2, 3 and 4 on a CPU: the algorithms, the counts and the claims (lab 02.5).

    python labs/module-02/lesson-05/fa_lab.py                       # your lab.py
    LAB_TARGET=solution python labs/module-02/lesson-05/fa_lab.py   # the reference

Part 1 checks your FlashAttention-2 loop against naive attention and counts the tiles causal masking
skips. Part 2 counts HBM bytes per variant and compares intensities with each GPU's ridge point.
Part 3 counts how many rescales FlashAttention-4's conditional rescaling skips. Part 4 compares
exponential time with matmul time per GPU and turns published TFLOP/s into utilisation, including
what the FLOP-counting convention does to a headline number. Part 5 measures the accuracy of a
software 2^x. Part 6 emulates FP8 attention with per-tensor and block scales, with and without a
random Hadamard rotation, on the FlashAttention-3 paper's outlier distribution.

Nothing here measures kernel speed: a CPU cannot. GPU timing is `sdpa_backends.py` (main path).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from frontierlab.labkit import load_target
from frontierlab.perf.roofline import HARDWARE

lab = load_target(str(Path(__file__).parent / "test_lab.py"))

# Exponential (MUFU) throughput: 16 ops/clock/SM on Hopper and B200, 32 on B300 (FlashAttention-3
# paper section 3.1; FlashAttention-4 paper section 2). exp/s = ops/clock/SM × SMs × clock. The what-if
# row doubles MUFU only; it is not a B300 datasheet (its tensor-core peak is not taken from a source).
EXP_RATE = {
    "H100-SXM": 16 * 132 * 1.83e9,     # FA-3 paper: "3.9 TFLOPS of special functions"
    "B200": 16 * 148 * 1.85e9,         # FA-4 paper: 148 SMs, 1850 MHz
    "what-if: B200 tensor cores, 2x MUFU": 32 * 148 * 1.85e9,
}
MMA_RATE = {"H100-SXM": 989e12, "B200": 2.25e15, "what-if: B200 tensor cores, 2x MUFU": 2.25e15}

# Published claims: (what, achieved FLOP/s, dense peak FLOP/s used for utilisation, source)
CLAIMS = [
    ("FA-2 fwd+bwd kernel, A100 80GB SXM4, BF16/FP16", 230e12, 312e12, "FA-2 paper sec. 4: up to 230 TFLOPs/s, 73%"),
    ("FA-2 end-to-end GPT3-2.7B 8k, 8xA100", 225e12, 312e12, "FA-2 paper Table 1: 225 TFLOPs/s, 72% MFU"),
    ("FA-2 unchanged on H100 SXM5", 335e12, 989e12, "FA-2 paper sec. 4.1: up to 335 TFLOPs/s"),
    ("FA-3 FP16 fwd, H100 SXM5", 740e12, 989e12, "FA-3 abstract: 740 TFLOPs/s, 75%"),
    ("FA-3 FP8 fwd, H100 SXM5 (FP8 dense peak 1,979)", 1.2e15, 1979e12, "FA-3 abstract: close to 1.2 PFLOPs/s"),
    ("FA-4 fwd, B200, BF16", 1613e12, 2.25e15, "FA-4 abstract: 1613 TFLOPs/s, 71%"),
]


def naive(q, k, v, causal):
    n, d = q.shape
    s = q @ k.T / math.sqrt(d)
    if causal:
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), 1), -math.inf)
    return torch.softmax(s, -1) @ v, torch.logsumexp(s, -1)


def outliers(shape, g):
    """FlashAttention-3 paper section 4.3: N(0, 1) + N(0, 100) · Bernoulli(0.001)."""
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    mask = (torch.rand(shape, generator=g, dtype=torch.float64) < 0.001).to(torch.float64)
    return x + 10.0 * torch.randn(shape, generator=g, dtype=torch.float64) * mask


def megatron_flops_per_seq(params, layers, hidden, seq, halve_causal):
    """The FA-2 paper's end-to-end convention (Megatron-LM): 6·seq·params + 12·layers·hidden·seq².
    The paper does not halve the attention term for the causal mask."""
    attn = 12 * layers * hidden * seq ** 2
    return 6 * seq * params + (attn / 2 if halve_causal else attn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=1024, help="sequence length for parts 1 and 3")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.perf_counter()
    print(f"torch {torch.__version__}, numpy {np.__version__}, threads {torch.get_num_threads()}")
    g = torch.Generator().manual_seed(a.seed)

    # ---- 1. correctness of the FlashAttention-2 loop ------------------------------------------
    n, d = a.seq, 64
    q, k, v = (torch.randn(n, d, generator=g, dtype=torch.float64) for _ in range(3))
    print(f"\n1. FA-2 forward loop vs naive attention (float64, N={n}, d={d}, blocks 128x128)")
    for causal in (False, True):
        o, lse, st = lab.fa2_forward(q, k, v, 128, 128, causal=causal)
        o_ref, lse_ref = naive(q, k, v, causal)
        print(f"   causal={causal!s:5}: max|O diff| {(o - o_ref).abs().max().item():.1e}, "
              f"max|LSE diff| {(lse - lse_ref).abs().max().item():.1e}, tiles computed {st['tiles']}")

    # ---- 2. HBM bytes per variant ---------------------------------------------------------------
    print("\n2. HBM bytes of one forward pass, ONE head, d=128, bf16, blocks 128x128 (no cache reuse)")
    print(f"   {'N':>6} {'standard':>11} {'FA-1':>11} {'FA-2':>11} {'floor':>11}   intensity FA-2 / floor (FLOP/B)")
    for n_ in (1024, 4096, 16384):
        b = {x: lab.hbm_bytes(x, n_, 128, 128, 128) for x in ("standard", "fa1", "fa2", "compulsory")}
        f = lab.attention_flops(1, 1, n_, 128, causal=False)
        print(f"   {n_:>6} " + " ".join(f"{b[x] / 1e6:>8.1f} MB" for x in ("standard", "fa1", "fa2", "compulsory"))
              + f"   {f / b['fa2']:>6.0f} / {f / b['compulsory']:>6.0f}")
    print("   ridge points (dense BF16 peak / HBM bandwidth): "
          + ", ".join(f"{h} {HARDWARE[h].ridge:.0f}" for h in ("A100-SXM-80GB", "H100-SXM", "B200")))

    # ---- 3. conditional rescaling ---------------------------------------------------------------
    n3 = max(a.seq, 512)
    q3, k3, v3 = (torch.randn(n3, 64, generator=g, dtype=torch.float64) for _ in range(3))
    q3 = q3 * 3.0                                          # wider score spread, so the running max moves
    o_ref, _ = naive(q3, k3, v3, True)
    print(f"\n3. Row rescales of the output accumulator (causal, N={n3}, d=64, blocks 128x128)")
    for tau, name in ((None, "FA-2: always"), (0.0, "only if max grew (tau=0)"), (8.0, "FA-4 (tau=8)")):
        o, _, st = lab.fa2_forward(q3, k3, v3, 128, 128, causal=True, tau=tau)
        print(f"   {name:<26} rescales {st['rescales']:>6} of {st['row_updates']:>6} "
              f"({st['rescales'] / st['row_updates']:6.1%}), max|O diff| {(o - o_ref).abs().max().item():.1e}")

    # ---- 4. exponentials vs matmuls, and utilisation of published claims -----------------------
    print("\n4a. exp time / matmul time per score tile (one exp and 4*d matmul FLOPs per score)")
    for hw in EXP_RATE:
        r = [lab.exp_to_mma_ratio(MMA_RATE[hw], EXP_RATE[hw], dd) for dd in (64, 128)]
        print(f"   {hw:<38} exp {EXP_RATE[hw] / 1e12:4.1f} T/s   d=64: {r[0]:4.2f}   d=128: {r[1]:4.2f}")
    print("\n4b. published throughput as utilisation of the dense peak")
    for what, ach, peak, src in CLAIMS:
        print(f"   {lab.utilisation(ach, peak):6.1%}  {what:<52} [{src}]")
    full = megatron_flops_per_seq(2.7e9, 32, 2560, 8192, halve_causal=False)
    half = megatron_flops_per_seq(2.7e9, 32, 2560, 8192, halve_causal=True)
    print(f"   GPT3-2.7B, 8k: attention term not halved -> 225 TFLOP/s ({lab.utilisation(225e12, 312e12):.0%} MFU); "
          f"halved for the causal mask -> {225 * half / full:.0f} TFLOP/s "
          f"({lab.utilisation(225e12 * half / full, 312e12):.0%} MFU) for the same step time")

    # ---- 5. software 2^x --------------------------------------------------------------------------
    print("\n5. 2^x by Cody-Waite range reduction + polynomial (float32), vs float64")
    rng = np.random.default_rng(a.seed)
    x01 = rng.uniform(0, 1, 1_000_000).astype(np.float32)
    xneg = rng.uniform(-60, 0, 1_000_000).astype(np.float32)
    def bf16_bits(y):
        return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(torch.bfloat16).view(torch.int16).to(torch.int32)
    hw01 = np.exp2(x01)                                   # the CPU's float32 exp2 stands in for MUFU.EX2
    for deg in (3, 4, 5):
        c = lab.fit_exp2_coeffs(deg)
        y01, yneg = lab.exp2_poly(x01, c), lab.exp2_poly(xneg, c)
        rel01 = np.abs(y01 - np.exp2(x01.astype(np.float64))) / np.exp2(x01.astype(np.float64))
        relneg = np.abs(yneg - np.exp2(xneg.astype(np.float64))) / np.exp2(xneg.astype(np.float64))
        ulp = (bf16_bits(y01) - bf16_bits(hw01)).abs()
        print(f"   degree {deg}: fp32 max rel err [0,1) {rel01.max():.2e} (mean {rel01.mean():.2e}), [-60,0) "
              f"{relneg.max():.2e}; after bf16 rounding: same as float32 exp2 {(ulp == 0).float().mean().item():.2%}, "
              f"within 1 ULP {(ulp <= 1).float().mean().item():.2%}")
    rel_hw = np.abs(hw01 - np.exp2(x01.astype(np.float64))) / np.exp2(x01.astype(np.float64))
    print(f"   float32 np.exp2 itself: max rel err {rel_hw.max():.2e}")

    # ---- 6. FP8 attention accuracy ----------------------------------------------------------------
    h6, n6, d6 = 4, 1024, 128
    q6, k6, v6 = (outliers((h6, n6, d6), g) for _ in range(3))
    def attn(qq, kk, vv, p_fp8=False):
        p = torch.softmax(qq @ kk.transpose(-1, -2) / math.sqrt(d6), -1)
        if p_fp8:
            p = p.to(torch.float32).to(torch.float8_e4m3fn).to(torch.float64)
        return p @ vv
    ref = attn(q6, k6, v6)
    def rmse(o):
        return (o - ref).pow(2).mean().sqrt().item()
    def quant(x, blk):
        return torch.stack([lab.quantize_fp8(xi, blk) for xi in x])
    m = lab.random_hadamard(d6, seed=a.seed)
    print(f"\n6. FP8 (e4m3) attention, RMSE vs float64 (H={h6}, N={n6}, d={d6}, FA-3 outlier distribution; emulation)")
    bf = rmse(attn(*(t.to(torch.bfloat16).to(torch.float64) for t in (q6, k6, v6))))
    print(f"   bf16 inputs (reference point)                      {bf:.2e}")
    rows = []
    for name, blk, had in (("per-tensor scale", None, False), ("block scale (128 rows)", 128, False),
                           ("per-tensor + Hadamard", None, True), ("block + Hadamard (FA-3)", 128, True)):
        qq, kk = (q6 @ m, k6 @ m) if had else (q6, k6)
        qq, kk, vv = quant(qq, blk), quant(kk, blk), quant(v6, blk)
        rows.append((name, rmse(attn(qq, kk, vv)), rmse(attn(qq, kk, vv, p_fp8=True))))
    for name, e, ep in rows:
        print(f"   {name:<26} Q,K,V in fp8: {e:.2e}   and P in fp8 too: {ep:.2e}")
    print(f"   per-tensor / FA-3-style ratio (Q,K,V only): {rows[0][1] / rows[3][1]:.2f}x")
    print(f"\nruntime {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
