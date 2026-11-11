"""Which SDPA backend runs, is it correct, and how fast is it? (lab 02.5, GPU main path)

    # main path (H100 SXM or B200), not run in this build:
    python labs/module-02/lesson-05/sdpa_backends.py --device cuda --dtype bf16 \\
        --batch 4 --heads 16 --seq 4096 --head-dim 128 --hw H100-SXM --rounds 20 --fa4
    # the same harness on a CPU, tiny shapes (checks the script, says nothing about GPUs):
    python labs/module-02/lesson-05/sdpa_backends.py

Part 1 prints the environment (torch, CUDA, cuDNN, compute capability). Part 2 runs forward and
backward of `F.scaled_dot_product_attention` once per backend (math, flash, memory-efficient, cuDNN,
and FA4 through `torch.nn.attention.activate_flash_attention_impl("FA4")` with `--fa4`) and compares
output and gradients with a float32 math reference; unavailable backends are reported with the
reason. Part 3 profiles the DEFAULT call and prints its kernel names, which tell you which backend
PyTorch picked. Part 4 times forward+backward of every correct backend with interleaved rounds
(frontierlab.perf.timing), and reports TFLOP/s by the papers' convention (forward 4·N²·d per head,
halved when causal; backward 2.5× forward), utilisation of the dense peak, and the paired speed-up
of each backend over the default with a 95% interval.
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from frontierlab.labkit import load_target
from frontierlab.perf.profiling import profile_steps
from frontierlab.perf.roofline import HARDWARE
from frontierlab.perf.timing import interleaved, speedup

lab = load_target(str(Path(__file__).parent / "test_lab.py"))

BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,               # on CUDA: PyTorch's built-in FlashAttention-2
    "mem-efficient": SDPBackend.EFFICIENT_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


@contextlib.contextmanager
def fa4_active():
    """Swap the flash backend's kernels for FlashAttention-4 (needs `pip install flash-attn-4`)."""
    import torch.nn.attention as attn
    attn.activate_flash_attention_impl("FA4")
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            yield
    finally:
        attn.restore_flash_attention_impl()


def make_inputs(a, dev, dt, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    shape = (a.batch, a.heads, a.seq, a.head_dim)
    q, k, v = (torch.randn(shape, generator=g, device=dev, dtype=dt).requires_grad_() for _ in range(3))
    do = torch.randn(shape, generator=g, device=dev, dtype=dt)
    return q, k, v, do


def fwd_bwd(q, k, v, do, causal):
    q.grad = k.grad = v.grad = None
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out.backward(do)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--hw", default=None, help=f"datasheet entry for utilisation: {sorted(HARDWARE)}")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--fa4", action="store_true", help="also try FlashAttention-4 via activate_flash_attention_impl")
    a = ap.parse_args()
    dev = torch.device(a.device)
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    causal = not a.no_causal

    # ---- 1. environment ----------------------------------------------------------------------------
    print(f"1. torch {torch.__version__}, device {dev}", end="")
    if dev.type == "cuda":
        cap = torch.cuda.get_device_capability(dev)
        print(f", {torch.cuda.get_device_name(dev)}, compute capability {cap[0]}.{cap[1]}, "
              f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
    else:
        print(" (CPU: this run only checks the script; no GPU backend runs here)")
    print(f"   shape (B, H, N, d) = ({a.batch}, {a.heads}, {a.seq}, {a.head_dim}), {a.dtype}, causal={causal}")

    # ---- 2. correctness per backend ------------------------------------------------------------------
    q, k, v, do = make_inputs(a, dev, dt)
    qr, kr, vr = (t.detach().float().requires_grad_() for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        ref = fwd_bwd(qr, kr, vr, do.float(), causal).detach()
    ref_grads = [t.grad for t in (qr, kr, vr)]
    arms = dict(BACKENDS)
    if a.fa4:
        arms["FA4 (flash-attn-4)"] = "fa4"
    usable = {}
    print("\n2. correctness vs float32 math reference (max |diff|: output, dq, dk, dv)")
    for name, be in arms.items():
        ctx = fa4_active() if be == "fa4" else sdpa_kernel(be)
        try:
            with ctx:
                out = fwd_bwd(q, k, v, do, causal)
            errs = [(out.float() - ref).abs().max().item()] + [
                (t.grad.float() - r).abs().max().item() for t, r in zip((q, k, v), ref_grads)]
            print(f"   {name:<22} " + "  ".join(f"{e:.1e}" for e in errs))
            usable[name] = be
        except Exception as e:                                        # noqa: BLE001
            print(f"   {name:<22} not available: {str(e).splitlines()[0][:110]}")

    # ---- 3. what the default picks -------------------------------------------------------------------
    prof = profile_steps(lambda: fwd_bwd(q, k, v, do, causal), steps=1, warmup=2, device=a.device)
    key = (lambda e: e.self_device_time_total) if dev.type == "cuda" else (lambda e: e.self_cpu_time_total)
    rows = sorted((e for e in prof.key_averages() if e.key != "step"), key=key, reverse=True)[:6]
    print("\n3. default call: top operators/kernels (names show the backend: flash / cudnn / efficient / math)")
    for e in rows:
        print(f"   {key(e) / 1e3:9.3f} ms  {e.key[:100]}")

    # ---- 4. interleaved timing ---------------------------------------------------------------------------
    def runner(be):
        def run():
            ctx = fa4_active() if be == "fa4" else (sdpa_kernel(be) if be is not None else contextlib.nullcontext())
            with ctx:
                fwd_bwd(q, k, v, do, causal)
        return run
    fns = {"default": runner(None)}
    fns.update({n: runner(b) for n, b in usable.items() if n != "math" or a.seq <= 4096})
    res = interleaved(fns, warmup=3, rounds=a.rounds, device=a.device)
    flops = (lab.attention_flops(a.batch, a.heads, a.seq, a.head_dim, causal)
             + lab.attention_flops(a.batch, a.heads, a.seq, a.head_dim, causal, backward=True))
    hw = HARDWARE.get(a.hw) if a.hw else None
    print(f"\n4. forward+backward, {a.rounds} interleaved rounds after 3 warm-up "
          f"({flops / 1e9:.2f} GFLOP per call by the papers' convention)")
    for name, t in res.items():
        tf = flops / t.median
        util = f", {lab.utilisation(tf, hw.peak_flops):.0%} of {hw.name} dense peak" if hw else ""
        sp = "" if name == "default" else (lambda s: f", speed-up vs default {s['speedup']:.2f} "
                                                     f"[{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]")(speedup(res["default"], t))
        print(f"   {name:<22} {t}  -> {tf / 1e12:.3f} TFLOP/s{util}{sp}")


if __name__ == "__main__":
    main()
