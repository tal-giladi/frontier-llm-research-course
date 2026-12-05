"""Is the hand kernel worth it? Correctness gate, then an interleaved comparison (lesson 21.4).

Main path (Ampere-or-newer GPU; not run in this build, part of the Module 21 pilot):

    python labs/module-21/lesson-04/bench_kernels.py --device cuda --rows 8192 --vocab 32768 --dtype bf16 \
        --rounds 30 --hw H100-SXM --out runs/l214/result.json
    TORCH_LOGS="output_code" python labs/module-21/lesson-04/bench_kernels.py --device cuda --only compiled \
        --rounds 3 2> runs/l214/output_code.txt          # read the Triton that Inductor generated

Free CPU (interpreter): the correctness gate on a small shape and the statistics demo; no timings of
interpreted kernels unless you ask for them with --time-interpreter (and then they are labelled).

Arms, each one forward + backward of the mean cross-entropy over (rows, vocab) logits:
  eager     F.cross_entropy(logits.float(), y)                    (PyTorch, unfused)
  compiled  torch.compile of the same function                     (Inductor-generated Triton)
  course    frontierlab.kernels.cross_entropy.cross_entropy        (the course kernel, eager launch)
  course_op torch.compile(frontierlab.kernels.torchop.cross_entropy_op)   (triton_op + wrap_triton)
  liger     LigerCrossEntropyFunction, if liger-kernel==0.8.6 is installed
Every arm gets a fresh leaf copy of the same logits before each call (outside the timed region), so the
in-place arms do the same work every round.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import frontierlab.kernels  # noqa: F401  (before triton)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from frontierlab.kernels import INTERPRET, cost  # noqa: E402
from frontierlab.kernels.cross_entropy import ce_forward, cross_entropy  # noqa: E402
from frontierlab.kernels.reference import ce_reference  # noqa: E402
from frontierlab.kernels.torchop import cross_entropy_op  # noqa: E402
from frontierlab.perf.roofline import HARDWARE  # noqa: E402
from frontierlab.perf.timing import interleaved, speedup  # noqa: E402

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def eager_loss(z, y):
    return F.cross_entropy(z.float(), y)


def make_arms(compile_ok: bool):
    arms = {"eager": eager_loss, "course": lambda z, y: cross_entropy(z, y, inplace=True)}
    if compile_ok:
        arms["compiled"] = torch.compile(eager_loss)
        arms["course_op"] = torch.compile(cross_entropy_op)
    else:
        arms["course_op"] = cross_entropy_op            # eager call of the registered op (no compile on CPU here)
    try:
        from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
        arms["liger"] = lambda z, y: LigerCrossEntropyFunction.apply(z, y, None, -100)[0]
    except ImportError:
        pass
    return arms


def gate(arms, logits, y, dtype):
    """Loss and gradient of every arm against the float64 reference; relative errors."""
    ref_loss, ref_grad = ce_reference(logits, y)
    out = {}
    for name, fn in arms.items():
        z = logits.detach().clone().requires_grad_()
        loss = fn(z, y)
        loss.backward()
        lerr = abs(float(loss.detach()) - float(ref_loss)) / max(1.0, abs(float(ref_loss)))
        gerr = float((z.grad.double() - ref_grad).abs().max() / ref_grad.abs().max())
        gtol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dtype]
        out[name] = {"loss_err": lerr, "grad_err": gerr, "ok": lerr <= 1e-4 and gerr <= gtol}
        print(f"  {name:10s} loss err {lerr:.2e}  grad err {gerr:.2e}  {'PASS' if out[name]['ok'] else 'FAIL'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() and not INTERPRET else "cpu")
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--dtype", default=None, choices=list(DTYPES))
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--hw", default="H100-SXM", choices=list(HARDWARE))
    ap.add_argument("--only", default=None, help="run one arm (e.g. compiled, for TORCH_LOGS=output_code)")
    ap.add_argument("--time-interpreter", action="store_true", help="CPU only: time the interpreted kernel anyway")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gpu = args.device == "cuda"
    rows = args.rows or (8192 if gpu else 64)
    vocab = args.vocab or (32768 if gpu else 1000)
    dtype = DTYPES[args.dtype or ("bf16" if gpu else "fp32")]
    torch.manual_seed(0)
    logits = (torch.randn(rows, vocab, device=args.device) * 2).to(dtype)
    y = torch.randint(0, vocab, (rows,), device=args.device)
    y[: rows // 8] = -100                                   # some padding, as in real batches

    arms = make_arms(compile_ok=gpu)
    if args.only:
        arms = {args.only: arms[args.only]}
    print(f"device {args.device}, logits ({rows}, {vocab}) {dtype}, interpreter={INTERPRET}, torch {torch.__version__}")
    print("1. Correctness gate (float64 reference):")
    g = gate(arms, logits, y, dtype)
    if not all(v["ok"] for v in g.values()):
        print("   a failing arm is excluded from timing")
        arms = {k: v for k, v in arms.items() if g[k]["ok"]}

    result = {"rows": rows, "vocab": vocab, "dtype": str(dtype), "gate": g}
    if not gpu and not args.time_interpreter:
        print("\n2. Timing skipped: on a CPU the Triton arms run in the interpreter (Python + NumPy, one program\n"
              "   at a time). Their times say nothing about a GPU. Run with --device cuda on an Ampere+ GPU.")
    else:
        if not gpu:
            print("\n2. Timing (INTERPRETER, CPU) - labelled meaningless for GPU decisions:")
        else:
            print(f"\n2. Interleaved timing: {args.warmup} warm-up rounds, {args.rounds} rounds, forward + backward")
        bufs = {}

        def setup():
            for k in arms:
                bufs[k] = logits.detach().clone().requires_grad_()

        def make(k, fn):
            return lambda: fn(bufs[k], y).backward()

        res = interleaved({k: make(k, fn) for k, fn in arms.items()}, warmup=args.warmup, rounds=args.rounds,
                          device=args.device, setup=setup)
        for k, t in res.items():
            print(f"  {k:10s} {t}")
        for base in ("eager", "compiled"):
            if base in res:
                for k in res:
                    if k != base:
                        s = speedup(res[base], res[k])
                        print(f"  {k} over {base}: {s['speedup']:.2f}x, 95% CI [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]")
                        result[f"{k}_over_{base}"] = s
        result["median_s"] = {k: t.median for k, t in res.items()}

        # the kernel alone, in place on a preallocated buffer: achieved bandwidth vs the roofline
        if "course" in arms:
            buf = logits.clone()
            kres = interleaved({"kernel": lambda: ce_forward(buf, y)}, warmup=args.warmup, rounds=args.rounds,
                               device=args.device, setup=lambda: buf.copy_(logits))
            t = kres["kernel"].median
            nbytes = cost.ce_kernel_bytes(rows, vocab, logits.element_size(), n_ignored=rows // 8)
            hw = HARDWARE[args.hw]
            print(f"\n3. Course kernel alone: median {t * 1e3:.3f} ms; {nbytes / 1e9:.3f} GB -> "
                  f"{nbytes / t / 1e9:.0f} GB/s = {nbytes / t / hw.mem_bw:.0%} of {hw.name}'s {hw.mem_bw / 1e12:.2f} TB/s "
                  f"(roofline {nbytes / hw.mem_bw * 1e3:.3f} ms)")
            result["kernel_median_s"], result["kernel_bytes"] = t, nbytes

        if gpu:
            import triton.testing
            print("\n4. For contrast, triton.testing.do_bench (mean of non-interleaved runs, L2 flushed, CUDA events):")
            for k, fn in arms.items():
                z = logits.detach().clone().requires_grad_()
                ms = triton.testing.do_bench(lambda: fn(z, y).backward(), grad_to_none=[z])
                print(f"  {k:10s} {ms:.3f} ms (mean)")
                result.setdefault("do_bench_ms", {})[k] = ms
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, default=str))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("runs/l214/inductor_cache").resolve()))
    main()
