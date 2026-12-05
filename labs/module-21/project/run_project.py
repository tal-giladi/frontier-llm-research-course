"""Module 21 project runner: verify, review, measure.

    python labs/module-21/project/run_project.py                 # harness on your soft-capped kernel (lab.py)
    LAB_TARGET=solution python labs/module-21/project/run_project.py
    python labs/module-21/project/run_project.py --review        # the debugging task: the PR in pr_softcap.py
    python labs/module-21/project/run_project.py --measure --device cuda --rows 8192 --vocab 32768 \
        --dtype bf16 --rounds 30 --hw H100-SXM --out runs/m21/result.json     # main path (GPU, Ampere+)

--measure is the main path: not run in this build, part of the Module 21 pilot. On a CPU it runs the
correctness gate only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import frontierlab.kernels  # noqa: F401  (before triton)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from frontierlab.kernels import INTERPRET, cost  # noqa: E402
from frontierlab.kernels.harness import Case, all_ok, ce_cases, check_ce, report  # noqa: E402
from frontierlab.kernels.reference import ce_reference  # noqa: E402
from frontierlab.labkit import load_target  # noqa: E402
from frontierlab.perf.roofline import HARDWARE  # noqa: E402
from frontierlab.perf.timing import interleaved, speedup  # noqa: E402

HERE = Path(__file__).parent


def softcap_cases(c: float, block: int = 64):
    cases = ce_cases(block=block, softcap=c)
    cases.append(Case(f"logits ~ 40 N(0,1) (cap c = {c:g} binds)", 6, 2 * block + 3, scale=40.0, kw={"softcap": c}))
    return cases


def verify(fn, caps=(30.0, 5.0), block=64) -> bool:
    ok = True
    for c in caps:
        rows = check_ce(lambda *a, **k: fn(*a, **k, block=block), softcap_cases(c, block))
        print(f"\n=== softcap c = {c:g}: {'PASS' if all_ok(rows) else 'FAIL'}")
        print(report(rows))
        ok &= all_ok(rows)
    return ok


def measure(args, fn):
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    gpu = args.device == "cuda"
    rows, vocab = args.rows or (8192 if gpu else 64), args.vocab or (32768 if gpu else 1000)
    dtype = dtypes[args.dtype or ("bf16" if gpu else "fp32")]
    c = args.softcap
    torch.manual_seed(0)
    logits = (torch.randn(rows, vocab, device=args.device) * 8).to(dtype)
    y = torch.randint(0, vocab, (rows,), device=args.device)
    y[: rows // 8] = -100

    def eager(z, t):
        return F.cross_entropy((c * torch.tanh(z.float() / c)), t)

    arms = {"eager": lambda z, t: eager(z, t), "kernel": lambda z, t: _KernelCE.apply(z, t, fn, c)}
    if gpu:
        arms["compiled"] = torch.compile(eager)
        try:
            from liger_kernel.ops.cross_entropy import LigerCrossEntropyFunction
            arms["liger"] = lambda z, t: LigerCrossEntropyFunction.apply(z, t, None, -100, 0.0, 0.0, "mean", c)[0]
        except ImportError:
            print("liger-kernel not installed: pip install liger-kernel==0.8.6 for the Liger arm")
    print(f"device {args.device}, logits ({rows}, {vocab}) {dtype}, softcap {c}, interpreter={INTERPRET}")
    ref_loss, ref_grad = ce_reference(logits, y, softcap=c)
    gate = {}
    for k, f in arms.items():
        z = logits.detach().clone().requires_grad_()
        loss = f(z, y)
        loss.backward()
        le = abs(float(loss.detach()) - float(ref_loss)) / max(1.0, abs(float(ref_loss)))
        ge = float((z.grad.double() - ref_grad).abs().max() / ref_grad.abs().max())
        gate[k] = {"loss_err": le, "grad_err": ge}
        print(f"  gate {k:9s} loss err {le:.2e}  grad err {ge:.2e}")
    result = {"rows": rows, "vocab": vocab, "dtype": str(dtype), "softcap": c, "gate": gate}
    if not gpu:
        print("timing skipped on CPU: interpreted kernels have meaningless times")
    else:
        bufs = {}

        def setup():
            for k in arms:
                bufs[k] = logits.detach().clone().requires_grad_()

        res = interleaved({k: (lambda k=k, f=f: f(bufs[k], y).backward()) for k, f in arms.items()},
                          warmup=args.warmup, rounds=args.rounds, device="cuda", setup=setup)
        for k, t in res.items():
            print(f"  {k:9s} {t}")
        for base in ("eager", "compiled"):
            if base in res:
                for k in res:
                    if k != base:
                        s = speedup(res[base], res[k])
                        print(f"  {k} over {base}: {s['speedup']:.2f}x [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]")
                        result[f"{k}_over_{base}"] = s
        nbytes = cost.ce_kernel_bytes(rows, vocab, logits.element_size(), n_ignored=rows // 8)
        buf = logits.clone()
        kt = interleaved({"k": lambda: fn(buf, y, softcap=c)}, warmup=args.warmup, rounds=args.rounds,
                         device="cuda", setup=lambda: buf.copy_(logits))["k"].median
        hw = HARDWARE[args.hw]
        print(f"  kernel alone {kt * 1e3:.3f} ms, {nbytes / kt / 1e9:.0f} GB/s = {nbytes / kt / hw.mem_bw:.0%} of {hw.name}")
        result.update({"median_s": {k: t.median for k, t in res.items()}, "kernel_s": kt, "kernel_bytes": nbytes})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, default=str))


class _KernelCE(torch.autograd.Function):
    """Autograd wrapper for a harness-signature kernel: gradient computed in forward, scaled in backward."""

    @staticmethod
    def forward(ctx, z, t, fn, c):
        loss, grad = fn(z.detach().clone(), t, softcap=c)
        ctx.save_for_backward(grad)
        return loss

    @staticmethod
    def backward(ctx, g):
        (grad,) = ctx.saved_tensors
        return grad * g.to(grad.dtype), None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() and not INTERPRET else "cpu")
    ap.add_argument("--rows", type=int)
    ap.add_argument("--vocab", type=int)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--softcap", type=float, default=30.0)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--hw", default="H100-SXM", choices=list(HARDWARE))
    ap.add_argument("--out")
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.review:
        sys.path.insert(0, str(HERE))
        import pr_softcap
        pr_softcap.test_softcap_loss()
        print("\nThe course harness on the PR's kernel:")
        verify(pr_softcap.ce_softcap_pr)
    else:
        lab = load_target(str(HERE / "test_lab.py"))
        print(f"using {os.environ.get('LAB_TARGET', 'lab')}.py")
        if args.measure:
            measure(args, lab.ce_softcap)
        else:
            verify(lab.ce_softcap)
    print(f"\n{time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
