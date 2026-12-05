"""Reference solution for lab 21.4."""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import numpy as np
import torch
from torch.library import triton_op, wrap_triton

from frontierlab.kernels import cost
from frontierlab.kernels.rmsnorm import rmsnorm_fwd_kernel
from frontierlab.perf.roofline import HARDWARE
from frontierlab.perf.timing import Timing, speedup


def bandwidth_report(n_rows: int, n_cols: int, elem_bytes: int, seconds: float, hw: str = "H100-SXM") -> dict:
    nbytes = cost.ce_kernel_bytes(n_rows, n_cols, elem_bytes)
    bw = nbytes / seconds
    return {"bytes": nbytes, "GBps": bw / 1e9, "fraction_of_peak": bw / HARDWARE[hw].mem_bw,
            "roofline_s": nbytes / HARDWARE[hw].mem_bw}


def compare_statistics(base_ms: list[float], new_ms: list[float]) -> dict:
    a, b = np.asarray(base_ms, dtype=float), np.asarray(new_ms, dtype=float)
    s = speedup(Timing(list(a / 1e3)), Timing(list(b / 1e3)))
    return {"ratio_of_means": float(a.mean() / b.mean()), "paired_median": s["speedup"], "ci": s["ci"]}


@triton_op("lab21sol::rmsnorm", mutates_args={})
def rmsnorm_op(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.contiguous()
    n_rows, n_cols = x2.shape
    y = torch.empty_like(x2)
    rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
    block = cost.next_power_of_2(n_cols)
    wrap_triton(rmsnorm_fwd_kernel)[(n_rows,)](y, y.stride(0), x2, x2.stride(0), w, rstd, n_cols, eps, BLOCK=block)
    return y, rstd


def _setup(ctx, inputs, output):
    x, w, _ = inputs
    _, rstd = output
    ctx.save_for_backward(x, w, rstd)


def _backward(ctx, gy, grstd):
    x, w, rstd = ctx.saved_tensors
    xf, gyf, wf, r = x.float(), gy.float(), w.float(), rstd[:, None]
    xhat = xf * r
    gw = (gyf * xhat).sum(0)
    gxhat = gyf * wf
    gx = r * (gxhat - xhat * (gxhat * xhat).mean(-1, keepdim=True))
    return gx.to(x.dtype), gw.to(w.dtype), None


rmsnorm_op.register_autograd(_backward, setup_context=_setup)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.ops.lab21sol.rmsnorm(x, w, eps)[0]


def decide(correct: bool, vs_compile_ci: tuple[float, float], liger_has_it: bool, compute_bound: bool,
           min_gain: float = 1.10) -> str:
    if not correct:
        return "reject"
    if compute_bound:
        return "ask a kernel engineer"
    if liger_has_it:
        return "use Liger"
    if vs_compile_ci[0] >= min_gain:
        return "keep hand kernel"
    return "use torch.compile"
