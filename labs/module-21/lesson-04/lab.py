"""Lab 21.4 — is it worth it? Fill in the TODOs; run `pytest labs/module-21/lesson-04`.

TODO 1 turns a measured time into achieved bandwidth. TODO 2 compares triton.testing.do_bench's
statistic with the course's paired one. TODO 3 registers the fused RMSNorm forward kernel as a
PyTorch custom op (torch.library.triton_op + wrap_triton) with a PyTorch backward, so it composes
with autograd and torch.compile. TODO 4 is the pre-stated decision rule.
"""

from __future__ import annotations

import frontierlab.kernels  # noqa: F401  (before triton)

import numpy as np  # noqa: F401
import torch
from torch.library import triton_op, wrap_triton  # noqa: F401

from frontierlab.kernels import cost  # noqa: F401
from frontierlab.kernels.rmsnorm import rmsnorm_fwd_kernel  # noqa: F401
from frontierlab.perf.roofline import HARDWARE  # noqa: F401
from frontierlab.perf.timing import Timing, speedup  # noqa: F401


def bandwidth_report(n_rows: int, n_cols: int, elem_bytes: int, seconds: float, hw: str = "H100-SXM") -> dict:
    """For the course cross-entropy kernel (with gradients, no ignored rows) measured at ``seconds``:
    {"bytes": its HBM bytes (frontierlab.kernels.cost), "GBps": achieved bandwidth in GB/s (1e9),
     "fraction_of_peak": achieved / HARDWARE[hw].mem_bw, "roofline_s": bytes / HARDWARE[hw].mem_bw}."""
    raise NotImplementedError("TODO 1: achieved bandwidth and fraction of the roofline")


def compare_statistics(base_ms: list[float], new_ms: list[float]) -> dict:
    """Two lists of per-round times in ms from INTERLEAVED rounds (base_ms[k] and new_ms[k] ran
    back to back). Return {"ratio_of_means": mean(base) / mean(new) (what two do_bench calls with the
    default return_mode="mean" would give you), "paired_median": the median of per-round ratios,
    "ci": its 95% bootstrap interval} — use frontierlab.perf.timing.speedup (it wants seconds)."""
    raise NotImplementedError("TODO 2: do_bench's statistic vs the paired one")


# TODO 3: register the op.
# 1. Decorate a function `rmsnorm_op(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]`
#    with @triton_op("lab21::rmsnorm", mutates_args={}). Inside: make x contiguous, allocate y (like x)
#    and rstd (n_rows, fp32), launch rmsnorm_fwd_kernel THROUGH wrap_triton(rmsnorm_fwd_kernel)[(n_rows,)](...)
#    with BLOCK = cost.next_power_of_2(n_cols), and return (y, rstd).
# 2. Write setup_context (save x, w and the returned rstd) and a backward in plain PyTorch, fp32:
#       xhat = x * rstd;  dw = sum_rows(dy * xhat);  g = dy * w;  dx = rstd * (g - xhat * mean(g * xhat))
#    and attach them with rmsnorm_op.register_autograd(backward, setup_context=setup_context).
# 3. Make rmsnorm() below call torch.ops.lab21.rmsnorm(x, w, eps)[0].


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm of a 2-D x through the registered op (differentiable in x and w)."""
    raise NotImplementedError("TODO 3: register rmsnorm as a triton_op with autograd, then call it here")


def decide(correct: bool, vs_compile_ci: tuple[float, float], liger_has_it: bool, compute_bound: bool,
           min_gain: float = 1.10) -> str:
    """The decision rule from the lesson's experiment contract, in this order:

    - "reject" if the correctness harness failed;
    - "ask a kernel engineer" if the change sits in a compute-bound kernel (GEMM or attention inner loop);
    - "use Liger" if a maintained library kernel already has the feature;
    - "keep hand kernel" if the lower end of the paired speed-up interval over torch.compile is >= min_gain;
    - otherwise "use torch.compile".
    """
    raise NotImplementedError("TODO 4: the pre-stated decision rule")
