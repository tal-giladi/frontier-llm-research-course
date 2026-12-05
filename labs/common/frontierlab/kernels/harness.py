"""The correctness harness for cross-entropy kernels (lesson 21.3). No Triton needed.

A kernel change counts only after it passes every case here against the float64 PyTorch reference
(:func:`frontierlab.kernels.reference.ce_reference`). The cases are chosen to hit the places kernel
bugs hide:

* V a multiple of BLOCK, V not a multiple, V smaller than one block   -> masks and ``other=``
* rows ignored (a contiguous half, so per-chunk counts differ)        -> ignore_index, n_non_ignore
* every row ignored                                                   -> 0 / 0
* logits near 1e4                                                     -> the running max, cancellation
* rows that are views into a wider buffer (padded vocabulary)         -> row stride vs n_cols, masks
* float16 and bfloat16 inputs                                         -> fp32 accumulation
* reduction "sum"                                                     -> the reduction branch

The function under test has the signature ``fn(logits, target, ignore_index, reduction, **kw)`` and
returns ``(loss, grad)``: a scalar loss and dLoss/dlogits with the logits' shape. It may overwrite
``logits`` (the harness passes a copy).

Tolerances follow where each number is stored. Errors are relative: the loss error is divided by
``max(1, |loss|)``, the gradient's max error by the gradient's max magnitude. The reference sees exactly
the same (rounded) input values as the kernel, so the only errors left are the kernel's own:

* the loss is accumulated and stored in fp32 for every input dtype -> :data:`LOSS_TOL` = 1e-5;
* the gradient is stored back in the logits' dtype -> :func:`tolerance` (a few unit roundoffs of
  that dtype; the fp32 bound for fp32 and fp64 inputs).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from frontierlab.kernels.reference import ce_reference

LOSS_TOL = 1e-5

TOLERANCE = {
    torch.float64: 1e-5,
    torch.float32: 1e-5,
    torch.float16: 2e-3,      # unit roundoff 2**-11 = 4.9e-4
    torch.bfloat16: 1.6e-2,   # unit roundoff 2**-8 = 3.9e-3
}


def tolerance(dtype: torch.dtype) -> float:
    """Relative tolerance for a gradient that is computed in fp32 and stored in ``dtype``."""
    return TOLERANCE[dtype]


@dataclass
class Case:
    name: str
    n_rows: int
    n_cols: int
    dtype: torch.dtype = torch.float32
    ignore: str = "none"          # "none" | "first_half" | "all"
    offset: float = 0.0           # added to every logit (large-logit case)
    scale: float = 2.0            # logits ~ scale * N(0, 1)
    pad_cols: int = 0             # > 0: logits are a view of an (n_rows, n_cols + pad_cols) buffer
    pad_value: float = 50.0       # what sits in the padding (large, so reading it changes the result)
    reduction: str = "mean"
    kw: dict = field(default_factory=dict)


def ce_cases(block: int = 64, n_rows: int = 6, dtypes=(torch.float32, torch.float16, torch.bfloat16),
             **kw) -> list[Case]:
    """The standard case list for a kernel run with BLOCK = ``block`` columns. ``kw`` (for example
    ``lse_square_scale=1e-3`` or ``softcap=30.0``) is passed to both the kernel and the reference."""
    b = block
    cases = [
        Case("V = 2 * BLOCK", n_rows, 2 * b, kw=kw),
        Case("V = 2 * BLOCK + 3 (not a multiple)", n_rows, 2 * b + 3, kw=kw),
        Case("V < BLOCK", n_rows, b // 2 + 1, kw=kw),
        Case("first half of rows ignored", n_rows, 2 * b + 3, ignore="first_half", kw=kw),
        Case("all rows ignored", n_rows, 2 * b + 3, ignore="all", kw=kw),
        Case("logits near 1e4", n_rows, 2 * b + 3, offset=1e4, kw=kw),
        Case("strided rows (padded vocab)", n_rows, 2 * b + 3, pad_cols=b // 2 + 5, kw=kw),
        Case("reduction sum", n_rows, 2 * b + 3, reduction="sum", ignore="first_half", kw=kw),
    ]
    for dt in dtypes:                                 # long rows: 33 blocks, so accumulation errors add up
        if dt != torch.float32:
            cases.append(Case(f"{str(dt).replace('torch.', '')} input, V = 32 * BLOCK + 3", n_rows, 32 * b + 3,
                              dtype=dt, kw=kw))
    return cases


def make_inputs(case: Case, seed: int = 0, ignore_index: int = -100):
    """Logits (possibly a strided view) and targets for one case, on the CPU.

    The logits always live in a buffer with one extra GUARD row after the last row, filled with
    ``pad_value``. A kernel that reads past the end of a row (a missing mask) then reads the next row
    or the guard row, inside the allocation: the bug shows up as a wrong result instead of undefined
    behaviour. Guard bands (canaries) are a standard way to make out-of-bounds bugs visible.
    """
    g = torch.Generator().manual_seed(seed)
    width = case.n_cols + case.pad_cols
    buf = torch.randn(case.n_rows + 1, width, generator=g, dtype=torch.float64) * case.scale + case.offset
    buf[:, case.n_cols:] = case.pad_value
    buf[case.n_rows:] = case.pad_value                # the guard row
    buf = buf.to(case.dtype)
    logits = buf[:case.n_rows, :case.n_cols]          # stride(0) = width (> n_cols when padded)
    target = torch.randint(0, case.n_cols, (case.n_rows,), generator=g)
    if case.ignore == "first_half":
        target[: case.n_rows // 2] = ignore_index
    elif case.ignore == "all":
        target[:] = ignore_index
    return logits, target


def check_case(fn, case: Case, ignore_index: int = -100, seed: int = 0) -> dict:
    """Run ``fn`` on one case and compare with the float64 reference. Returns a result row."""
    logits, target = make_inputs(case, seed, ignore_index)
    ref_loss, ref_grad = ce_reference(logits, target, ignore_index, case.reduction, **case.kw)
    try:
        loss, grad = fn(_guarded_copy(logits), target, ignore_index, case.reduction, **case.kw)
    except Exception as e:  # noqa: BLE001  (a crash is a failed case, not a crashed harness)
        return {"case": case.name, "dtype": str(case.dtype).replace("torch.", ""), "ok": False,
                "loss_err": float("nan"), "grad_err": float("nan"), "loss_tol": LOSS_TOL,
                "grad_tol": tolerance(case.dtype), "error": f"{type(e).__name__}: {e}"}
    loss = torch.as_tensor(loss).detach().to(torch.float64)
    grad = grad.detach().to(torch.float64)
    loss_err = abs(float(loss) - float(ref_loss)) / max(1.0, abs(float(ref_loss)))
    gscale = float(ref_grad.abs().max())
    grad_abs = float((grad - ref_grad).abs().max())
    grad_err = grad_abs / gscale if gscale > 0 else grad_abs
    finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(grad).all())
    gtol = tolerance(case.dtype)
    return {"case": case.name, "dtype": str(case.dtype).replace("torch.", ""),
            "ok": finite and loss_err <= LOSS_TOL and grad_err <= gtol, "loss_err": loss_err,
            "grad_err": grad_err, "loss_tol": LOSS_TOL, "grad_tol": gtol, "error": ""}


def _guarded_copy(view: torch.Tensor) -> torch.Tensor:
    """A copy that keeps the layout: a fresh buffer with the padding and the guard row, sliced the same way."""
    rows, cols, stride = view.shape[0], view.shape[1], view.stride(0)
    base = view.as_strided((rows + 1, stride), (stride, 1)).clone()
    return base[:rows, :cols]


def check_ce(fn, cases: list[Case] | None = None, ignore_index: int = -100, seed: int = 0) -> list[dict]:
    """Run every case; return one result row per case (see :func:`check_case`)."""
    cases = ce_cases() if cases is None else cases
    return [check_case(fn, c, ignore_index, seed) for c in cases]


def report(rows: list[dict]) -> str:
    """A fixed-width table of harness results."""
    lines = [f"{'case':40s} {'dtype':9s} {'loss err':>9s} {'(tol)':>8s} {'grad err':>9s} {'(tol)':>8s}  result"]
    for r in rows:
        res = "PASS" if r["ok"] else ("FAIL " + r["error"])[:70]
        lines.append(f"{r['case'][:40]:40s} {r['dtype']:9s} {r['loss_err']:9.2e} {r['loss_tol']:8.1e} "
                     f"{r['grad_err']:9.2e} {r['grad_tol']:8.1e}  {res}")
    return "\n".join(lines)


def all_ok(rows: list[dict]) -> bool:
    return all(r["ok"] for r in rows)
