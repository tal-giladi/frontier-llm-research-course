"""Tests for frontierlab.kernels (Module 21). Kernel tests run through the Triton interpreter on a CPU.

The Triton-free parts (cost, reference, harness) always run. The kernel tests skip with a clear
message when Triton is not installed: ``pip install -r labs/module-21/requirements.txt``.
"""

import math

import pytest
import torch

import frontierlab.kernels  # noqa: F401  (must come before any triton import)
from frontierlab.kernels import cost
from frontierlab.kernels.harness import Case, all_ok, ce_cases, check_ce, make_inputs, tolerance
from frontierlab.kernels.reference import ce_reference, rmsnorm_reference


def _need_triton():
    return pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")


# ---- no Triton needed --------------------------------------------------------------------------

def test_cost_formulas_by_hand():
    assert cost.next_power_of_2(1) == 1 and cost.next_power_of_2(1000) == 1024 and cost.next_power_of_2(1024) == 1024
    assert cost.cdiv(10, 4) == 3
    # 4 rows x 1000 cols fp32: fused reads x, writes y, reads w, writes 4 rstd
    assert cost.rmsnorm_bytes(4, 1000, 4) == 2 * 4000 * 4 + 1000 * 4 + 16
    assert cost.rmsnorm_bytes(4, 1000, 4, fused=False) == 7 * 4000 * 4 + 1000 * 4 + 4 * 4 * 3
    # CE: 2 rows, V = 10, fp32, one ignored, with grad: targets 16 + kept row 3*40+4 + ignored row 40
    assert cost.ce_kernel_bytes(2, 10, 4, n_ignored=1) == 16 + 124 + 40
    assert cost.ce_kernel_bytes(2, 10, 4, n_ignored=1, grad=False) == 16 + 44
    assert cost.eager_ce_bytes(1, 10, 2) == 10 * 28
    assert cost.program_columns(5, 10, 4) == [(0, 4, 0), (4, 4, 0), (8, 2, 2)]
    assert cost.row_element_offsets(3, 16, 10) == (48, 57)


def test_int32_overflow_and_liger_chunk():
    # Baseline-0-like logits: 32 x 1024 rows x 32768 vocab = 2**30 elements: fits int32
    assert not cost.overflows_int32(32 * 1024, 32768, 32768)
    # a 152,064-token vocabulary and 16K rows does not
    assert cost.overflows_int32(16384, 152064, 152064)
    # Liger's own comment: BT = 4096*4, V = 32000, H = 4096 -> inc_factor 8, chunk 2048
    assert cost.liger_chunk_size(4096 * 4, 32000, 4096) == 2048
    assert cost.liger_chunk_size(100, 1000, 4096) == 100          # one chunk when the budget allows


def test_reference_matches_torch_and_conventions():
    torch.manual_seed(0)
    z, t = torch.randn(5, 11, dtype=torch.float64), torch.randint(0, 11, (5,))
    t[1] = -100
    loss, grad = ce_reference(z, t)
    zz = z.clone().requires_grad_()
    ref = torch.nn.functional.cross_entropy(zz, t)
    ref.backward()
    assert abs(float(loss) - float(ref.detach())) < 1e-12 and float((grad - zz.grad).abs().max()) < 1e-12
    # all ignored: 0, not NaN
    loss, grad = ce_reference(z, torch.full((5,), -100))
    assert float(loss) == 0.0 and float(grad.abs().max()) == 0.0
    # z-loss: + s * lse^2 per row, averaged; the gradient adds 2 s lse softmax
    s = 1e-2
    l0, g0 = ce_reference(z[:1], t[:1])
    l1, g1 = ce_reference(z[:1], t[:1], lse_square_scale=s)
    lse = torch.logsumexp(z[0], 0)
    assert abs(float(l1 - l0) - s * float(lse) ** 2) < 1e-12
    assert float((g1 - g0 - 2 * s * lse * torch.softmax(z[:1], -1)).abs().max()) < 1e-12
    # soft-capping keeps logits inside (-c, c)
    lc, _ = ce_reference(z * 100, t, softcap=5.0)
    assert math.isfinite(float(lc))
    x, w = torch.randn(3, 8), torch.randn(8)
    assert torch.allclose(rmsnorm_reference(x, w), (x.double() / x.double().pow(2).mean(-1, True).add(1e-6).sqrt()) * w.double())


def test_harness_cases_and_guard_row():
    cases = ce_cases(block=16)
    names = " ".join(c.name for c in cases)
    for key in ("not a multiple", "V < BLOCK", "ignored", "all rows", "1e4", "strided", "sum", "float16", "bfloat16"):
        assert key in names
    logits, target = make_inputs(Case("p", 3, 10, pad_cols=4))
    assert logits.stride(0) == 14 and logits.shape == (3, 10)
    base = logits.as_strided((4, 14), (14, 1))
    assert float(base[3].min()) == 50.0                         # the guard row
    assert tolerance(torch.float16) > tolerance(torch.float32)


def test_harness_flags_a_wrong_reference_like_fn():
    def wrong(logits, target, ignore_index, reduction, **kw):     # forgets to divide by n
        loss, grad = ce_reference(logits, target, ignore_index, "sum")
        return loss, grad
    rows = check_ce(wrong, [Case("x", 4, 10)])
    assert not all_ok(rows)


# ---- kernels through the interpreter ------------------------------------------------------------

def test_basics_and_rmsnorm():
    _need_triton()
    from frontierlab.kernels.basics import add, softmax
    from frontierlab.kernels.rmsnorm import rmsnorm
    torch.manual_seed(0)
    x, y = torch.randn(1000), torch.randn(1000)
    assert torch.equal(add(x, y, block=256), x + y)
    a = torch.randn(7, 37)
    assert torch.allclose(softmax(a), torch.softmax(a, -1), atol=1e-6)
    assert torch.allclose(softmax(a[:, :20]), torch.softmax(a[:, :20], -1), atol=1e-6)   # strided rows
    w = torch.randn(37)
    out, rstd = rmsnorm(a, w, return_rstd=True)
    assert float((out.double() - rmsnorm_reference(a, w)).abs().max()) < 1e-5
    assert rstd.shape == (7,) and rstd.dtype == torch.float32


def test_course_ce_passes_the_harness():
    _need_triton()
    from frontierlab.kernels.cross_entropy import harness_fn
    rows = check_ce(harness_fn, ce_cases(block=64))
    assert all_ok(rows), [r for r in rows if not r["ok"]]


def test_course_ce_autograd_inplace_and_fused_linear():
    _need_triton()
    from frontierlab.kernels.cross_entropy import cross_entropy, fused_linear_ce
    torch.manual_seed(0)
    z = torch.randn(6, 50, requires_grad=True)
    t = torch.randint(0, 50, (6,))
    t[2] = -100
    loss = cross_entropy(z, t, inplace=False)
    (2.0 * loss).backward()
    ref, g = ce_reference(z, t)
    assert abs(float(loss.detach()) - float(ref)) < 1e-5 and float((z.grad - 2 * g).abs().max()) < 1e-6
    # inplace=True destroys the logits (Liger's memory trick): they now hold the gradient
    z2 = z.detach().clone().requires_grad_()
    before = z2.detach().clone()
    cross_entropy(z2, t, inplace=True)
    assert not torch.equal(z2.detach(), before)
    # fused linear: chunks of rows with the global non-ignore count
    h, W = torch.randn(10, 8, dtype=torch.float64), torch.randn(30, 8, dtype=torch.float64)
    tt = torch.randint(0, 30, (10,))
    tt[:4] = -100
    loss, gh, gw = fused_linear_ce(h, W, tt, chunk_rows=3)
    hh, WW = h.clone().requires_grad_(), W.clone().requires_grad_()
    torch.nn.functional.cross_entropy(hh @ WW.t(), tt).backward()
    assert float((gh - hh.grad).abs().max()) < 1e-6 and float((gw - WW.grad).abs().max()) < 1e-6


def test_torch_library_op_eager():
    _need_triton()
    from frontierlab.kernels.torchop import cross_entropy_op
    torch.manual_seed(0)
    z = torch.randn(5, 40, requires_grad=True)
    t = torch.randint(0, 40, (5,))
    t[0] = -100
    before = z.detach().clone()
    loss = cross_entropy_op(z, t)
    loss.backward()
    ref, g = ce_reference(z, t)
    assert abs(float(loss.detach()) - float(ref)) < 1e-5 and float((z.grad - g).abs().max()) < 1e-6
    assert torch.equal(z.detach(), before)                      # the op mutates nothing
