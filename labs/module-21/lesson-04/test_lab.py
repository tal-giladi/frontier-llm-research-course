import pytest
import torch

import frontierlab.kernels  # noqa: F401  (before triton)
from frontierlab.kernels import cost
from frontierlab.kernels.reference import rmsnorm_reference
from frontierlab.labkit import load_target

pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")
lab = load_target(__file__)


def test_bandwidth_report():
    # Baseline-0 main path: 8192 x 32768 bf16; suppose the kernel took 0.60 ms on an H100 SXM
    r = lab.bandwidth_report(8192, 32768, 2, 0.60e-3, "H100-SXM")
    assert r["bytes"] == cost.ce_kernel_bytes(8192, 32768, 2)
    assert abs(r["GBps"] - r["bytes"] / 0.60e-3 / 1e9) < 1e-6
    assert abs(r["fraction_of_peak"] - 0.8013) < 1e-3
    assert abs(r["roofline_s"] - 0.4808e-3) < 1e-6


def test_compare_statistics_paired_vs_means():
    # 10 interleaved rounds; round 7 was hit by a background job in BOTH arms
    base = [1.00, 1.02, 0.99, 1.01, 1.00, 1.03, 9.00, 1.00, 0.98, 1.01]
    new = [0.80, 0.81, 0.79, 0.80, 0.80, 0.82, 4.00, 0.80, 0.79, 0.81]
    r = lab.compare_statistics(base, new)
    assert abs(r["ratio_of_means"] - sum(base) / sum(new)) < 1e-9
    assert 1.24 < r["paired_median"] < 1.27
    lo, hi = r["ci"]
    assert lo <= r["paired_median"] <= hi and hi - lo < 0.05
    assert r["ratio_of_means"] > 1.35                     # the spike inflates the mean ratio


def test_registered_rmsnorm_forward_and_backward():
    torch.manual_seed(0)
    x = torch.randn(5, 37, requires_grad=True)
    w = torch.randn(37, requires_grad=True)
    y = lab.rmsnorm(x, w)
    ref = rmsnorm_reference(x, w)
    assert float((y.detach().double() - ref).abs().max()) < 1e-5
    gy = torch.randn(5, 37)
    (y * gy).sum().backward()
    xx, ww = x.detach().double().requires_grad_(), w.detach().double().requires_grad_()
    (rmsnorm_reference(xx, ww) * gy.double()).sum().backward()
    assert float((x.grad.double() - xx.grad).abs().max()) < 1e-5
    assert float((w.grad.double() - ww.grad).abs().max()) < 1e-5


def test_decide():
    assert lab.decide(False, (2.0, 3.0), False, False) == "reject"
    assert lab.decide(True, (2.0, 3.0), False, True) == "ask a kernel engineer"
    assert lab.decide(True, (0.9, 1.3), True, False) == "use Liger"
    assert lab.decide(True, (1.15, 1.30), False, False) == "keep hand kernel"
    assert lab.decide(True, (1.02, 1.40), False, False) == "use torch.compile"
    assert lab.decide(True, (0.70, 0.90), False, False) == "use torch.compile"
