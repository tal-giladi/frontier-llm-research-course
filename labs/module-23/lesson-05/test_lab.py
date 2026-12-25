import pytest
import torch

from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_schedule_at_the_published_points():
    assert lab.lr_at(1000 * 100.6e6) == pytest.approx(1.3e-4)
    assert lab.lr_at(10e12) == lab.lr_at(28e12) == pytest.approx(2.6e-4)
    assert lab.lr_at(34e12) == pytest.approx((2.6e-4 + 2.6e-5) / 2)
    assert lab.lr_at(40e12) == lab.lr_at(45e12) == pytest.approx(2.6e-5)


def test_sinkhorn_balances_both_axes():
    g = torch.Generator().manual_seed(0)
    u = torch.randn(500, 16, generator=g) * torch.logspace(1, -2, 500)[:, None] * torch.logspace(0, -1, 16)
    z = lab.sinkhorn_balance(u)
    assert torch.allclose(z.pow(2).mean(1).sqrt(), torch.ones(500), atol=1e-4)
    col = z.pow(2).mean(0).sqrt()
    assert (col.max() / col.min()).item() < 1.01
    assert torch.equal(torch.sign(z), torch.sign(u))              # only rescaled, never rotated


def test_sinkhorn_masks_untouched_rows():
    u = torch.tensor([[3.0, 4.0], [1e-5, 1e-5], [0.0, 0.0]])
    z = lab.sinkhorn_balance(u)
    assert torch.isfinite(z).all() and z[1:].abs().max() == 0 and z[0].abs().min() > 0


def test_step_size_does_not_depend_on_gradient_size():
    p, m = torch.zeros(4, 8), torch.zeros(4, 8)
    grad = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    a, m1 = lab.balanced_step(p, grad, m, 1e-2)
    b, _ = lab.balanced_step(p, 100 * grad, m, 1e-2)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(m1, 0.05 * grad)
    assert a.pow(2).mean().sqrt().item() == pytest.approx(0.18e-2, rel=1e-3)


def test_bias_rows_are_independent():
    counts = torch.tensor([[10, 0, 2], [0, 8, 4]])
    out = lab.update_bias(torch.zeros(2, 3), counts, 0.1)
    assert torch.allclose(out, torch.tensor([[-0.1, 0.1, 0.1], [0.1, -0.1, 0.0]]))


def test_e2m1_by_hand():
    x = torch.zeros(1, 32)
    x[0, :5] = torch.tensor([12.0, -4.9, 3.4, 0.4, 0.6])          # scale 2: 6, -2.45, 1.7, 0.2, 0.3
    x[0, 16] = 0.06                                               # its own group, its own scale
    out = lab.quantize_e2m1(x)
    assert torch.allclose(out[0, :5], torch.tensor([12.0, -4.0, 3.0, 0.0, 1.0]))
    assert out[0, 16].item() == pytest.approx(0.06) and torch.isfinite(out).all()


def test_ste():
    x = torch.randn(2, 16, requires_grad=True)
    y = lab.ste(x, lab.quantize_e2m1)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x)) and torch.allclose(y, lab.quantize_e2m1(x))
