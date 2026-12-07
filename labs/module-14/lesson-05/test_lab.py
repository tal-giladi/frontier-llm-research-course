import pytest
import torch

from frontierlab.labkit import load_target
from frontierlab.rlscale import score_centering as ref

lab = load_target(__file__)
D = torch.float64


def _grad(fn, theta):
    th = theta.clone().requires_grad_(True)
    fn(th).backward()
    return th.grad


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn(2, 3, 8, generator=g, dtype=D)
    q = torch.log_softmax(theta + 0.5 * torch.randn(2, 3, 8, generator=g, dtype=D), -1)
    return theta, q, torch.randint(0, 8, (2, 3), generator=g), torch.tensor([1.0, -0.5], dtype=D)


def test_drift_signal_hand_example():
    p, q = torch.tensor([0.4, 0.4, 0.2], dtype=D), torch.tensor([0.5, 0.3, 0.2], dtype=D)
    drift, signal = lab.drift_signal_decomposition(p, q, torch.tensor([2.0, 0.0, 0.0], dtype=D))
    assert torch.allclose(drift, torch.tensor([0.1, -0.1, 0.0], dtype=D), atol=1e-12)
    assert torch.allclose(signal, torch.tensor([0.5, -0.3, -0.2], dtype=D), atol=1e-12)


def test_score_centered_objective():
    theta, q, tok, adv = _batch()
    mine = _grad(lambda th: lab.score_centered_objective(torch.log_softmax(th, -1), q, tok, adv), theta)
    theirs = _grad(lambda th: ref.score_centered_objective(torch.log_softmax(th, -1), q, tok, adv), theta)
    assert torch.allclose(mine, theirs, atol=1e-12)


@pytest.mark.parametrize("k", [1, 3, 8])
def test_top_k_objective_gradient(k):
    """Fails if the coefficient q_v - lam * p_v is not detached."""
    theta, q, tok, adv = _batch(1)
    head_q, ids = q.topk(k, dim=-1)
    sampled_q = q.gather(-1, tok[..., None]).squeeze(-1)
    mine = _grad(lambda th: lab.top_k_score_centered_objective(torch.log_softmax(th, -1), ids, head_q, tok, adv), theta)
    theirs = _grad(lambda th: ref.top_k_score_centered_objective(
        torch.log_softmax(th, -1), ids, head_q, tok, sampled_q, adv), theta)
    assert torch.allclose(mine, theirs, atol=1e-8)


@pytest.mark.parametrize("cap", [None, 1.0, 2.0])
def test_centered_bandit_gradient(cap):
    theta = torch.tensor([0.3, -0.2, 0.1, 0.0], dtype=D)
    r, refp = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D), torch.log_softmax(torch.zeros(4, dtype=D), -1)
    q = torch.log_softmax(theta + torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=D), -1)
    assert torch.allclose(lab.centered_bandit_gradient(theta, r, refp, 0.5, q, cap),
                          ref.centered_bandit_gradient(theta, r, refp, 0.5, q, cap), atol=1e-12)
    flat = lab.centered_bandit_gradient(theta, torch.ones(4, dtype=D), refp, 0.0, q, cap)
    assert torch.allclose(flat, torch.zeros(4, dtype=D), atol=1e-12)


def test_tail_model_error():
    g = torch.Generator().manual_seed(2)
    t = 3 * torch.randn(16, 40, generator=g, dtype=D)
    s = t + 0.5 * torch.randn(16, 40, generator=g, dtype=D)
    for k in (1, 4, 40):
        assert lab.tail_model_error(t, s, k) == pytest.approx(ref.tail_model_error(t, s, k), abs=1e-10)
