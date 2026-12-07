"""Tests for frontierlab.rlscale.score_centering (lesson 14.5)."""

import pytest
import torch

from frontierlab.rlscale.score_centering import (
    bandit_gradient,
    centered_bandit_gradient,
    drift_signal_decomposition,
    kl_regularized_optimum,
    kl_regularized_value,
    masked_is_weight,
    score_centered_objective,
    tail_coefficient,
    tail_model_error,
    tis_weight,
    top_k_score_centered_objective,
    train_bandit,
)

D = torch.float64


def _grad(fn, theta):
    th = theta.clone().requires_grad_(True)
    fn(th).backward()
    return th.grad


def _expected_update(theta, q, R, objective):
    """Sum over every token y of q(y) * grad(objective for y)."""
    total = torch.zeros_like(theta)
    for y in range(theta.shape[-1]):
        tok, adv = torch.tensor([[y]]), R[y].reshape(1)
        total += q[y] * _grad(lambda th: objective(torch.log_softmax(th, -1)[None, None], tok, adv), theta)
    return total


def _full(q):
    return lambda lp, tok, adv: score_centered_objective(lp, q.log()[None, None], tok, adv)


def _plain(lp, tok, adv):
    return (adv[None] * lp.gather(-1, tok[..., None]).squeeze(-1)).mean()


def test_hand_example_decomposition():
    p, q = torch.tensor([0.5, 0.3, 0.2], dtype=D), torch.tensor([0.6, 0.2, 0.2], dtype=D)
    R = torch.tensor([1.0, 0.0, 0.0], dtype=D)
    drift, signal = drift_signal_decomposition(p, q, R)
    assert torch.allclose(drift, torch.tensor([0.06, -0.06, 0.0], dtype=D))
    assert torch.allclose(signal, torch.tensor([0.24, -0.12, -0.12], dtype=D))
    assert torch.allclose(_expected_update(p.log(), q, R, _plain), drift + signal)
    assert torch.allclose(_expected_update(p.log(), q, R, _full(q)), signal)


def test_constant_reward_expected_update_is_zero():
    theta = torch.tensor([0.4, -0.1, 0.2, 0.7], dtype=D)
    q = torch.softmax(theta + torch.tensor([1.0, -1.0, 0.5, 0.0], dtype=D), -1)
    g = _expected_update(theta, q, torch.ones(4, dtype=D), _full(q))
    assert torch.allclose(g, torch.zeros(4, dtype=D), atol=1e-12)


def test_on_policy_gradient_is_the_plain_one_per_sample():
    torch.manual_seed(0)
    theta = torch.randn(4, 3, 7, dtype=D)
    tokens = torch.randint(0, 7, (4, 3))
    adv = torch.tensor([1.0, -1.0, 0.5, 0.0], dtype=D)
    q = torch.log_softmax(theta, -1)
    centered = _grad(lambda th: score_centered_objective(torch.log_softmax(th, -1), q, tokens, adv, reduction="sum"), theta)
    plain = _grad(lambda th: (adv[:, None] * torch.log_softmax(th, -1).gather(-1, tokens[..., None]).squeeze(-1)).sum(), theta)
    assert torch.allclose(centered, plain, atol=1e-10)


def test_group_centering_leaves_prefix_drift():
    """Second token cannot affect the reward, so its true gradient is zero."""
    p2, q2 = torch.tensor([0.5, 0.5], dtype=D), torch.tensor([0.8, 0.2], dtype=D)
    adv = torch.ones(2, dtype=D)                    # after the good first token; -1 after the bad one, group mean 0
    assert torch.allclose(_expected_update(p2.log(), q2, adv, _plain), q2 - p2, atol=1e-12)
    assert torch.allclose(_expected_update(p2.log(), q2, adv, _full(q2)), torch.zeros(2, dtype=D), atol=1e-12)


def test_exact_is_makes_centering_vanish():
    theta = torch.tensor([[[0.3, 0.1, -0.4, 0.2]]], dtype=D)
    q = torch.log_softmax(theta + torch.tensor([0.5, -0.5, 0.2, 0.0], dtype=D), -1)
    tok, adv = torch.tensor([[2]]), torch.tensor([1.0], dtype=D)

    def is_only(th):
        lp = torch.log_softmax(th, -1)
        return (lp[0, 0, 2].detach() - q[0, 0, 2]).exp() * lp[0, 0, 2]

    centered = _grad(lambda th: score_centered_objective(torch.log_softmax(th, -1), q, tok, adv, weight_fn=lambda r: r), theta)
    assert torch.allclose(centered, _grad(is_only, theta), atol=1e-10)


def test_top_k_hand_example():
    p = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=D)
    q = torch.tensor([0.6, 0.25, 0.1, 0.05], dtype=D)
    g = _grad(lambda th: top_k_score_centered_objective(
        torch.log_softmax(th, -1), torch.tensor([[[0, 1]]]), q[:2].log()[None, None], torch.tensor([[0]]),
        q[0].log()[None, None], torch.tensor([1.0], dtype=D)), p.log()[None, None])
    s0 = torch.tensor([0.5, -0.3, -0.15, -0.05], dtype=D)
    s_bar_hat = torch.tensor([0.1, -0.05, -0.0375, -0.0125], dtype=D)
    assert torch.allclose(g[0, 0], s0 - s_bar_hat, atol=1e-9)


@pytest.mark.parametrize("weight_fn", [None, tis_weight(2.0), masked_is_weight(), lambda r: r])
def test_full_head_matches_full_centering(weight_fn):
    torch.manual_seed(1)
    theta = torch.randn(2, 3, 6, dtype=D)
    q = torch.log_softmax(theta + 0.5 * torch.randn(2, 3, 6, dtype=D), -1)
    tok = torch.randint(0, 6, (2, 3))
    adv = torch.tensor([1.0, -1.0], dtype=D)
    ids = torch.arange(6).expand(2, 3, 6)
    sampled_q = q.gather(-1, tok[..., None]).squeeze(-1)
    full = _grad(lambda th: score_centered_objective(torch.log_softmax(th, -1), q, tok, adv, weight_fn=weight_fn), theta)
    topk = _grad(lambda th: top_k_score_centered_objective(
        torch.log_softmax(th, -1), ids, q, tok, sampled_q, adv, weight_fn=weight_fn), theta)
    assert torch.allclose(full, topk, atol=1e-8)


def test_tail_coefficient():
    a = tail_coefficient(torch.tensor([0.2], dtype=D), torch.tensor([0.15], dtype=D))
    assert torch.allclose(a, torch.tensor([0.75], dtype=D))
    # exact IS: alpha = lam * (1 / lam) = 1
    a = tail_coefficient(torch.tensor([0.2], dtype=D), torch.tensor([0.15], dtype=D), lambda r: r)
    assert torch.allclose(a, torch.ones(1, dtype=D))
    # a ratio of 100 is outside [0.5, 5]: the tail is dropped, not rounded into bounds by a floor
    assert tail_coefficient(torch.tensor([2e-6], dtype=D), torch.tensor([2e-8], dtype=D), masked_is_weight()).item() == 0.0
    # empty or slightly negative (rounding) tails stay finite
    for f in (None, tis_weight(), masked_is_weight(), lambda r: r):
        for pt, qt in ((0.0, 0.0), (-1e-7, 1e-7), (1e-7, -1e-7), (0.1, 0.0)):
            assert torch.isfinite(tail_coefficient(torch.tensor([pt]), torch.tensor([qt]), f)).all()


def test_mask_and_validation():
    lp = torch.log_softmax(torch.zeros(1, 2, 3), -1)
    tok = torch.zeros(1, 2, dtype=torch.long)
    out = score_centered_objective(lp, lp, tok, torch.ones(1), mask=torch.tensor([[True, False]]), reduction="none")
    assert out[0, 1] == 0.0
    with pytest.raises(ValueError):
        score_centered_objective(lp, lp, tok, torch.ones(2))
    with pytest.raises(ValueError):
        score_centered_objective(lp, lp, tok, torch.ones(1), reduction="max")
    with pytest.raises(ValueError):
        tis_weight(0.0)
    with pytest.raises(ValueError):
        masked_is_weight(2.0, 1.0)


def test_tail_model_error_shrinks_with_k():
    g = torch.Generator().manual_seed(0)
    t = 5 * torch.randn(64, 50, generator=g, dtype=D)
    s = t + 0.5 * torch.randn(64, 50, generator=g, dtype=D)
    errs, mass = zip(*(tail_model_error(t, s, k) for k in (1, 8, 50)))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-12
    assert mass[0] < mass[1] < mass[2] + 1e-12 and abs(mass[2] - 1) < 1e-12


def _bandit():
    return (torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D), torch.log_softmax(torch.zeros(4, dtype=D), -1), 0.5,
            torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=D))


def test_bandit_fixed_points():
    r, ref, beta, bias = _bandit()
    opt = kl_regularized_optimum(r, ref, beta)

    def kl(lp):
        return float((lp.exp() * (lp - opt)).sum())

    assert kl(train_bandit(bandit_gradient, r, ref, beta, bias)) > 0.05
    assert kl(train_bandit(centered_bandit_gradient, r, ref, beta, bias)) < 1e-6
    assert kl(train_bandit(centered_bandit_gradient, r, ref, beta, bias, cap=1.0)) < 1e-6


def test_centered_gradient_is_the_signal_not_the_true_gradient():
    r, ref, beta, bias = _bandit()
    theta = torch.tensor([0.3, -0.2, 0.1, 0.0], dtype=D)
    logp = torch.log_softmax(theta, -1)
    q = torch.log_softmax(theta + bias, -1)
    R = r - beta * (logp - ref)
    centered = centered_bandit_gradient(theta, r, ref, beta, q)
    assert torch.allclose(centered, drift_signal_decomposition(logp.exp(), q.exp(), R)[1], atol=1e-12)
    true = _grad(lambda th: kl_regularized_value(th, r, ref, beta), theta)
    assert torch.allclose(centered_bandit_gradient(theta, r, ref, beta, logp), true, atol=1e-12)
    assert not torch.allclose(centered, true, atol=1e-3)
