import math

import pytest
import torch

from frontierlab.labkit import load_target

lab = load_target(__file__)
B = (25, 50, 75, 100)


def test_coefficient_decays_by_one_over_e_per_tau_levels():
    c = [lab.penalty_coefficient(b, B, 0.2, 1.0) for b in B]
    assert c[0] == pytest.approx(0.2) and c[1] == pytest.approx(0.2 / math.e) and c[3] == pytest.approx(0.2 / math.e**3)
    assert lab.penalty_coefficient(75, B, 0.2, 2.0) == pytest.approx(0.2 / math.e)


def test_length_reward_is_capped():
    assert lab.length_reward(10_000, 25, B, 0.2, 1.0, 10_000, 0.5) == pytest.approx(-0.2)
    assert lab.length_reward(100_000, 25, B, 0.2, 1.0, 10_000, 0.5) == -0.5


def test_efforts_are_never_compared():
    a = lab.subgroup_advantages([1.0, 0.0, 0.9, 0.7], [100, 100, 25, 25])
    assert torch.allclose(a, torch.tensor([0.5, -0.5, 0.1, -0.1], dtype=torch.float64))


def test_dispatch_counts_samples_from_any_group():
    d = lab.SampleDispatcher(4)
    assert [d.finished(n) for n in (3, 1, 0, 9, 3)] == [0, 1, 0, 2, 1]


def test_stale_tokens_only():
    assert lab.stale_mask(torch.tensor([[3, 3, 5, 6]]), 6, 1).tolist() == [[False, False, True, True]]


def test_distillation_picks_the_teacher_by_domain():
    s = torch.zeros(2, 1, 2, requires_grad=True)
    t = {"math": torch.tensor([[[0.0, 0.0]]] * 2), "code": torch.tensor([[[math.log(3), 0.0]]] * 2)}
    loss = lab.distill_loss(s, t, ["math", "code"], torch.tensor([[1.0], [1.0]]))
    want = 0.5 * (0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25))
    assert loss.item() == pytest.approx(want)
    loss.backward()
    assert s.grad[0].abs().max() < 1e-7 and s.grad[1, 0, 0] < 0
    assert lab.distill_loss(s, t, ["math", "code"], torch.tensor([[1.0], [0.0]])).item() == pytest.approx(0, abs=1e-7)


def test_critical_path():
    dur = {"plan": 10, "api": 60, "ui": 40, "tests": 20}
    needs = {"api": ["plan"], "ui": ["plan"], "tests": ["api", "ui"]}
    assert lab.critical_path(dur, needs) == 90
