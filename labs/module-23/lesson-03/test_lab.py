import math

import pytest
import torch

from frontierlab.labkit import load_target

lab = load_target(__file__)
L = lambda *p: torch.tensor([p]).log()                           # noqa: E731


def test_pop_keeps_the_closed_interval():
    infer = L(0.2, 0.2, 0.2, 0.2)
    assert lab.pop_mask(L(0.2, 0.39, 0.41, 0.09), infer).tolist() == [[True, True, False, False]]


def test_reasoning_loss_by_hand():
    new, old, inf = L(0.45, 0.30, 0.9), L(0.30, 0.30, 0.9), L(0.30, 0.10, 0.9)
    # token 1: r = 1.5 clipped to 1.28; token 2: rho = 3, popped; token 3: padding
    loss = lab.reasoning_loss(new, old, inf, torch.tensor([1.0]), torch.tensor([2]))
    assert loss.item() == pytest.approx(-1.28 / 2)
    # a bad response: min() keeps the unclipped, more negative term
    loss = lab.reasoning_loss(new, old, inf, torch.tensor([-1.0]), torch.tensor([2]))
    assert loss.item() == pytest.approx(1.5 / 2)


def test_popped_tokens_get_no_gradient():
    new = L(0.30, 0.30).requires_grad_()
    lab.reasoning_loss(new, L(0.30, 0.30), L(0.30, 0.10), torch.tensor([1.0]), torch.tensor([2])).backward()
    assert new.grad[0, 0] != 0 and new.grad[0, 1] == 0


def test_double_sided_masks_instead_of_clipping():
    new = L(0.20, 0.26, 0.30, 0.10).requires_grad_()
    w = lab.double_sided_weight(new, L(0.20, 0.20, 0.20, 0.20), 0.2, 0.4)
    assert torch.allclose(w, torch.tensor([[1.0, 1.3, 0.0, 0.0]])) and not w.requires_grad


def test_clean_group():
    v = [[9], [9, 10], [3, 10], [10]]
    ok = [True, True, True, False]
    assert lab.clean_group([1, 0, 1, 0], [True] * 4, [[10]] * 4, 10, 2) == [0, 1, 2, 3]
    assert lab.clean_group([1, 0, 1, 0], ok, v, 10, 2) is None            # 2 of 4 is not more than half
    assert lab.clean_group([1, 0, 1, 0], ok, v, 10, 7) == [0, 1, 2, 0]    # 3 of 4: pad


def test_distillation_advantage():
    s = L(0.5, 0.2).requires_grad_()
    a = lab.distill_advantage(L(0.25, 0.4), s)
    assert torch.allclose(a, torch.tensor([[-math.log(2), math.log(2)]])) and not a.requires_grad


def test_guard_calls_the_judge_only_when_flagged():
    judged, ran = [], []
    judge = lambda c: (judged.append(c), "answer" in c)[1]        # noqa: E731
    run = lambda c: (ran.append(c), "ok")[1]                      # noqa: E731
    rule = lambda c: "cat" in c                                   # noqa: E731
    assert lab.guard("ls", rule, judge, run) == ("ok", False)
    assert lab.guard("cat notes", rule, judge, run) == ("ok", False)
    obs, blocked = lab.guard("cat answer.txt", rule, judge, run)
    assert blocked and isinstance(obs, str) and obs != "ok"
    assert judged == ["cat notes", "cat answer.txt"] and ran == ["ls", "cat notes"]
