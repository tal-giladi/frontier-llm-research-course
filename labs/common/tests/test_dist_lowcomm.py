"""Tests for frontierlab.dist.lowcomm (lesson 09.6: DiLoCo and streaming DiLoCo)."""

import math

import pytest
import torch

from frontierlab.dist import lowcomm as L

SMALL = dict(steps=12, batch=4, seq=16, hidden=32, layers=1, warmup=2, eval_batches=2, dtype="float64")


def test_outer_gradient_hand_example():
    g = [torch.tensor([1.0, 2.0])]
    w = [[torch.tensor([0.5, 2.5])], [torch.tensor([0.7, 1.5])]]
    (d,) = L.outer_gradient(g, w)
    assert torch.allclose(d, torch.tensor([0.4, 0.0]))


def test_nesterov_matches_torch_sgd():
    torch.manual_seed(0)
    p_ref = torch.randn(5, dtype=torch.float64, requires_grad=True)
    p = p_ref.detach().clone()
    buf = torch.zeros_like(p)
    opt = torch.optim.SGD([p_ref], lr=0.7, momentum=0.9, nesterov=True)
    for _ in range(6):
        g = torch.randn(5, dtype=torch.float64)
        p_ref.grad = g.clone()
        opt.step()
        L.nesterov_step([p], [g], [buf], 0.7, 0.9)
    assert torch.allclose(p, p_ref.detach(), atol=1e-13)


def test_fragment_schedule():
    assert L.fragment_schedule(4, 1, 9) == [(4, 0), (8, 0)]
    s = L.fragment_schedule(6, 3, 18)
    assert s == [(2, 0), (4, 1), (6, 2), (8, 0), (10, 1), (12, 2), (14, 0), (16, 1), (18, 2)]
    for p in range(3):                                   # every fragment synchronised every H steps
        ts = [t for t, q in s if q == p]
        assert all(b - a == 6 for a, b in zip(ts, ts[1:]))
    with pytest.raises(ValueError):
        L.fragment_schedule(5, 2, 10)


def test_comm_accounting():
    dp = L.comm_per_worker(1_000_000, 500, 8, H=1)
    di = L.comm_per_worker(1_000_000, 500, 8, H=25)
    st = L.comm_per_worker(1_000_000, 500, 8, H=25, P=5)
    assert dp["syncs"] == 500 and di["syncs"] == 20 and st["syncs"] == 100
    assert dp["total_bytes"] / di["total_bytes"] == pytest.approx(25)
    assert st["total_bytes"] == pytest.approx(di["total_bytes"])          # same bytes, spread out
    assert di["peak_bytes_per_sync"] / st["peak_bytes_per_sync"] == pytest.approx(5)
    assert L.ring_allreduce_bytes(100, 4, 2) == pytest.approx(300)


def test_fragments_partition():
    params = [torch.zeros(n) for n in (10, 10, 10, 10, 10, 10)]
    fr = L.fragments_of(params, 3)
    assert sorted(i for f in fr for i in f) == list(range(6)) and len(fr) == 3
    assert [sum(params[i].numel() for i in f) for f in fr] == [20, 20, 20]


def test_entropy_floor_matches_sampled_nll():
    T = L.markov_chain(16, seed=3)
    floor = L.entropy_floor(T)
    assert 0 < floor < math.log(4) + 1e-9                     # at most log(successors)
    x = L.sample_chain(T, 64, 400, torch.Generator().manual_seed(0))
    nll = -torch.log(T[x[:, 99:-1], x[:, 100:]]).mean()     # skip the burn-in from a uniform start
    assert float(nll) == pytest.approx(floor, abs=0.03)


def test_diloco_h1_plain_outer_equals_data_parallel_sgd():
    """H = 1, inner SGD, outer SGD with lr 1 and no momentum: averaging parameters == averaging gradients."""
    kw = dict(SMALL, inner="sgd", lr=0.05, workers=3)
    dp = L.run(method="dp", **kw)
    di = L.run(method="diloco", H=1, outer_lr=1.0, outer_momentum=0.0, **kw)
    for a, b in zip(dp.final_params, di.final_params):
        assert torch.allclose(a, b, atol=1e-12, rtol=0)
    assert dp.syncs == di.syncs == SMALL["steps"]


def test_diloco_one_worker_plain_outer_equals_single():
    kw = dict(SMALL, workers=1, H=4)
    single = L.run(method="single", **kw)
    di = L.run(method="diloco", outer_lr=1.0, outer_momentum=0.0, **kw)
    for a, b in zip(single.final_params, di.final_params):
        assert torch.allclose(a, b, atol=1e-12, rtol=0)
    assert di.syncs == 3


def test_streaming_runs_and_counts_syncs():
    r = L.run(method="diloco", workers=2, H=6, fragments=3, **SMALL)
    assert r.syncs == len(L.fragment_schedule(6, 3, SMALL["steps"])) == 6
    assert len(r.evals) == 2 and all(math.isfinite(v) for _, v in r.evals)
