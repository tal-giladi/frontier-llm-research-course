import pytest
import torch

from frontierlab.dist import lowcomm as ref
from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_outer_gradient():
    g = [torch.tensor([1.0, 2.0]), torch.tensor([[3.0]])]
    w = [[torch.tensor([0.5, 2.5]), torch.tensor([[1.0]])], [torch.tensor([0.7, 1.5]), torch.tensor([[2.0]])]]
    before = [t.clone() for t in g]
    d = lab.outer_gradient(g, w)
    assert torch.allclose(d[0], torch.tensor([0.4, 0.0])) and torch.allclose(d[1], torch.tensor([[1.5]]))
    assert all(torch.equal(a, b) for a, b in zip(g, before))
    torch.manual_seed(1)
    g = [torch.randn(3, 4, dtype=torch.float64)]
    w = [[torch.randn(3, 4, dtype=torch.float64)] for _ in range(5)]
    assert torch.allclose(lab.outer_gradient(g, w)[0], ref.outer_gradient(g, w)[0], atol=1e-14)


def test_nesterov_matches_torch():
    torch.manual_seed(0)
    p_ref = torch.randn(7, dtype=torch.float64, requires_grad=True)
    p, buf = p_ref.detach().clone(), torch.zeros(7, dtype=torch.float64)
    opt = torch.optim.SGD([p_ref], lr=0.7, momentum=0.9, nesterov=True)
    for _ in range(5):
        g = torch.randn(7, dtype=torch.float64)
        p_ref.grad = g.clone()
        opt.step()
        lab.nesterov_step([p], [g], [buf], 0.7, 0.9)
    assert torch.allclose(p, p_ref.detach(), atol=1e-13)


def test_nesterov_hand_example():
    p, b = torch.tensor([1.0]), torch.tensor([0.0])
    lab.nesterov_step([p], [torch.tensor([0.2])], [b], 0.7, 0.9)
    assert float(b) == pytest.approx(0.2) and float(p) == pytest.approx(1.0 - 0.7 * (0.2 + 0.18))


def test_fragment_schedule():
    assert lab.fragment_schedule(4, 1, 9) == [(4, 0), (8, 0)]
    for H, P, n in ((6, 3, 18), (100, 4, 450), (10, 10, 35)):
        assert lab.fragment_schedule(H, P, n) == ref.fragment_schedule(H, P, n)
    with pytest.raises(ValueError):
        lab.fragment_schedule(5, 2, 10)


def test_comm_per_worker():
    for args in ((10**6, 500, 8, 1, 1), (10**6, 500, 8, 25, 1), (10**6, 500, 8, 25, 5), (12345, 77, 3, 7, 1)):
        a, b = lab.comm_per_worker(*args), ref.comm_per_worker(*args)
        assert a["syncs"] == b["syncs"]
        assert a["total_bytes"] == pytest.approx(b["total_bytes"])
        assert a["peak_bytes_per_sync"] == pytest.approx(b["peak_bytes_per_sync"])
    assert lab.comm_per_worker(100, 10, 4, H=1, bytes_per_elem=2)["total_bytes"] == pytest.approx(3000)


def test_training_with_your_ops_matches_reference():
    kw = dict(method="diloco", workers=2, H=3, fragments=3, steps=6, batch=2, seq=8, hidden=32, layers=1,
              warmup=1, eval_batches=1, dtype="float64")
    a, b = ref.run(ops=lab, **kw), ref.run(**kw)
    assert a.syncs == b.syncs
    for x, y in zip(a.final_params, b.final_params):
        assert torch.allclose(x, y, atol=1e-12, rtol=0)
