import torch

from frontierlab.interp import weightedit as WE
from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_ablate_direction_by_hand():
    W = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    u = torch.tensor([0.0, 2.0])                      # not unit length: the function must normalise
    W0 = W.clone()
    out = lab.ablate_direction(W, u, 1.0)
    assert torch.equal(W, W0) and out.dtype == W.dtype
    assert torch.allclose(out, torch.tensor([[1.0, 2.0], [0.0, 0.0]]))      # the second row is the u component
    assert torch.allclose(lab.ablate_direction(W, u, 6.0), torch.tensor([[1.0, 2.0], [-15.0, -20.0]]))


def test_ablate_direction_removes_writing_along_u():
    torch.manual_seed(0)
    W, u, x = torch.randn(16, 40), torch.randn(16), torch.randn(40, 7)
    out = lab.ablate_direction(W, u, 1.0)
    uu = u / u.norm()
    assert float((uu @ (out @ x)).abs().max()) < 1e-5          # no input can write along u any more
    assert torch.allclose(out, WE.ablate_direction(W, u, 1.0), atol=1e-6)
    d = out.double() - W.double()
    assert torch.linalg.matrix_rank(d, atol=1e-5).item() == 1   # a rank-one change (up to float32 rounding)


def test_ablate_columns_touches_only_the_listed_columns():
    torch.manual_seed(1)
    W, u = torch.randn(16, 40), torch.randn(16)
    cols = [3, 7, 21]
    out = lab.ablate_columns(W, u, cols, 6.0)
    rest = [j for j in range(40) if j not in cols]
    assert torch.equal(out[:, rest], W[:, rest])
    assert torch.allclose(out, WE.ablate_columns(W, u, cols, 6.0), atol=1e-6)
    uu = u / u.norm()
    assert torch.allclose(uu @ out[:, cols], -5.0 * (uu @ W[:, cols]), atol=1e-4)   # alpha 6: component x (1 - 6)


def test_writer_scores_and_matched_alpha():
    torch.manual_seed(2)
    W, u, r, a = torch.randn(16, 40), torch.randn(16), torch.randn(16), torch.randn(40)
    s = lab.writer_scores(W, u, a)
    assert s.shape == (40,) and torch.allclose(s, WE.writer_scores(W, u, a))
    cols = WE.top_columns(s, 8)
    al = lab.matched_alpha(W, u, r, cols, 6.0)
    assert abs(al - WE.matched_alpha(W, u, r, cols, 6.0)) < 1e-9
    d_u = (lab.ablate_columns(W.double(), u, cols, 6.0) - W.double()).norm()
    d_r = (lab.ablate_columns(W.double(), r, cols, al) - W.double()).norm()
    assert abs(float(d_u - d_r)) < 1e-8


def test_published_edit_analysis_recovers_alpha_and_columns():
    from pathlib import Path
    from frontierlab.labkit import load_path
    pe = load_path(str(Path(__file__).resolve().parent / "published_edit.py"))
    torch.manual_seed(3)
    W, u = torch.randn(32, 120, dtype=torch.float64), torch.randn(32, dtype=torch.float64)
    cols = torch.tensor([2, 9, 40, 77])
    r = pe.analyse(W.numpy(), WE.ablate_columns(W, u, cols, 6.0).numpy())
    assert r["changed_columns"] == 4 and r["rank1_residual"] < 1e-8
    assert abs(r["alpha"] - 6.0) < 1e-8
    assert abs(abs(float(r["u"] @ (u / u.norm()).numpy())) - 1.0) < 1e-8
