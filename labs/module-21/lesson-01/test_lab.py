import pytest
import torch

import frontierlab.kernels  # noqa: F401  (before triton)
from frontierlab.kernels import cost
from frontierlab.kernels.reference import rmsnorm_reference
from frontierlab.labkit import load_target

pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")
lab = load_target(__file__)


def test_add_program_elements():
    assert lab.add_program_elements(2, 4, 10) == [8, 9]
    assert lab.add_program_elements(0, 4, 10) == [0, 1, 2, 3]
    assert lab.add_program_elements(3, 4, 10) == []                  # a program past the end loads nothing
    assert lab.add_program_elements(1, 1024, 1500) == list(range(1024, 1500))


@pytest.mark.parametrize("n_rows,n_cols,dtype", [(5, 37, torch.float32), (3, 768, torch.float32),
                                                  (4, 100, torch.float16)])
def test_rmsnorm_matches_float64_reference(n_rows, n_cols, dtype):
    torch.manual_seed(0)
    x, w = torch.randn(n_rows, n_cols).to(dtype), torch.randn(n_cols).to(dtype)
    y = lab.rmsnorm(x, w)
    assert y.shape == x.shape and y.dtype == dtype
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    err = (y.double() - rmsnorm_reference(x, w)).abs().max() / rmsnorm_reference(x, w).abs().max()
    assert float(err) < tol, float(err)


def test_rmsnorm_strided_rows():
    torch.manual_seed(1)
    big, w = torch.randn(4, 64), torch.randn(40)
    x = big[:, :40]                                                  # row stride 64, not 40
    assert float((lab.rmsnorm(x, w).double() - rmsnorm_reference(x, w)).abs().max()) < 1e-5


def test_fusion_saving():
    r = lab.fusion_saving(8 * 1024, 768, 2)
    assert r["fused_bytes"] == cost.rmsnorm_bytes(8 * 1024, 768, 2)
    assert r["unfused_bytes"] == cost.rmsnorm_bytes(8 * 1024, 768, 2, fused=False)
    assert 3.4 < r["ratio"] < 3.6
    assert abs(r["fused_s"] - r["fused_bytes"] / 3.35e12) < 1e-12
