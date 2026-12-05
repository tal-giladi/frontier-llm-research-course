import math

import pytest
import torch

import frontierlab.kernels  # noqa: F401  (before triton)
from frontierlab.kernels import cost
from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_program_reads():
    assert lab.program_reads(1, 10, 10, 4) == [(10, 4), (14, 4), (18, 2)]
    assert lab.program_reads(0, 64, 37, 64) == [(0, 37)]
    # padded vocab: stride 128, V = 100
    assert lab.program_reads(3, 128, 100, 32) == [(384, 32), (416, 32), (448, 32), (480, 4)]


@pytest.mark.parametrize("args", [(2, 10, 4, 1, True), (2, 10, 4, 1, False), (8192, 32768, 2, 0, True),
                                  (4096, 151936, 2, 1000, True)])
def test_kernel_hbm_bytes(args):
    n, v, b, ig, grad = args
    assert lab.kernel_hbm_bytes(n, v, b, ig, grad) == cost.ce_kernel_bytes(n, v, b, ig, grad)


def test_liger_chunk_size():
    assert lab.liger_chunk_size(4096 * 4, 32000, 4096) == 2048        # the example in Liger's comment
    assert lab.liger_chunk_size(32768, 32768, 768) == 1024            # Baseline-0 main path
    for args in ((100, 1000, 4096), (5000, 151936, 2048, 2), (33, 50000, 512)):
        assert lab.liger_chunk_size(*args) == cost.liger_chunk_size(*args)


def test_online_lse_matches_logsumexp():
    steps = lab.online_lse([1.0, 3.0, 2.0, 5.0], 2)
    assert len(steps) == 2
    assert abs(steps[0][0] - 3.0) < 1e-12 and abs(steps[0][1] - (math.exp(-2) + 1)) < 1e-12
    m, d = steps[-1]
    assert abs(m + math.log(d) - 5.185182452603812) < 1e-12
    torch.manual_seed(0)
    row = (torch.randn(37, dtype=torch.float64) * 5).tolist()
    m, d = lab.online_lse(row, 8)[-1]
    assert abs(m + math.log(d) - torch.logsumexp(torch.tensor(row, dtype=torch.float64), 0).item()) < 1e-10


def test_gradient_row_matches_the_kernel():
    pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")
    from frontierlab.kernels.cross_entropy import ce_forward
    g = lab.gradient_row([1.0, 3.0, 2.0, 5.0], 1, 2)
    assert abs(sum(g)) < 1e-12 and abs(g[1] - (-0.88754) / 2) < 1e-5
    torch.manual_seed(1)
    z = torch.randn(3, 21, dtype=torch.float64) * 3
    t = torch.tensor([4, -100, 20])
    _, _, grad = ce_forward(z.clone(), t, block=8)
    for i in (0, 2):
        ref = torch.tensor(lab.gradient_row(z[i].tolist(), int(t[i]), 2), dtype=torch.float64)
        assert float((grad[i] - ref).abs().max()) < 1e-7
    assert float(grad[1].abs().max()) == 0.0                         # the ignored row is zeroed
