import pytest
import torch

import frontierlab.kernels  # noqa: F401  (before triton)
from frontierlab.kernels.harness import all_ok, ce_cases, check_ce, report
from frontierlab.kernels.reference import ce_reference
from frontierlab.labkit import load_target

pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")
lab = load_target(__file__)

F16, BF16 = "float16 input, V = 32 * BLOCK + 3", "bfloat16 input, V = 32 * BLOCK + 3"

# Harness cases that fail on each planted bug (measured in this build with BLOCK = 64; see run_harness.py).
FAILING = {
    1: {"V = 2 * BLOCK + 3 (not a multiple)", "V < BLOCK", "first half of rows ignored", "logits near 1e4",
        "strided rows (padded vocab)", "reduction sum", F16, BF16},
    2: {"strided rows (padded vocab)"},
    3: set(),
    4: {F16, BF16},
    5: {"V = 2 * BLOCK", "V = 2 * BLOCK + 3 (not a multiple)", "V < BLOCK", "first half of rows ignored",
        "logits near 1e4", "strided rows (padded vocab)", F16, BF16},
}


def test_zloss_by_hand():
    # the lesson's worked example: x = (1, 3, 2, 5), y = 1, s = 1e-4, one row
    x = torch.tensor([[1.0, 3.0, 2.0, 5.0]])
    loss, grad = lab.ce_zloss(x.clone(), torch.tensor([1]), lse_square_scale=1e-4, block=2)
    assert abs(float(loss) - (2.185182 + 1e-4 * 5.185182 ** 2)) < 1e-5
    ref_loss, ref_grad = ce_reference(x, torch.tensor([1]), lse_square_scale=1e-4)
    assert float((grad.double() - ref_grad).abs().max()) < 1e-6


@pytest.mark.parametrize("scale", [0.0, 1e-4, 1e-2])
def test_zloss_passes_the_harness(scale):
    rows = check_ce(lab.ce_zloss, ce_cases(block=64, dtypes=(torch.float32, torch.float16), lse_square_scale=scale))
    assert all_ok(rows), "\n" + report(rows)


def test_zloss_gradient_is_not_the_plain_gradient():
    # a kernel that ignores z-loss in the gradient must fail at a large scale
    torch.manual_seed(0)
    x = torch.randn(4, 50) * 3
    t = torch.randint(0, 50, (4,))
    _, g = lab.ce_zloss(x.clone(), t, lse_square_scale=1e-1)
    _, g0 = ce_reference(x, t)
    _, g1 = ce_reference(x, t, lse_square_scale=1e-1)
    assert float((g.double() - g1).abs().max()) < 1e-6 < float((g.double() - g0).abs().max())


def test_bug_diagnosis():
    diag = lab.bug_diagnosis()
    assert set(diag) == {1, 2, 3, 4, 5}, "diagnose all five bugs"
    for k, (case, fix) in diag.items():
        assert isinstance(fix, str) and len(fix) > 10, f"bug {k}: write the fix in one line"
        if not FAILING[k]:
            assert case is None, f"bug {k}: no harness case fails on it at these sizes"
        else:
            assert case is not None and any(case in name for name in FAILING[k]), \
                f"bug {k}: '{case}' is not a case that fails on it"


def test_int32_safe():
    assert lab.int32_safe(32 * 1024, 32768, 32768)                     # 2**30 elements
    assert not lab.int32_safe(16384, 151936, 151936)
    assert lab.int32_safe(14000, 151936, 151936) and not lab.int32_safe(14200, 151936, 151936)
    assert not lab.int32_safe(65537, 32768, 32768)
    assert lab.int32_safe(1, 2**31 - 1, 1)                              # one element at the edge
