import sys
from pathlib import Path

import pytest
import torch

import frontierlab.kernels  # noqa: F401  (before triton)
from frontierlab.kernels.harness import Case, all_ok, ce_cases, check_ce, report
from frontierlab.kernels.reference import ce_reference
from frontierlab.labkit import load_target

pytest.importorskip("triton", reason="Triton not installed: pip install -r labs/module-21/requirements.txt")
lab = load_target(__file__)


def _cases(c):
    cases = ce_cases(block=64, dtypes=(torch.float32, torch.float16), softcap=c)
    cases.append(Case("logits ~ 40 N(0,1)", 6, 131, scale=40.0, kw={"softcap": c}))
    return cases


def test_softcap_by_hand():
    # x = (1, 3, 2, 5), y = 1, c = 4: z = 4 tanh(x / 4)
    x = torch.tensor([[1.0, 3.0, 2.0, 5.0]])
    loss, grad = lab.ce_softcap(x.clone(), torch.tensor([1]), softcap=4.0, block=2)
    ref_loss, ref_grad = ce_reference(x, torch.tensor([1]), softcap=4.0)
    assert abs(float(loss) - float(ref_loss)) < 1e-5
    assert float((grad.double() - ref_grad).abs().max()) < 1e-6


@pytest.mark.parametrize("c", [30.0, 5.0])
def test_softcap_passes_the_harness(c):
    rows = check_ce(lambda *a, **k: lab.ce_softcap(*a, **k, block=64), _cases(c))
    assert all_ok(rows), "\n" + report(rows)


def test_the_pr_kernel_fails_the_harness_but_passes_its_own_test():
    sys.path.insert(0, str(Path(__file__).parent))
    import pr_softcap
    pr_softcap.test_softcap_loss()                                # the author's test passes ...
    rows = check_ce(lambda *a, **k: pr_softcap.ce_softcap_pr(*a, **k, block=64), _cases(5.0))
    failed = {r["case"] for r in rows if not r["ok"]}
    assert "V < BLOCK" in failed and "V = 2 * BLOCK" in failed     # ... the harness does not
