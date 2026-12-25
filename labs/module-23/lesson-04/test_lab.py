from collections import Counter

import pytest
import torch

from frontierlab.dossier import DSV41
from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_layer_plan():
    p = lab.layer_plan(DSV41)
    assert Counter(m for m, _, _ in p) == {"window": 2, "full": 4, "reindex": 4, "reuse": 30}
    assert p[1] == ("window", None, None)
    assert p[7] == ("reuse", 2, 2) and p[8] == ("full", 8, 8)
    assert p[24] == ("reindex", 20, 24) and p[27] == ("reuse", 20, 24)


def test_890_bytes():
    assert lab.kv_bytes_per_token(DSV41) == 890


def test_ledger_reproduces_published_totals():
    t = {k: v / 1e9 for k, v in lab.ledger(DSV41).items()}
    assert t["backbone"] == pytest.approx(552, abs=1)
    assert t["engram"] == pytest.approx(196, abs=1)
    assert t["prefill"] == pytest.approx(8, abs=0.5)
    assert t["decode"] == pytest.approx(16, abs=0.5)


def test_candidates_by_hand():
    s = torch.tensor([9.0, 0, 1, 1, 0, 5, 2, 2, 0.0])              # blocks of 2: 9, 1, 5, 2, and a part-filled 0
    keep = lab.candidate_mask(s, 3, 2)
    assert keep.tolist() == [True, True, False, False, True, True, False, False, True]
    other = torch.tensor([0, 1, 99, 99, 3, 2, 50, 50, 4.0])        # a later layer's own scores
    assert lab.reindex(other, keep, 3).tolist() == [4, 5, 8]


def test_candidates_batched_and_not_modified():
    s = torch.randn(3, 64, generator=torch.Generator().manual_seed(0))
    c = s.clone()
    m = lab.candidate_mask(s, 4, 8)
    assert torch.equal(s, c) and m.sum(-1).tolist() == [32] * 3 and m[:, -8:].all()


def test_window_mask():
    assert lab.window_mask(4, 2).int().tolist() == [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
    assert lab.window_mask(10, 3, start=6).shape == (4, 4)
