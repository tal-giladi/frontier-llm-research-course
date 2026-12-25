import pytest
import torch

from frontierlab.dossier import GLM54
from frontierlab.labkit import load_target

lab = load_target(__file__)


def rand(*s, seed=0):
    return torch.randn(*s, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_one_layer_matches_the_released_tensors():
    assert len(lab.indexer_layers(GLM54)) == 21
    dense, moe = lab.layer_params(GLM54, 5), lab.layer_params(GLM54, 0)
    attn = 6144 * 2048 + 16384 * 2048 + 576 * 6144 + 28672 * 512 + 6144 * 16384
    assert dense[0] == attn + 257 * 3 * 6144 * 2048 + 256 * 6144
    index = 4096 * 2048 + 128 * 6144 + 32 * 6144
    assert moe == (attn + index + 3 * 6144 * 12288,) * 2


def test_ledger_reproduces_published_totals():
    t = lab.ledger(GLM54)
    assert (t["layers"], t["applied_layers"]) == (78, 106)
    assert t["stored"] / 1e9 == pytest.approx(744, abs=1.5)      # SGLang cookbook: 744B
    assert t["active"] / 1e9 == pytest.approx(42, abs=1.5)       # ours, with embeddings; GLM-5 report: 40B without them
    assert t["applied"] / 1e9 == pytest.approx(56, abs=1.5)      # applied with the loop; not a published figure


def test_kv_loop_bank_is_constant():
    first, loop, full = lab.kv_bytes(GLM54, 2**20)
    assert first == 47_616 * 2**20
    assert loop == 28 * 128 * 576
    assert full == 28 * 576 * 2**20
    assert lab.kv_bytes(GLM54, 1000)[1] == loop
    assert lab.kv_bytes(GLM54, 50)[1] == 28 * 50 * 576


def test_damp_gate_by_hand():
    x, h = torch.tensor([[3.0, 4.0]]), torch.tensor([[13.0, -6.0]])
    out, beta = lab.damp(x, h, torch.zeros(2), torch.tensor(0.0))
    assert beta.shape == (1, 1) and beta.item() == pytest.approx(0.5)
    assert torch.allclose(out, torch.tensor([[8.0, -1.0]]))
    out, beta = lab.damp(x, h, torch.zeros(2), torch.tensor(50.0))
    assert torch.allclose(out, h)
    # the gate reads a normalised input: scaling x must not change beta
    w = torch.tensor([0.3, -0.7])
    assert lab.damp(x, h, w, 0.1)[1].item() == pytest.approx(lab.damp(100 * x, h, w, 0.1)[1].item(), abs=1e-4)


def test_two_banks_share_one_softmax_and_stay_causal():
    S, d = 12, 4
    q, k1, v1, k2, v2 = (rand(S, d, seed=s) for s in range(5))
    idx = torch.full((S, 3), -1)
    for t in range(S):
        idx[t, :min(3, t + 1)] = torch.randperm(t + 1, generator=torch.Generator().manual_seed(t))[:3]
    out = lab.two_bank_attention(q, k1, v1, idx, k2, v2, window=4)
    t = 7
    keys = torch.cat([k1[idx[t]], k2[4:8]])
    p = (keys @ q[t] / d**0.5).softmax(0)
    assert torch.allclose(out[t], p @ torch.cat([v1[idx[t]], v2[4:8]]))
    k2b, v2b = k2.clone(), v2.clone()
    k2b[8:] += 5
    v2b[:4] += 5                                                 # the future, and beyond the window
    assert torch.allclose(lab.two_bank_attention(q, k1, v1, idx, k2b, v2b, 4)[t], out[t])
