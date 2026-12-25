import pytest
import torch

from frontierlab.dossier import GLM54
from frontierlab.labkit import load_target

lab = load_target(__file__)


def test_loop_by_hand():
    core = lambda x: 2 * x                                       # noqa: E731
    half = [lambda x: torch.full((1, 1), 0.5)] * 2
    x = torch.tensor([[3.0, 4.0]])
    trace = []
    out = lab.loop_region(x, core, half, trace=trace)            # x1 = 1.5x, x2 = 2.25x
    assert torch.allclose(out, 2.25 * x)
    assert trace == [(pytest.approx(7.5), 0.5), (pytest.approx(11.25), 0.5)]
    assert torch.allclose(lab.loop_region(x, core, half, overwrite=True), 4 * x)


def test_gate_reads_the_input_of_its_own_pass():
    seen = []
    gate = lambda x: (seen.append(x.clone()), torch.ones(1, 1))[1]   # noqa: E731
    lab.loop_region(torch.ones(1, 2), lambda x: x + 1, [gate, gate])
    assert [s[0, 0].item() for s in seen] == [1.0, 2.0]


def test_iso_compute():
    assert lab.iso_compute_steps(600, 6, 2, 2) == 800
    assert lab.iso_compute_steps(1000, 78, 28, 2) == 1359


def test_stages():
    idx, body = "layers.6.self_attn.indexer.wk.weight", "layers.6.mlp.gate.weight"
    assert [lab.trainable(idx, s) for s in ("dsa_warmup", "dsa_joint", "rl")] == [True, True, False]
    assert [lab.trainable(body, s) for s in ("dsa_warmup", "dsa_joint", "rl")] == [False, True, True]


def test_indexer_source_matches_glm_config():
    src = [lab.indexer_source(i, GLM54["index_lead_full"], GLM54["index_every"]) for i in range(78)]
    assert src[:12] == [0, 1, 2, 2, 2, 2, 6, 6, 6, 6, 10, 10]
    assert len(set(src)) == 21 and src[77] == 74


def test_conversion_budget():
    warm, total = lab.conversion_tokens(1000, 14, 202_752, 20 * 10**9)
    assert warm == 2_838_528_000 and total == 22_838_528_000
