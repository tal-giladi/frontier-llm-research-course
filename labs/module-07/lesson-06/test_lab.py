import itertools

import pytest
import torch

from frontierlab.labkit import load_target
from frontierlab.optim.muon import CUBIC, newton_schulz, orthogonal_polar
from frontierlab.optim import sharding as ref

lab = load_target(__file__)
EXACT = dict(schedule=[CUBIC] * 30, dtype=None)


def test_shardwise_hand_example():
    G = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    wrong = lab.shardwise_newton_schulz(G, 2, **EXACT)
    assert torch.allclose(wrong, torch.tensor([[0.5 ** 0.5, 0.5 ** 0.5], [0.0, 1.0]], dtype=torch.float64), atol=1e-6)
    assert not torch.allclose(wrong, orthogonal_polar(G), atol=1e-3)


def test_shardwise_matches_reference_and_skips_empty_shards():
    torch.manual_seed(0)
    G = torch.randn(3, 8, dtype=torch.float64)
    assert torch.equal(lab.shardwise_newton_schulz(G, 5, **EXACT), ref.shardwise_newton_schulz(G, 5, **EXACT))
    assert torch.equal(lab.shardwise_newton_schulz(G, 1, **EXACT), newton_schulz(G, **EXACT))


def test_lpt_examples():
    assert sorted(lab.rank_loads([4, 7, 4, 5], lab.lpt_assign([4, 7, 4, 5], 2), 2)) == [9.0, 11.0]
    assert max(lab.rank_loads([3, 3, 2, 2, 2], lab.lpt_assign([3, 3, 2, 2, 2], 2), 2)) == 7.0
    assert lab.rank_loads([9, 8, 6, 5, 4, 4], lab.lpt_assign([9, 8, 6, 5, 4, 4], 3), 3) == [13.0, 12.0, 11.0]


def test_lpt_matches_reference_on_random_costs():
    g = torch.Generator().manual_seed(3)
    for w in (2, 3, 5):
        for _ in range(20):
            costs = torch.randint(1, 30, (9,), generator=g).tolist()
            assert lab.lpt_assign(costs, w) == ref.lpt_assign(costs, w)
            assert lab.rank_loads(costs, lab.lpt_assign(costs, w), w) == ref.rank_loads(costs, ref.lpt_assign(costs, w), w)


def test_comm_counts():
    shapes = [(8, 4), (12, 4), (7, 3)]
    for w in (1, 2, 4, 8):
        for p in ("owned", "shard"):
            assert lab.optimizer_step_comm_elements(shapes, w, p) == ref.optimizer_step_comm_elements(shapes, w, p)
    with pytest.raises(ValueError):
        lab.optimizer_step_comm_elements(shapes, 2, "replicate")


def test_block_bounds():
    assert lab.block_aligned_bounds(512, 3, 128) == [(0, 256), (256, 384), (384, 512)]
    assert lab.blocks_split_by_shards(ref.even_bounds(512, 3), 128) == 2
    for rows, w, block in itertools.product((100, 300, 512, 1000), (2, 3, 4, 7), (64, 128)):
        b = lab.block_aligned_bounds(rows, w, block)
        assert b == ref.block_aligned_bounds(rows, w, block)
        assert lab.blocks_split_by_shards(b, block) == 0
        flat = ref.even_bounds(rows, w)
        assert lab.blocks_split_by_shards(flat, block) == ref.blocks_split_by_shards(flat, block)
