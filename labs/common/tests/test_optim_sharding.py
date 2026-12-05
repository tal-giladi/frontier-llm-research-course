"""Tests for frontierlab.optim.sharding (lesson 07.6): whole-matrix ownership and block-aligned shards.

1. Newton-Schulz on row shards is NOT the orthogonalised matrix (the lesson's hand example), while
   gather-then-orthogonalise and ``Owned`` both reduce exactly to single-process ``newton_schulz``.
2. LPT: the lesson's examples, within Graham's bound of the brute-force optimum, tight on 3,3,2,2,2.
3. Communication: ``Owned`` moves nothing in the optimizer step; row shards move about 2 (W-1)/W of every matrix.
4. Block-aligned bounds cover all rows and cut no block, while the even split does.
"""

import itertools

import torch

from frontierlab.model import toy
from frontierlab.optim import cost
from frontierlab.optim.muon import CUBIC, newton_schulz, orthogonal_polar
from frontierlab.optim.sharding import (block_aligned_bounds, blocks_split_by_shards, even_bounds,
                                        gather_scatter_newton_schulz, imbalance, lpt_assign, newton_schulz_costs,
                                        optimizer_step_comm_elements, owned_muon_orthogonalize, rank_loads,
                                        round_robin_assign, shardwise_newton_schulz)

EXACT = dict(schedule=[CUBIC] * 30, dtype=None)


def test_hand_example_shardwise_is_not_orthogonal():
    G = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    right = orthogonal_polar(G)
    assert torch.allclose(right, torch.tensor([[2.0, 1.0], [-1.0, 2.0]], dtype=torch.float64) / 5 ** 0.5,
                          atol=1e-12)
    wrong = shardwise_newton_schulz(G, world_size=2, **EXACT)
    assert torch.allclose(wrong, torch.tensor([[0.5 ** 0.5, 0.5 ** 0.5], [0.0, 1.0]], dtype=torch.float64),
                          atol=1e-6)
    assert abs((wrong @ wrong.T)[0, 1].item() - 0.5 ** 0.5) < 1e-6     # unit rows, 45 degrees apart
    assert not torch.allclose(wrong, right, atol=1e-3)


def test_gather_scatter_reduces_to_single_process():
    torch.manual_seed(0)
    G = torch.randn(10, 6, dtype=torch.float64)
    O, moved = gather_scatter_newton_schulz(G, world_size=4, **EXACT)
    assert torch.equal(O, newton_schulz(G, **EXACT))
    assert moved == 2 * 7 * 6                       # rank 0 holds rows 0..2; the other 7 go there and back


def test_owned_equals_single_process_bitwise_bf16():
    torch.manual_seed(1)
    shapes = dict(zip("qkvo", cost.muon_shapes(toy())[:4]))
    updates = {k: torch.randn(*s) for k, s in shapes.items()}
    owners = dict(zip(shapes, lpt_assign(newton_schulz_costs(list(shapes.values())), 2)))
    out, per_rank = owned_muon_orthogonalize(updates, owners, world_size=2)   # default bf16 quintic
    assert sorted(sum(per_rank, [])) == sorted(shapes)
    for k in shapes:
        assert torch.equal(out[k], newton_schulz(updates[k]))


def test_lpt_lesson_examples():
    costs = [4, 7, 4, 5]
    assert rank_loads(costs, round_robin_assign(costs, 2), 2) == [8.0, 12.0]
    assert sorted(rank_loads(costs, lpt_assign(costs, 2), 2)) == [9.0, 11.0]
    tight = [3, 3, 2, 2, 2]
    assert max(rank_loads(tight, lpt_assign(tight, 2), 2)) == 7.0    # optimum 6: Graham's 7/6 is tight
    experts = [9, 8, 6, 5, 4, 4]
    assert rank_loads(experts, lpt_assign(experts, 3), 3) == [13.0, 12.0, 11.0]


def _optimum(costs, w):
    return min(max(rank_loads(costs, a, w)) for a in itertools.product(range(w), repeat=len(costs)))


def test_lpt_within_graham_bound_of_brute_force():
    g = torch.Generator().manual_seed(2)
    for w in (2, 3):
        for _ in range(25):
            costs = torch.randint(1, 20, (6,), generator=g).tolist()
            lpt, opt = max(rank_loads(costs, lpt_assign(costs, w), w)), _optimum(costs, w)
            assert opt <= lpt <= (4 / 3 - 1 / (3 * w)) * opt + 1e-9


def test_imbalance():
    assert imbalance([5.0, 5.0]) == 1.0
    assert imbalance([12.0, 8.0]) == 1.2


def test_optimizer_comm_counts():
    shapes = [(8, 4), (12, 4)]
    assert optimizer_step_comm_elements(shapes, 4, "owned") == 0
    assert optimizer_step_comm_elements(shapes, 4, "shard") == 2 * (6 * 4) + 2 * (9 * 4)
    assert optimizer_step_comm_elements([(1024, 1024)], 8, "shard") == 2 * 7 * 1024 * 1024 // 8


def test_block_aligned_vs_even():
    flat = even_bounds(512, 3)
    assert flat == [(0, 171), (171, 342), (342, 512)]
    assert blocks_split_by_shards(flat, 128) == 2
    aligned = block_aligned_bounds(512, 3, 128)
    assert aligned == [(0, 256), (256, 384), (384, 512)]
    assert blocks_split_by_shards(aligned, 128) == 0
    for rows, w in [(300, 4), (100, 3), (128, 2)]:
        b = block_aligned_bounds(rows, w, 128)
        assert b[0][0] == 0 and b[-1][1] == rows
        assert all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))
        assert blocks_split_by_shards(b, 128) == 0
