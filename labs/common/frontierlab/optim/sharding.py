"""Optimizer-aware sharding for Muon: whole-matrix ownership and block-aligned shards (lesson 07.6).

ZeRO / FSDP split every tensor into W even, flat pieces. That is harmless for AdamW, whose update is
elementwise, but Muon's Newton-Schulz needs the *whole* matrix. Three placements are modelled, named as in
TorchTitan's FlexShard:

* ``Shard`` - FSDP2's even row split: every rank holds ~1/W of the rows of every matrix.
* ``Owned`` - one rank holds a whole matrix (and its momentum); Muon's update for it needs no communication.
* ``BlockShard`` - split only on quantization-block boundaries, so a block-wise FP8 scale never straddles
  two ranks.

This is a single-process simulation: "ranks" are list indices and communication is counted, not performed.
``newton_schulz`` and ``ns_flops`` are the Module 7 implementations, used unchanged.
"""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence

import torch

from frontierlab.optim.cost import ns_flops
from frontierlab.optim.muon import newton_schulz


def even_bounds(n: int, world_size: int) -> list[tuple[int, int]]:
    """FSDP's even split of ``n`` rows over ``world_size`` ranks; the first ``n % W`` ranks get one more row."""
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    base, extra = divmod(n, world_size)
    bounds, start = [], 0
    for r in range(world_size):
        size = base + (1 if r < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


# ------------------------------------------------------------------------------------------ the problem

def shardwise_newton_schulz(G: torch.Tensor, world_size: int, **ns_kwargs) -> torch.Tensor:
    """The WRONG way: Newton-Schulz on each rank's row shard separately. ``(m, n)`` in, ``(m, n)`` out.

    Each shard comes out orthogonal on its own, but rows from different shards are not orthogonal to each
    other, so the stacked result is not the orthogonalised matrix.
    """
    parts = [G[a:b] for a, b in even_bounds(G.size(0), world_size) if b > a]
    return torch.cat([newton_schulz(p, **ns_kwargs) for p in parts], dim=0)


def gather_scatter_newton_schulz(G: torch.Tensor, world_size: int, owner: int = 0,
                                 **ns_kwargs) -> tuple[torch.Tensor, int]:
    """The correct but communicating way under row shards: gather to ``owner``, orthogonalise, scatter back.

    Returns ``(result, elements_moved)``; ``elements_moved = 2 * (numel - owner_rows * n)``, about
    ``2 (W-1)/W * numel``.
    """
    bounds = even_bounds(G.size(0), world_size)
    full = torch.cat([G[a:b] for a, b in bounds], dim=0)      # the gather at the owner
    O = newton_schulz(full, **ns_kwargs)
    a, b = bounds[owner]
    return O, 2 * (G.numel() - (b - a) * G.size(1))


# ------------------------------------------------------------------------------- who owns which matrix

def round_robin_assign(costs: Sequence[float], world_size: int) -> list[int]:
    """Owner of item ``i`` is ``i % W``: the naive assignment, blind to cost."""
    return [i % world_size for i in range(len(costs))]


def lpt_assign(costs: Sequence[float], world_size: int) -> list[int]:
    """Longest processing time first: sort by cost, give each item to the least-loaded rank (ties: lowest id).

    Graham (1969): the largest load is at most ``(4/3 - 1/(3W))`` times the optimum.
    Returns ``owners`` with ``owners[i]`` the rank that owns item ``i``.
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    owners = [0] * len(costs)
    heap = [(0.0, r) for r in range(world_size)]
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        load, r = heapq.heappop(heap)
        owners[i] = r
        heapq.heappush(heap, (load + costs[i], r))
    return owners


def rank_loads(costs: Sequence[float], owners: Sequence[int], world_size: int) -> list[float]:
    """Total cost on each rank for an assignment."""
    loads = [0.0] * world_size
    for c, r in zip(costs, owners):
        loads[r] += c
    return loads


def imbalance(loads: Sequence[float]) -> float:
    """``max / mean`` of the per-rank loads; 1.0 is perfect balance. The step waits for the slowest rank."""
    mean = sum(loads) / len(loads)
    return max(loads) / mean if mean > 0 else 1.0


def newton_schulz_costs(shapes: Sequence[tuple[int, int]], steps: int = 5) -> list[int]:
    """Newton-Schulz FLOPs per matrix (``frontierlab.optim.cost.ns_flops``)."""
    return [ns_flops(s, steps) for s in shapes]


def owned_muon_orthogonalize(updates: Mapping[str, torch.Tensor], owners: Mapping[str, int], world_size: int,
                             **ns_kwargs) -> tuple[dict[str, torch.Tensor], list[list[str]]]:
    """Muon's orthogonalisation under ``Owned``: each rank handles only the matrices it owns, locally.

    Returns the orthogonalised updates and, per rank, the names it handled. The result equals single-process
    ``newton_schulz`` on every matrix, because each matrix is still orthogonalised whole and exactly once.
    """
    per_rank: list[list[str]] = [[] for _ in range(world_size)]
    for name in updates:
        per_rank[owners[name]].append(name)
    out = {name: newton_schulz(updates[name], **ns_kwargs) for r in range(world_size) for name in per_rank[r]}
    return out, per_rank


def optimizer_step_comm_elements(shapes: Sequence[tuple[int, int]], world_size: int, placement: str) -> int:
    """Elements Muon's orthogonalisation moves between ranks in one step.

    ``"shard"``: gather + scatter, ``2 (W-1)/W * numel`` per matrix (whole rows, owner = rank 0).
    ``"owned"``: 0. Only the optimizer step is counted: the forward all-gather and the gradient reduction
    happen under both placements.
    """
    if placement == "owned":
        return 0
    if placement != "shard":
        raise ValueError(f"unknown placement {placement!r}")
    total = 0
    for m, n in shapes:
        a, b = even_bounds(m, world_size)[0]
        total += 2 * (m * n - (b - a) * n)
    return total


# ------------------------------------------------------------------------------- block-aligned sharding

def block_aligned_bounds(rows: int, world_size: int, block: int) -> list[tuple[int, int]]:
    """``BlockShard``: split ``rows`` on multiples of ``block`` only, whole blocks dealt as evenly as possible.

    The last block may be partial; ranks can get no rows when there are fewer blocks than ranks.
    """
    n_blocks = -(-rows // block)
    return [(min(a * block, rows), min(b * block, rows)) for a, b in even_bounds(n_blocks, world_size)]


def blocks_split_by_shards(bounds: Sequence[tuple[int, int]], block: int) -> int:
    """How many quantization blocks a shard boundary cuts (each needs an extra collective for its scale)."""
    return sum(1 for a, b in bounds[1:] if b > a and a % block != 0)
