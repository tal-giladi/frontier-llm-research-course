"""Lab 07.6 — Sharding Muon. Fill in the TODOs; run `pytest labs/module-07/lesson-06` to check.

Shapes: a Muon matrix is (m, n) = (fan_out, fan_in). "Ranks" are list indices; nothing is sent over a
network, communication is counted. Use ``frontierlab.optim.muon.newton_schulz`` unchanged; pass its keyword
arguments (``schedule``, ``dtype``) through.
"""

from __future__ import annotations

import torch

from frontierlab.optim.muon import newton_schulz


def even_bounds(n: int, world_size: int) -> list[tuple[int, int]]:
    """FSDP's even split of n rows: the first n % W ranks get one extra row. Given (no TODO)."""
    base, extra = divmod(n, world_size)
    bounds, start = [], 0
    for r in range(world_size):
        size = base + (1 if r < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def shardwise_newton_schulz(G: torch.Tensor, world_size: int, **ns_kwargs) -> torch.Tensor:
    """The wrong way: run newton_schulz on each rank's row shard (even_bounds) and stack the results.

    Skip empty shards. (m, n) in, (m, n) out.
    """
    raise NotImplementedError("TODO 1: Newton-Schulz per row shard")


def lpt_assign(costs: list[float], world_size: int) -> list[int]:
    """Longest processing time first. Visit items from most to least expensive (ties: lower index first) and
    give each to the rank with the smallest total so far (ties: lowest rank id). Return owners[i] for item i.
    """
    raise NotImplementedError("TODO 2: LPT assignment")


def rank_loads(costs: list[float], owners: list[int], world_size: int) -> list[float]:
    """Total cost per rank for an assignment (floats)."""
    raise NotImplementedError("TODO 3: per-rank loads")


def optimizer_step_comm_elements(shapes: list[tuple[int, int]], world_size: int, placement: str) -> int:
    """Elements Muon's optimizer step moves between ranks.

    "owned": 0. "shard": for each matrix, the owner (rank 0, holding its even_bounds rows) receives every
    other row and sends the same rows of the result back: 2 * (m * n - owner_rows * n).
    Any other placement: raise ValueError.
    """
    raise NotImplementedError("TODO 4: optimizer-step communication")


def block_aligned_bounds(rows: int, world_size: int, block: int) -> list[tuple[int, int]]:
    """BlockShard: deal whole blocks of `block` rows with even_bounds over the number of blocks
    (ceil(rows / block)), then convert block indices to row indices, clipping at `rows`.
    """
    raise NotImplementedError("TODO 5: block-aligned shard bounds")


def blocks_split_by_shards(bounds: list[tuple[int, int]], block: int) -> int:
    """Number of quantization blocks cut by a shard boundary: a non-empty shard after the first whose start
    is not a multiple of `block`.
    """
    raise NotImplementedError("TODO 6: count cut blocks")
