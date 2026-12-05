"""Reference solution for lab 07.6. Check it with `LAB_TARGET=solution pytest labs/module-07/lesson-06`."""

from __future__ import annotations

import heapq

import torch

from frontierlab.optim.muon import newton_schulz


def even_bounds(n: int, world_size: int) -> list[tuple[int, int]]:
    base, extra = divmod(n, world_size)
    bounds, start = [], 0
    for r in range(world_size):
        size = base + (1 if r < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds


def shardwise_newton_schulz(G: torch.Tensor, world_size: int, **ns_kwargs) -> torch.Tensor:
    parts = [G[a:b] for a, b in even_bounds(G.size(0), world_size) if b > a]
    return torch.cat([newton_schulz(p, **ns_kwargs) for p in parts], dim=0)


def lpt_assign(costs: list[float], world_size: int) -> list[int]:
    owners = [0] * len(costs)
    heap = [(0.0, r) for r in range(world_size)]
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        load, r = heapq.heappop(heap)
        owners[i] = r
        heapq.heappush(heap, (load + costs[i], r))
    return owners


def rank_loads(costs: list[float], owners: list[int], world_size: int) -> list[float]:
    loads = [0.0] * world_size
    for c, r in zip(costs, owners):
        loads[r] += c
    return loads


def optimizer_step_comm_elements(shapes: list[tuple[int, int]], world_size: int, placement: str) -> int:
    if placement == "owned":
        return 0
    if placement != "shard":
        raise ValueError(f"unknown placement {placement!r}")
    total = 0
    for m, n in shapes:
        a, b = even_bounds(m, world_size)[0]
        total += 2 * (m * n - (b - a) * n)
    return total


def block_aligned_bounds(rows: int, world_size: int, block: int) -> list[tuple[int, int]]:
    n_blocks = -(-rows // block)
    return [(min(a * block, rows), min(b * block, rows)) for a, b in even_bounds(n_blocks, world_size)]


def blocks_split_by_shards(bounds: list[tuple[int, int]], block: int) -> int:
    return sum(1 for a, b in bounds[1:] if b > a and a % block != 0)
