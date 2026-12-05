"""Lab 07.6, step 2: who owns which matrix? Load balance and optimizer-step traffic for real Muon shapes.

    python labs/module-07/lesson-06/owned_costs.py               # uses your lab.py
    LAB_TARGET=solution python labs/module-07/lesson-06/owned_costs.py

For the Muon matrices of each preset (``frontierlab.optim.cost.muon_shapes``: q, k, v, o, gate, up, down per
layer) and of one MoE layer with 64 experts, and W = 2 ... 64 simulated ranks, it prints the Newton-Schulz
load imbalance (max / mean FLOPs per rank) for round-robin and for LPT, and the elements Muon's optimizer step
moves under row shards (gather + scatter) and under Owned (zero). It then checks on the toy model that
orthogonalising under Owned gives the same tensors as single-process Newton-Schulz. CPU only, seconds.
"""

import torch

from frontierlab.labkit import load_path, target_path
from frontierlab.model import PRESETS
from frontierlab.optim import cost
from frontierlab.optim.muon import newton_schulz
from frontierlab.optim.sharding import imbalance, newton_schulz_costs, owned_muon_orthogonalize, round_robin_assign

lab = load_path(target_path(__file__))
WORLD = (2, 8, 32, 64, 256)


def table(name, shapes):
    costs = newton_schulz_costs(shapes)
    numel = sum(m * n for m, n in shapes)
    print(f"\n{name}: {len(shapes)} Muon matrices, {numel / 1e6:.1f}M elements, "
          f"{sum(costs) / 1e9:.1f} GFLOP of Newton-Schulz per step")
    print(f"{'W':>4} {'round-robin':>12} {'LPT':>6} {'shard: elements moved':>22} {'owned':>6}")
    for w in WORLD:
        rr = imbalance(lab.rank_loads(costs, round_robin_assign(costs, w), w))
        lpt = imbalance(lab.rank_loads(costs, lab.lpt_assign(costs, w), w))
        moved = lab.optimizer_step_comm_elements(shapes, w, "shard")
        owned = lab.optimizer_step_comm_elements(shapes, w, "owned")
        print(f"{w:>4} {rr:>12.3f} {lpt:>6.3f} {moved / 1e6:>19.1f} M {owned:>6}")


def main():
    for name in ("pilot-30m", "baseline0"):
        table(name, cost.muon_shapes(PRESETS[name]()))
    C, I, E = 1024, 512, 64                       # one MoE layer: 64 experts, 3 matrices each, + attention
    table("MoE layer (64 experts, C=1024, expert I=512)",
          [(C, C)] * 4 + [(I, C), (I, C), (C, I)] * E)

    torch.manual_seed(0)
    shapes = cost.muon_shapes(PRESETS["toy"]())
    updates = {f"m{i}": torch.randn(*s) for i, s in enumerate(shapes)}
    owners = dict(zip(updates, lab.lpt_assign(newton_schulz_costs(shapes), 3)))
    out, per_rank = owned_muon_orthogonalize(updates, owners, world_size=3)
    same = all(torch.equal(out[k], newton_schulz(u)) for k, u in updates.items())
    print(f"\ntoy, 3 ranks owning {[len(r) for r in per_rank]} matrices: "
          f"identical to single-process Newton-Schulz: {same}")


if __name__ == "__main__":
    main()
