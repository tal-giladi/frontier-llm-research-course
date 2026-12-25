"""How wrong is a window cache rebuilt from the last r * n_win tokens? And what the two-level index loses.

A stack of random window-attention layers. Its exact state needs layers * (n_win - 1) + 1 tokens; bounded
replay uses n_win. Weights are random, so this measures the mechanism, not DeepSeek's model.
"""

from pathlib import Path

import torch

from frontierlab.dossier import DSV41
from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))
g = torch.Generator().manual_seed(0)
D, LAYERS, WIN, S = 64, 20, 32, 1024
W = [[torch.linalg.qr(torch.randn(D, D, generator=g))[0] for _ in range(4)] for _ in range(LAYERS)]
x0 = torch.randn(S, D, generator=g)


def run(start, mix, sharp):
    """Window KV input (last WIN tokens) of every layer when only tokens start.. are processed."""
    x, mask, out = x0[start:], lab.window_mask(S, WIN, start), []
    for q, k, v, o in W:
        out.append(x[-WIN:])
        n = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        a = ((n @ q) @ (n @ k).T * sharp / D**0.5).masked_fill(~mask, -torch.inf).softmax(-1)
        x = x + mix * (a @ (n @ v) @ o)
    return out


print(f"{LAYERS} window layers, n_win = {WIN}: relative error of the rebuilt window state")
print("replayed tokens    layer 1   layer 5  layer 10  layer 20")
for mix, sharp, name in ((0.3, 1.0, "small updates"), (1.0, 1.0, "large updates")):
    exact = run(0, mix, sharp)
    print(name)
    for r in (1, 2, 4, 20):
        got = run(max(0, S - r * WIN), mix, sharp)
        e = [((a - b).norm() / b.norm()).item() for a, b in zip(got, exact)]
        print(f"  {r:2d} x n_win ({r * WIN:4d})  " + "  ".join(f"{e[i]:8.4f}" for i in (0, 4, 9, 19)))

print("\nHierarchical index: positions scored per query")
cand = DSV41["candidate_blocks"] * DSV41["candidate_block_size"]
for s in (4_096, 65_536, 1_048_576):
    flat, hier = 5 * s, s + 4 * min(s, cand)
    print(f"  context {s:>9,}: 5 full scans {flat:>9,} | 1 scan + 4 inside candidates {hier:>9,} ({flat / hier:.1f}x)")

print("\nrecall of a later layer's true top-512 inside the first layer's candidates (synthetic scores)")
n, q = 65_536, 16
first = torch.randn(q, n, generator=g)
for rho in (0.3, 0.6, 0.9):
    later = rho * first + (1 - rho**2) ** 0.5 * torch.randn(q, n, generator=g)
    keep = lab.candidate_mask(first, 2048, 8)
    true = later.topk(512, -1).indices
    print(f"  score correlation {rho}: {keep.gather(-1, true).float().mean():.1%} (candidates are 25% of positions)")
