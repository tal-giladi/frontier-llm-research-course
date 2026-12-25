"""A six-layer toy transformer that multiplies permutations (given; you do not edit it).

Input: S random elements of the six-element group S3. Target at every position: the product of all
elements so far. The product is not commutative, so later positions need more sequential composition,
and extra depth can help.
"""

from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

S = 12
LAYERS, CORE, CYCLES = 6, range(2, 4), 2
_E = list(permutations(range(3)))
N = len(_E)
MUL = torch.tensor([[_E.index(tuple(b[a[i]] for i in range(3))) for b in _E] for a in _E])


def batch(size, g):
    x = torch.randint(N, (size, S), generator=g)
    y = [x[:, 0]]
    for t in range(1, S):
        y.append(MUL[y[-1], x[:, t]])
    return x, torch.stack(y, 1)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.heads = heads

    def forward(self, x):
        B, S, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, S, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, d))
        return x + self.ffn(self.n2(x))


class Gate(nn.Module):
    """One scalar per token; starts at beta = 0.5 (zero weight, zero bias), like the NeMo reference init."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return torch.sigmoid(self.lin(F.rms_norm(x, x.shape[-1:])))


class Toy(nn.Module):
    """mode: 'plain' (one pass), 'gated' or 'overwrite' (two passes over the core layers)."""

    def __init__(self, loop_region, mode="plain", d=48, heads=4):
        super().__init__()
        self.emb, self.pos = nn.Embedding(N, d), nn.Parameter(torch.randn(S, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(LAYERS))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, N, bias=False)
        self.gates = nn.ModuleList(Gate(d) for _ in range(CYCLES))
        self.loop_region, self.mode = loop_region, mode

    def core(self, x):
        for i in CORE:
            x = self.blocks[i](x)
        return x

    def forward(self, idx, trace=None):
        x = self.emb(idx) + self.pos
        for i in range(CORE.start):
            x = self.blocks[i](x)
        if self.mode == "plain":
            x = self.core(x)
        else:
            x = self.loop_region(x, self.core, self.gates, self.mode == "overwrite", trace)
        for i in range(CORE.stop, LAYERS):
            x = self.blocks[i](x)
        return self.head(self.norm(x))


def train(model, steps, seed, lr, size=64):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.05, 1 - s / steps))
    for _ in range(steps):
        x, y = batch(size, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def accuracy(model, size=4096, seed=999):
    """Accuracy at each of the S positions (chance is 1/6)."""
    x, y = batch(size, torch.Generator().manual_seed(seed))
    return (model(x).argmax(-1) == y).float().mean(0).tolist()
