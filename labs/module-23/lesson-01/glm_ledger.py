"""Print GLM-5.4's parameter and cache ledger, and what its released gate weights imply."""

import math
from pathlib import Path

import torch

from frontierlab.dossier import GLM54 as G
from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))

t = lab.ledger(G)
print(f"layers stored {t['layers']}, applied {t['applied_layers']}")
print(f"parameters stored {t['stored']/1e9:.1f}B | read once per token {t['active']/1e9:.1f}B | "
      f"applied per token {t['applied']/1e9:.1f}B ({t['applied']/t['active']-1:+.0%} compute)")
for s in (32_768, 202_752, 1_048_576):
    first, loop, full = lab.kv_bytes(G, s)
    print(f"context {s:>9,}: cache {first/1e9:6.2f} GB | loop bank {loop/1e6:.2f} MB (a full one: {full/1e9:5.2f} GB)")

print("\nreleased damp gates (pass 1, pass 2)")
g = torch.Generator().manual_seed(0)
for name, b, wn in zip(("pass 1", "pass 2"), G["gate_bias"], G["gate_weight_norm"]):
    z = torch.randn(100_000, generator=g) * wn + b      # RMS-normalised input in a random direction
    beta = torch.sigmoid(z)
    lo, hi = beta.quantile(0.05), beta.quantile(0.95)
    top = wn * math.sqrt(G["hidden"])
    print(f"{name}: beta from the bias alone {torch.sigmoid(torch.tensor(b)):.4f}; random direction 5-95% "
          f"{lo:.3f}-{hi:.3f}; largest possible |w.x| {top:.1f}")
