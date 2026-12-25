"""Two toys for the two correction rules.

A. Why a non-deterministic top-k hurts: the trainer and the sampler run the SAME weights, but break
   ties among rounded indexer scores differently. How many tokens then fail the pop test?
B. How much of a batch each rule keeps as the policy moves away from the one that sampled it.
"""

from pathlib import Path

import torch

from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))
g = torch.Generator().manual_seed(0)
Q, S, D, V, K = 400, 4096, 32, 64, 128

keys, vals = torch.randn(S, D, generator=g), torch.randn(S, D, generator=g)
q, head = torch.randn(Q, D, generator=g), torch.randn(D, V, generator=g)
index_scores = (q @ torch.randn(D, D, generator=g) / D**0.5) @ keys.T


def logprobs(step, tie_seed):
    """Rounded index scores; tie_seed None = always the same order, else random order among equal scores."""
    s = (index_scores / step).round()
    if tie_seed is not None:
        s = s + 0.5 * torch.rand(s.shape, generator=torch.Generator().manual_seed(tie_seed))
    top = torch.sort(s, stable=True, dim=-1, descending=True).indices[:, :K]
    att = ((q[:, None] * keys[top]).sum(-1) / D**0.5).softmax(-1)
    return ((att[..., None] * vals[top]).sum(1) @ head / 1.5).log_softmax(-1), top


print("A. same weights, two top-k runs")
print("score rounding   ties broken   selections shared   mean |log-ratio|   tokens popped (beta 2)")
for step in (1.0, 4.0, 8.0):
    for name, seeds in (("the same way", (None, None)), ("at random", (1, 2))):
        (a, ta), (b, tb) = logprobs(step, seeds[0]), logprobs(step, seeds[1])
        tok = torch.multinomial(b.exp(), 1, generator=torch.Generator().manual_seed(3))
        la, lb = a.gather(1, tok), b.gather(1, tok)
        share = torch.tensor([len(set(x.tolist()) & set(y.tolist())) / K for x, y in zip(ta, tb)]).mean()
        print(f"{step:14.1f}   {name:12s}  {share:18.1%}  {(la - lb).abs().mean():17.4f}  "
              f"{1 - lab.pop_mask(la, lb).float().mean():22.1%}")

print("\nB. policy drift: share of sampled tokens each rule still trains on")
print("logit drift (std)   pop, beta 2   double-sided 0.2 / 0.28")
base = torch.randn(20_000, V, generator=g) * 2
noise = torch.randn(base.shape, generator=g)
tok = torch.multinomial(base.softmax(-1), 1, generator=g)
old = base.log_softmax(-1).gather(1, tok)
for d in (0.05, 0.1, 0.2, 0.4, 0.8):
    new = (base + d * noise).log_softmax(-1).gather(1, tok)
    print(f"{d:17.2f}   {lab.pop_mask(new, old).float().mean():11.1%}   "
          f"{(lab.double_sided_weight(new, old, 0.2, 0.28) > 0).float().mean():23.1%}")
