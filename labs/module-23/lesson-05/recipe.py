"""The recipe's numbers, and three toys: balanced updates, per-modality balancing, cache formats."""

from pathlib import Path

import torch

from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))
g = torch.Generator().manual_seed(0)

print("tokens     step       learning rate")
for t in (0.1e12, 0.2012e12, 28e12, 31e12, 34e12, 37e12, 40e12, 45e12):
    print(f"{t/1e12:6.2f}T  {t/100.6e6:9,.0f}  {lab.lr_at(t):.2e}")

print("\nA. update of a 20,000 x 64 table; token frequencies are Zipfian, features have unequal scale")
freq = 1 / torch.arange(1, 20_001).float()
u = torch.randn(20_000, 64, generator=g) * freq.sqrt()[:, None] * torch.logspace(0, -1.5, 64)
u /= u.pow(2).mean().sqrt()
rows = lambda z: z.pow(2).mean(1).sqrt()                          # noqa: E731
cols = lambda z: z.pow(2).mean(0).sqrt()                          # noqa: E731
print("                               row RMS max/min   column RMS max/min")
for name, z in (("raw momentum", u), ("row normalisation only", u / rows(u)[:, None]),
                ("Sinkhorn, 3 steps", lab.sinkhorn_balance(u, 3)), ("Sinkhorn, 11 steps", lab.sinkhorn_balance(u, 11))):
    r, c = rows(z), cols(z)
    print(f"  {name:28s} {r.max()/r.min():14.2f}   {c.max()/c.min():16.3f}")

print("\nB. 64 experts, top-4, 87.5% text and 12.5% image tokens with different routing preferences")
E, K, n = 64, 4, 8192
pref = torch.randn(2, E, generator=g) * 0.5
is_img = torch.arange(n) % 8 == 0


def route(shared):
    bias, late = torch.zeros(2, E), torch.zeros(2, E)
    for step in range(1500):
        scores = torch.sigmoid(pref[is_img.long()] + torch.randn(n, E, generator=g))
        top = (scores + bias[is_img.long()]).topk(K, -1).indices
        counts = torch.stack([torch.bincount(top[~is_img].flatten(), minlength=E),
                              torch.bincount(top[is_img].flatten(), minlength=E)])
        bias = lab.update_bias(counts=counts.sum(0, keepdim=True).expand(2, -1) if shared else counts, bias=bias)
        if step >= 1400:
            late += counts
    return late, late.sum(0, keepdim=True)


print("busiest expert / mean load     all tokens   text   image")
for name, shared in (("one shared bias", True), ("one bias per modality", False)):
    per, both = route(shared)
    load = lambda c: (c.max(-1).values / c.mean(-1)).tolist()     # noqa: E731
    print(f"  {name:28s} {load(both)[0]:8.2f} {load(per)[0]:7.2f} {load(per)[1]:7.2f}")

print("\nC. quantising RMS-normalised 512-channel latents (some channels much larger)")
x = torch.randn(4096, 512, generator=g) * torch.exp(0.8 * torch.randn(512, generator=g))
x /= x.pow(2).mean(-1, keepdim=True).sqrt()


def mxfp4(v):                                                     # one power-of-two scale per 32 values
    b = v.unflatten(-1, (-1, 32))
    s = 2.0 ** (b.abs().amax(-1, keepdim=True).log2().floor() - 2)
    lv = torch.tensor(lab.E2M1)
    return (lv[((b.abs() / s)[..., None] - lv).abs().argmin(-1)] * s * b.sign()).flatten(-2)


print(f"largest magnitude {x.abs().max():.1f} (bound sqrt(512) = {512**0.5:.1f}; format limit 448 x 6 = {448*6})")
for name, q, bits in (("E2M1, scale per 16 (main KV)", lab.quantize_e2m1, 4.5), ("E2M1, scale per 32", lambda v: lab.quantize_e2m1(v, 32), 4.25),
                      ("MXFP4, power-of-two per 32", mxfp4, 4.25)):
    err = ((q(x) - x).pow(2).sum() / x.pow(2).sum()).sqrt()
    print(f"  {name:30s} {bits} bits/value, relative error {err:.3f}")
