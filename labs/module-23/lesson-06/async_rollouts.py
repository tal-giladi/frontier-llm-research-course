"""Simulate asynchronous rollouts (no model). Sample durations are log-normal; one token = one time unit.

A. Three ways to refill the rollout pool. B. The short-sample bias of the first batches, and discarding.
C. What the effort penalty implies for length.
"""

import heapq
import math
import random
import statistics as st
from pathlib import Path

from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))
G, POOL, BATCH, SIGMA, MU = 8, 512, 256, 1.0, math.log(1000)


def simulate(policy, done_target=20_000, seed=0):
    rng, now, pool, left, order = random.Random(seed), 0.0, [], {}, []
    level, area, lo, hi, gid, t0 = 0, 0.0, POOL, 0, 0, 0.0
    disp = lab.SampleDispatcher(G)

    def launch(prompts):
        nonlocal gid, level
        for _ in range(prompts):
            # samples of one prompt share a difficulty, so a group has correlated lengths
            mu = MU + rng.gauss(0, 0.7)
            left[gid] = G
            for _ in range(G):
                length = math.exp(rng.gauss(mu, SIGMA))
                heapq.heappush(pool, (now + length, length, gid))
            level += G
            gid += 1

    launch(POOL // G)
    while len(order) < done_target and pool:
        end, length, g = heapq.heappop(pool)
        if len(order) > 4 * POOL:                                 # skip the start-up phase
            area += level * (end - now)
            lo, hi = min(lo, level), max(hi, level)
        else:
            t0 = end
        now = end
        level -= 1
        order.append(length)
        left[g] -= 1
        if policy == "sample":
            launch(disp.finished(1))
        elif policy == "prompt" and left[g] == 0:
            launch(1)
        elif policy == "batch" and len(order) % BATCH == 0:
            launch(BATCH // G)
    return area / (now - t0), lo, hi, len(order) / now, order


print(f"A. target: {POOL} samples in flight, groups of {G}")
print("refill           mean in flight   lowest   highest   samples per 1,000 time units")
for policy in ("batch", "prompt", "sample"):
    mean, lo, hi, rate, order = simulate(policy)
    print(f"  {policy:12s} {mean:14.0f} {lo:8d} {hi:9d} {1000 * rate:20.0f}")

print(f"\nB. mean length of each training batch of {BATCH} (long-run mean of the task: "
      f"{math.exp(MU + (SIGMA**2 + 0.49) / 2):.0f})")
runs = [simulate("sample", 24 * BATCH, s)[4] for s in range(20)]
raw = [st.mean(st.mean(r[i * BATCH:(i + 1) * BATCH]) for r in runs) for i in range(24)]
print("  batch 1-8:  " + " ".join(f"{x:5.0f}" for x in raw[:8]) + f"   | batches 17-24: {st.mean(raw[16:]):.0f}")
print(f"  discarding the first {4 * BATCH} finished samples starts training at mean length {raw[4]:.0f}, not {raw[0]:.0f}")

print("\nC. preferred length if solving utility is 1 - exp(-length / 4,000) (assumed), lam0 = 0.2, tau = 1, norm = 10,000")
for b in (25, 50, 62, 75, 100):
    c = lab.penalty_coefficient(b, (25, 50, 75, 100), 0.2, 1.0)
    print(f"  effort {b:3d}: coefficient {c:.4f}, best length {4000 * math.log(10_000 / (4000 * c)):6.0f} tokens")
