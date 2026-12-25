"""Pre-train a plain toy, then spend equal compute three ways: keep it plain, loop it gated, loop it by overwrite.

Paired over seeds: every arm of a seed starts from the same checkpoint.
"""

import argparse
import copy
import math
import os
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent


def one_seed(args):
    seed, pre, steps = args
    import torch

    from frontierlab.labkit import load_path, load_target
    torch.set_num_threads(1)
    lab, toy = load_target(str(HERE / "test_lab.py")), load_path(str(HERE / "toy.py"))
    torch.manual_seed(seed)
    base = toy.train(toy.Toy(lab.loop_region), pre, seed, 5e-3)
    probe = toy.batch(512, torch.Generator().manual_seed(7))[0]
    res = {"start": (toy.accuracy(base), None, None)}
    iso = lab.iso_compute_steps(steps, toy.LAYERS, len(toy.CORE), toy.CYCLES)
    for mode, n in (("plain", iso), ("gated", steps), ("overwrite", steps)):
        m = copy.deepcopy(base)
        m.mode = mode
        at_start, before, after = toy.accuracy(m), [], []
        with torch.no_grad():
            m(probe, before)
        toy.train(m, n, 100 + seed, 2e-3)
        with torch.no_grad():
            m(probe, after)
        res[mode] = (toy.accuracy(m), at_start, (before, after))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--pre", type=int, default=300)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(min(a.seeds, max(1, (os.cpu_count() or 2) // 2))) as ex:
        runs = list(ex.map(one_seed, [(s, a.pre, a.steps) for s in range(a.seeds)]))
    mean = lambda r, arm: st.mean(r[arm][0])                      # noqa: E731
    print("accuracy after equal compute, by position (chance 0.167), mean over seeds")
    print(f"{'position':10s}" + "".join(f"{p:6d}" for p in range(1, len(runs[0]["start"][0]) + 1)) + " |  mean")
    for arm in ("start", "plain", "gated", "overwrite"):
        per = [st.mean(col) for col in zip(*(r[arm][0] for r in runs))]
        print(f"{arm:10s}" + "".join(f"{p:6.2f}" for p in per) + f" | {st.mean(per):.3f}")
    print("\nright after conversion, before any training:")
    for arm in ("gated", "overwrite"):
        print(f"  {arm:10s} accuracy {st.mean(st.mean(r[arm][1]) for r in runs):.3f}")
    print("\nloop state (pass 1, pass 2), mean over seeds: L2 norm / beta")
    for arm in ("gated", "overwrite"):
        for when in (0, 1):
            tr = [r[arm][2][when] for r in runs]
            print(f"  {arm:10s} {'after' if when else 'before':6s} training: " + "   ".join(
                f"{st.mean(t[c][0] for t in tr):6.1f} / {st.mean(t[c][1] for t in tr):.3f}" for c in range(2)))
    tq = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(len(runs), 2.3)
    print("\npaired differences in mean accuracy (95% t interval over seeds)")
    for x, y in (("gated", "plain"), ("gated", "overwrite")):
        d = [mean(r, x) - mean(r, y) for r in runs]
        print(f"  {x} - {y:10s} {st.mean(d):+.3f} ± {tq * st.stdev(d) / math.sqrt(len(d)):.3f}")
    print(f"\n{time.time() - t0:.0f} s")
