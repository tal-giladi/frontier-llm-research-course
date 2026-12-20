"""DiLoCo vs data parallelism at equal tokens, on one CPU (lab 09.6).

    python labs/module-09/lesson-06/diloco_vs_dp.py                    # 3 seeds, the five arms below
    python labs/module-09/lesson-06/diloco_vs_dp.py --seeds 1 --steps 200   # a quick look
    python labs/module-09/lesson-06/diloco_vs_dp.py --only dp --lr 6e-3      # tune the baseline (lab step 4)
    python labs/module-09/lesson-06/diloco_vs_dp.py --data-root labs/common/data/v0 --vocab 8192   # Data-v0
    python labs/module-09/lesson-06/diloco_vs_dp.py --device cuda --data-root labs/common/data/v0 --vocab 8192 \
        --hidden 384 --layers 6 --seq 256 --batch 16 --steps 2000 --H 50 200 --threads 4     # main path (not run)

Arms (K workers, batch B each, the same inner AdamW schedule, the same number of inner steps):
  single     1 worker, batch B                         (the "Baseline" row of DiLoCo's Table 2)
  dp         K workers, gradients averaged every step  (= batch K*B; communicates every step)
  diloco-H   K workers, outer Nesterov (lr 0.7, momentum 0.9) every H steps, for H in --H
  stream     H = the first --H value, the parameters split into --fragments fragments (streaming DiLoCo)

Default data: a random sparse Markov chain whose loss floor is known exactly (printed). The workers run one after
another in this process, so the script counts communication; it does not time a network. The training loop calls
your lab.py's outer_gradient, nesterov_step and fragment_schedule (prefix LAB_TARGET=solution for the reference).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from frontierlab import stats
from frontierlab.dist import lowcomm as L
from frontierlab.labkit import load_target

lab = load_target(str(Path(__file__).parent / "test_lab.py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--H", type=int, nargs="+", default=[25, 100])
    ap.add_argument("--fragments", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=3e-3, help="peak inner learning rate for every arm")
    ap.add_argument("--only", nargs="+", default=None, help="run only these arms (names as printed), plus dp")
    ap.add_argument("--threads", type=int, default=1, help="torch threads (1 avoids oversubscription on small models)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    common = dict(workers=a.workers, steps=a.steps, batch=a.batch, eval_batches=a.eval_batches, vocab=a.vocab,
                  data_root=a.data_root, eval_every=a.H[0], lr=a.lr,
                  hidden=a.hidden, layers=a.layers, seq=a.seq, device=a.device)
    arms = [("single", dict(method="single")), ("dp", dict(method="dp"))]
    arms += [(f"diloco-H{h}", dict(method="diloco", H=h)) for h in a.H]
    arms += [(f"stream-H{a.H[0]}-P{a.fragments}", dict(method="diloco", H=a.H[0], fragments=a.fragments))]
    if a.only:
        arms = [(n, kw) for n, kw in arms if n in a.only or n == "dp"]
    if a.data_root is None:
        print(f"loss floor of the Markov chain (entropy rate): {L.entropy_floor(L.markov_chain(a.vocab)):.4f} nats")

    final: dict[str, list[float]] = {name: [] for name, _ in arms}
    syncs, n_params = {}, 0
    t0 = time.time()
    for seed in range(a.seeds):                      # seeds are the outer loop: arms of one seed run back to back
        for name, kw in arms:
            t = time.time()
            r = L.run(ops=lab, seed=seed, **common, **kw)
            final[name].append(r.evals[-1][1])
            syncs[name], n_params = r.syncs, r.n_params
            print(f"seed {seed} {name:>16}: held-out loss {r.evals[-1][1]:.4f}  syncs {r.syncs:4d}  "
                  f"({time.time() - t:.1f} s)", flush=True)

    print(f"\n{n_params:,} parameters, {a.workers} workers, {a.steps} inner steps, batch {a.batch} per worker; "
          f"total {time.time() - t0:.0f} s\n")
    print(f"{'arm':>16} | {'held-out loss (mean ± sd over seeds)':>36} | {'syncs':>5} | {'MB sent per worker (FP32)':>25} "
          f"| {'peak MB per sync':>16} | diff vs dp (mean ± sem)")
    for name, kw in arms:
        s = stats.summary(final[name])
        H = kw.get("H", 1)
        P = kw.get("fragments", 1)
        if name == "single":
            comm = {"total_bytes": 0.0, "peak_bytes_per_sync": 0.0}
        else:
            comm = lab.comm_per_worker(n_params, a.steps, a.workers, H=H, P=P)
        d = stats.summary([x - y for x, y in zip(final[name], final["dp"])]) if name != "dp" else None
        dtxt = "—" if d is None else f"{d['mean']:+.4f} ± {d['sem']:.4f}" if a.seeds > 1 else f"{d['mean']:+.4f}"
        sd = f" ± {s['std']:.4f}" if a.seeds > 1 else ""
        print(f"{name:>16} | {s['mean']:>27.4f}{sd:>9} | {syncs[name]:5d} | {comm['total_bytes'] / 1e6:25.2f} "
              f"| {comm['peak_bytes_per_sync'] / 1e6:16.3f} | {dtxt}")


if __name__ == "__main__":
    main()
