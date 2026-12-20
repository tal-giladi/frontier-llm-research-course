"""Reference solution for lab 09.6. Check it with `LAB_TARGET=solution pytest labs/module-09/lesson-06`."""

from __future__ import annotations

import torch


def outer_gradient(global_params, worker_params):
    K = len(worker_params)
    return [g - sum(w[j] for w in worker_params) / K for j, g in enumerate(global_params)]


@torch.no_grad()
def nesterov_step(params, grads, bufs, lr, momentum):
    for p, g, b in zip(params, grads, bufs):
        b.mul_(momentum).add_(g)
        p.sub_(lr * (g + momentum * b))


def fragment_schedule(H, P, steps):
    if P < 1 or H % P:
        raise ValueError("H must be a positive multiple of the number of fragments P")
    out = []
    for t in range(1, steps + 1):
        for p in range(P):
            off = (p + 1) * H // P
            if t >= off and (t - off) % H == 0:
                out.append((t, p))
    return out


def comm_per_worker(n_params, steps, workers, H=1, P=1, bytes_per_elem=4.0):
    syncs = len(fragment_schedule(H, P, steps))
    per_sync = 2 * (workers - 1) / workers * (n_params / P) * bytes_per_elem
    return {"syncs": syncs, "total_bytes": syncs * per_sync, "peak_bytes_per_sync": per_sync}
