"""Lab 09.6 — low-communication training (DiLoCo). Fill in the TODOs; run `pytest labs/module-09/lesson-06`.

`diloco_vs_dp.py` calls your outer_gradient, nesterov_step and fragment_schedule inside the training loop, so the
experiment only runs once TODOs 1-3 are done.
"""

from __future__ import annotations

import torch


def outer_gradient(global_params: list[torch.Tensor], worker_params: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """The DiLoCo outer gradient, one tensor per parameter: Delta_j = theta_global_j - (1/K) sum_k theta_k_j.

    ``worker_params[k][j]`` is worker k's copy of parameter j after its H inner steps. Return new tensors; do not
    modify the inputs. Note the sign: Delta points from the workers' average back to the old global parameters,
    like a gradient, so the outer optimizer *subtracts* it."""
    raise NotImplementedError("TODO 1: outer gradient")


@torch.no_grad()
def nesterov_step(params: list[torch.Tensor], grads: list[torch.Tensor], bufs: list[torch.Tensor], lr: float,
                  momentum: float) -> None:
    """In place, for every (p, g, b): b <- momentum * b + g, then p <- p - lr * (g + momentum * b).

    With buffers that start at zero this is exactly ``torch.optim.SGD(lr, momentum, nesterov=True)``."""
    raise NotImplementedError("TODO 2: Nesterov outer step")


def fragment_schedule(H: int, P: int, steps: int) -> list[tuple[int, int]]:
    """Streaming DiLoCo's schedule: the (inner step, fragment) pairs at which a fragment is synchronised, in order
    of step and then fragment, for inner steps 1..steps.

    Fragment p (0-based) is first synchronised after step (p + 1) * H / P and then every H steps, so one fragment
    is synchronised every H / P steps and each fragment every H steps. P = 1 is plain DiLoCo. Raise ValueError
    unless P >= 1 and H is a multiple of P."""
    raise NotImplementedError("TODO 3: fragment schedule")


def comm_per_worker(n_params: int, steps: int, workers: int, H: int = 1, P: int = 1,
                    bytes_per_elem: float = 4.0) -> dict:
    """Bytes each worker sends over ``steps`` inner steps, with a ring all-reduce that sends
    2 (K - 1) / K * n * bytes_per_elem per worker for n elements.

    Return {"syncs": number of synchronisations, "total_bytes": ..., "peak_bytes_per_sync": bytes of one sync}.
    H = 1, P = 1 is data parallelism (one gradient all-reduce per step). Each sync moves n_params / P elements."""
    raise NotImplementedError("TODO 4: communication per worker")
