"""Low-communication data parallelism (lesson 09.6): DiLoCo and streaming DiLoCo, simulated in one process.

K workers each hold a full copy of the model and their own inner optimizer (AdamW). Every H inner steps the
*outer gradient* (global parameters minus the mean of the workers' parameters) is applied to the global
parameters by an outer optimizer (Nesterov momentum), and every worker restarts from the new global parameters.
Streaming DiLoCo splits the parameters into P fragments and synchronises one fragment every H / P steps, so each
fragment is still synchronised every H steps but the peak traffic is 1/P of the model.

The workers run one after another in one process. That is exact for the algorithm (an all-reduce of a mean is a
mean) and lets the lab count communication instead of timing it; it says nothing about network speed.

References: Douillard et al., DiLoCo (arXiv 2311.08105, Algorithm 1); Douillard et al., Streaming DiLoCo
(arXiv 2501.18512). Data-parallel baseline: synchronous gradient averaging every step.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

DEFAULTS = dict(method="diloco", workers=4, H=25, steps=500, batch=8, seq=32, vocab=64, hidden=64, layers=2,
                lr=3e-3, warmup=20, inner="adamw", weight_decay=0.0, outer_lr=0.7, outer_momentum=0.9,
                fragments=1, seed=0, data_seed=1234, dtype="float32", eval_batches=8, eval_every=None,
                data_root=None, device="cpu")


# ---- the three operations the lab implements --------------------------------------------------------

def outer_gradient(global_params: list[torch.Tensor], worker_params: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """Delta_j = theta_global_j - mean_k theta_k_j for every parameter j (DiLoCo Algorithm 1)."""
    K = len(worker_params)
    out = []
    for j, g in enumerate(global_params):
        mean = sum(w[j] for w in worker_params) / K
        out.append(g - mean)
    return out


@torch.no_grad()
def nesterov_step(params: list[torch.Tensor], grads: list[torch.Tensor], bufs: list[torch.Tensor], lr: float,
                  momentum: float) -> None:
    """In place: b = mu*b + g; p -= lr * (g + mu*b). Same arithmetic as ``torch.optim.SGD(nesterov=True)``
    with the buffers starting at zero (SGD's first step sets b = g, which is mu*0 + g)."""
    for p, g, b in zip(params, grads, bufs):
        b.mul_(momentum).add_(g)
        p.sub_(lr * (g + momentum * b))


def fragment_schedule(H: int, P: int, steps: int) -> list[tuple[int, int]]:
    """(inner step, fragment) pairs at which a fragment is synchronised, after that step (1-indexed).

    Fragment p is synchronised at steps (p+1)*H/P, then every H steps. P = 1 gives plain DiLoCo (every H)."""
    if P < 1 or H % P:
        raise ValueError("H must be a positive multiple of the number of fragments P")
    out = []
    for t in range(1, steps + 1):
        for p in range(P):
            off = (p + 1) * H // P
            if t >= off and (t - off) % H == 0:
                out.append((t, p))
    return out


# ---- communication accounting ----------------------------------------------------------------------

def ring_allreduce_bytes(n_elems: int, workers: int, bytes_per_elem: float) -> float:
    """Bytes each worker sends in a ring all-reduce of n elements: 2 (K-1)/K * n * b."""
    return 2 * (workers - 1) / workers * n_elems * bytes_per_elem


def comm_per_worker(n_params: int, steps: int, workers: int, H: int = 1, P: int = 1,
                    bytes_per_elem: float = 4.0) -> dict:
    """Total and peak bytes per worker over ``steps`` inner steps.

    H = 1, P = 1 is data parallelism (one all-reduce of the gradient per step); DiLoCo synchronises the whole
    model every H steps; streaming DiLoCo one fragment of n/P parameters every H/P steps."""
    syncs = len(fragment_schedule(H, P, steps))
    per_sync = ring_allreduce_bytes(n_params / P, workers, bytes_per_elem)
    return {"syncs": syncs, "total_bytes": syncs * per_sync, "peak_bytes_per_sync": per_sync}


# ---- data ------------------------------------------------------------------------------------------

def markov_chain(vocab: int = 64, successors: int = 4, seed: int = 1234) -> torch.Tensor:
    """A random sparse first-order Markov chain (vocab, vocab) in float64: each token has ``successors``
    possible next tokens with Dirichlet(1) probabilities. Rich enough that methods differ; its loss floor is known."""
    g = torch.Generator().manual_seed(seed)
    T = torch.zeros(vocab, vocab, dtype=torch.float64)
    for i in range(vocab):
        nxt = torch.randperm(vocab, generator=g)[:successors]
        w = -torch.log(torch.rand(successors, generator=g, dtype=torch.float64))  # Dirichlet(1) via exponentials
        T[i, nxt] = w / w.sum()
    return T


def stationary(T: torch.Tensor, iters: int = 2000) -> torch.Tensor:
    pi = torch.full((T.shape[0],), 1.0 / T.shape[0], dtype=torch.float64)
    for _ in range(iters):
        pi = pi @ T
    return pi / pi.sum()


def entropy_floor(T: torch.Tensor) -> float:
    """Expected next-token loss (nats) of the true chain at stationarity: sum_i pi_i H(T_i). No model can beat it
    in expectation once it has seen enough context to know the current token."""
    pi = stationary(T)
    logs = torch.where(T > 0, torch.log(T), torch.zeros_like(T))
    return float(-(pi[:, None] * T * logs).sum())


def sample_chain(T: torch.Tensor, B: int, seq: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.empty(B, seq, dtype=torch.long)
    x[:, 0] = torch.randint(0, T.shape[0], (B,), generator=gen)
    cum = T.cumsum(1)
    u = torch.rand(B, seq, generator=gen, dtype=torch.float64)
    for t in range(1, seq):                           # inverse-CDF sampling of the next token
        rows = cum[x[:, t - 1]]
        x[:, t] = torch.searchsorted(rows, u[:, t:t + 1].contiguous()).squeeze(1).clamp_(max=T.shape[0] - 1)
    return x


class Stream:
    """One worker's data shard: its own generator, so shards are disjoint i.i.d. draws."""

    def __init__(self, spec: dict, worker: int, split: str = "train"):
        self.spec = spec
        self.gen = torch.Generator().manual_seed(spec["seed"] * 1000 + worker + (0 if split == "train" else 999))
        if spec["data_root"]:
            from frontierlab.data.loader import TokenData
            self.data = TokenData(split, spec["data_root"])
        else:
            self.data, self.T = None, markov_chain(spec["vocab"], seed=spec["data_seed"])

    def next(self, B: int) -> torch.Tensor:
        if self.data is not None:
            x = self.data.batch(B, self.spec["seq"], self.gen)
        else:
            x = sample_chain(self.T, B, self.spec["seq"], self.gen)
        return x.to(self.spec["device"])


# ---- model and optimizers --------------------------------------------------------------------------

def make_model(spec: dict):
    from frontierlab.model import LM, toy
    torch.manual_seed(spec["seed"])
    h = spec["hidden"]
    cfg = toy(vocab_size=spec["vocab"]).with_(hidden_size=h, num_hidden_layers=spec["layers"], num_attention_heads=4,
                                               num_key_value_heads=2, head_dim=h // 4, intermediate_size=3 * h,
                                               max_position_embeddings=max(64, spec["seq"]))
    return LM(cfg).to(device=spec["device"], dtype=getattr(torch, spec["dtype"]))


def lr_at(step: int, spec: dict) -> float:
    """Linear warm-up, then cosine to 10% (the same inner schedule for every method)."""
    w, n = spec["warmup"], spec["steps"]
    if step < w:
        return spec["lr"] * (step + 1) / w
    return spec["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, n - w))))


def make_inner(params, spec: dict):
    if spec["inner"] == "adamw":
        return torch.optim.AdamW(params, lr=spec["lr"], betas=(0.9, 0.95), weight_decay=spec["weight_decay"])
    if spec["inner"] == "sgd":
        return torch.optim.SGD(params, lr=spec["lr"])
    raise ValueError(spec["inner"])


def fragments_of(params: list[torch.Tensor], P: int) -> list[list[int]]:
    """Split the parameter list, in model order, into P contiguous groups of roughly equal element count."""
    sizes = [p.numel() for p in params]
    total, out, cur, acc = sum(sizes), [], [], 0
    for i, s in enumerate(sizes):
        cur.append(i)
        acc += s
        if len(out) < P - 1 and acc >= total * (len(out) + 1) / P:
            out.append(cur)
            cur = []
    out.append(cur)
    while len(out) < P:
        out.append([])
    return out


@torch.no_grad()
def evaluate(model, batches: list[torch.Tensor]) -> float:
    model.eval()
    tot = sum(float(model(x, labels=x).loss) for x in batches) / len(batches)
    model.train()
    return tot


@dataclass
class Result:
    spec: dict
    evals: list = field(default_factory=list)      # (inner step, held-out loss of the global model)
    train_loss: list = field(default_factory=list)  # mean worker loss per inner step
    syncs: int = 0
    n_params: int = 0
    final_params: list = field(default_factory=list)


def run(ops=None, **kw) -> Result:
    """Train with ``method`` in {"single", "dp", "diloco"} and return held-out losses and communication.

    single: one worker, batch B. dp: K workers, gradients averaged every step (identical to batch K*B).
    diloco: K workers, inner optimizer per worker, outer Nesterov every H steps (streaming if fragments > 1).
    ``ops`` supplies ``outer_gradient``, ``nesterov_step`` and ``fragment_schedule`` (the learner's lab.py);
    by default this module's reference versions are used."""
    spec = {**DEFAULTS, **kw}
    ops = ops or sys.modules[__name__]
    K = 1 if spec["method"] == "single" else spec["workers"]
    eval_every = spec["eval_every"] or spec["H"]
    streams = [Stream(spec, k) for k in range(K)]
    held = Stream(spec, 0, split="val")
    eval_batches = [held.next(spec["batch"]) for _ in range(spec["eval_batches"])]
    res = Result(spec)

    if spec["method"] in ("single", "dp"):
        model = make_model(spec)
        params = list(model.parameters())
        res.n_params = sum(p.numel() for p in params)
        opt = make_inner(params, spec)
        for step in range(spec["steps"]):
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, spec)
            opt.zero_grad(set_to_none=True)
            losses = []
            for k in range(K):                       # equal-size micro-batches: the mean of their gradients
                x = streams[k].next(spec["batch"])   # is the gradient of the K*B batch (DDP's all-reduce)
                loss = model(x, labels=x).loss / K
                loss.backward()
                losses.append(float(loss.detach()) * K)
            opt.step()
            res.train_loss.append(sum(losses) / K)
            if spec["method"] == "dp":
                res.syncs += 1
            if (step + 1) % eval_every == 0 or step + 1 == spec["steps"]:
                res.evals.append((step + 1, evaluate(model, eval_batches)))
        res.final_params = [p.detach().clone() for p in params]
        return res

    if spec["method"] != "diloco":
        raise ValueError(spec["method"])
    global_model = make_model(spec)
    gparams = [p.detach().clone() for p in global_model.parameters()]
    res.n_params = sum(p.numel() for p in gparams)
    bufs = [torch.zeros_like(p) for p in gparams]
    workers = [make_model(spec) for _ in range(K)]
    wparams = [list(w.parameters()) for w in workers]
    opts = [make_inner(ps, spec) for ps in wparams]
    frags = fragments_of(gparams, spec["fragments"])
    due: dict[int, list[int]] = {}
    for t, p in ops.fragment_schedule(spec["H"], spec["fragments"], spec["steps"]):
        due.setdefault(t, []).append(p)
    for step in range(spec["steps"]):
        losses = []
        for k in range(K):
            for gp in opts[k].param_groups:
                gp["lr"] = lr_at(step, spec)
            opts[k].zero_grad(set_to_none=True)
            x = streams[k].next(spec["batch"])
            loss = workers[k](x, labels=x).loss
            loss.backward()
            opts[k].step()
            losses.append(float(loss.detach()))
        res.train_loss.append(sum(losses) / K)
        for p in due.get(step + 1, []):
            idx = frags[p]
            if not idx:
                continue
            g = [gparams[j] for j in idx]
            delta = ops.outer_gradient(g, [[wp[j].detach() for j in idx] for wp in wparams])
            ops.nesterov_step(g, delta, [bufs[j] for j in idx], spec["outer_lr"], spec["outer_momentum"])
            with torch.no_grad():
                for wp in wparams:
                    for j in idx:
                        wp[j].copy_(gparams[j])
            res.syncs += 1
        if (step + 1) % eval_every == 0 or step + 1 == spec["steps"]:
            with torch.no_grad():
                for p, g in zip(global_model.parameters(), gparams):
                    p.copy_(g)
            res.evals.append((step + 1, evaluate(global_model, eval_batches)))
    res.final_params = [g.clone() for g in gparams]
    return res


__all__ = ["DEFAULTS", "Result", "comm_per_worker", "entropy_floor", "evaluate", "fragment_schedule",
           "fragments_of", "markov_chain", "make_model", "nesterov_step", "outer_gradient", "ring_allreduce_bytes",
           "run", "sample_chain", "stationary"]
