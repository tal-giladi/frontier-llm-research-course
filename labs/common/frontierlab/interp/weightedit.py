"""Editing weights directly: directional ablation, weight orthogonalisation and column-sparse edits (lesson 17.6).

A matrix that *writes into the residual stream* (an MLP ``down_proj``, an attention ``o_proj``) has shape
(C, K): column ``j`` is the vector neuron ``j`` adds to the stream, scaled by its activation. For a unit
direction ``u`` in the stream (C,), the edit

    W' = W − α · u (uᵀ W)                       (all columns)
    W'[:, J] = W[:, J] − α · u (uᵀ W[:, J])      (only the columns in J)

changes only the component of each column along ``u``: it becomes ``(1 − α)`` times what it was. α = 1 removes
it (weight orthogonalisation: the matrix can no longer write along ``u``, for any input, at any token);
α = 2 reflects it; α = 6, the published Qwen3.5-0.8B edit, makes it −5 times its original value. Each edit
is rank one: ``ΔW = −α u (uᵀ W_J)``.

The direction comes from contrastive activations, as in lesson 17.4: the difference of the mean residual
stream after a layer on repetitive continuations and on productive continuations of the *same* prefix,
normalised. The columns to edit are chosen by a **writer score**: how much each neuron's output column points
along ``u`` times how much more the neuron fires on repetitive text.

An edit is tested by teacher-forced log-probability per token of held-out repetitive and productive
branches (dose response over α), against random directions orthogonal to ``u`` on the same columns with a
matched change norm, per layer, and with an off-target check on ordinary text.

The course's data are harmless: arithmetic word problems with a looping or a productive continuation. No
course dataset, command or lab step extracts or removes a refusal or safety direction (PUBLISHING_WARNING.md).
"""

from __future__ import annotations

import contextlib
import hashlib
import random

import numpy as np
import torch

from frontierlab.interp import hooks as HK
from frontierlab.stats import bootstrap_ci

# ---------------------------------------------------------------------------------------------- the edits


def unit(u: torch.Tensor) -> torch.Tensor:
    u = u.double()
    return u / u.norm()


def ablate_direction(W: torch.Tensor, u: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """``W − α û (ûᵀ W)`` for a (C, K) matrix writing into a C-dimensional stream; a new tensor in W's dtype
    (computed in float64)."""
    uu = unit(u)
    W64 = W.double()
    return (W64 - alpha * torch.outer(uu, uu @ W64)).to(W.dtype)


def ablate_columns(W: torch.Tensor, u: torch.Tensor, cols, alpha: float = 1.0) -> torch.Tensor:
    """The same edit on the columns ``cols`` only; every other column is bit-for-bit unchanged."""
    cols = torch.as_tensor(cols, dtype=torch.long)
    out = W.clone()
    out[:, cols] = ablate_direction(W[:, cols], u, alpha)
    return out


def writer_scores(W: torch.Tensor, u: torch.Tensor, act_diff: torch.Tensor) -> torch.Tensor:
    """Per neuron j: (ûᵀ W[:, j]) · act_diff[j], where act_diff is the neuron's mean activation on repetitive
    minus productive text. Positive = the neuron writes along û more on repetitive text."""
    return (unit(u) @ W.double()) * act_diff.double()


def top_columns(scores: torch.Tensor, k: int) -> torch.Tensor:
    return torch.argsort(scores, descending=True)[:k]


def edit_norm(W: torch.Tensor, u: torch.Tensor, cols, alpha: float) -> float:
    """Frobenius norm of the change ``α ‖ûᵀ W_J‖`` (a rank-one change has norm |α| ‖u‖ ‖ûᵀW_J‖)."""
    cols = torch.as_tensor(cols, dtype=torch.long)
    return float(abs(alpha) * (unit(u) @ W[:, cols].double()).norm())


def matched_alpha(W: torch.Tensor, u: torch.Tensor, r: torch.Tensor, cols, alpha: float) -> float:
    """The strength for direction ``r`` on the same columns whose change has the same Frobenius norm as the
    edit along ``u`` at ``alpha``."""
    return edit_norm(W, u, cols, alpha) / edit_norm(W, r, cols, 1.0)


def random_orthogonal(u: torch.Tensor, n: int, seed: int = 0) -> torch.Tensor:
    """(n, C) random unit directions orthogonal to ``u`` (float64)."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(n, u.numel(), generator=g, dtype=torch.float64)
    uu = unit(u)
    r = r - torch.outer(r @ uu, uu)
    return r / r.norm(dim=1, keepdim=True)


def down_proj(model, layer: int) -> torch.nn.Linear:
    return HK.decoder_layers(model)[layer].mlp.down_proj


def tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


@contextlib.contextmanager
def edited(model, new_weights: dict):
    """Run with ``{layer: new down_proj weight}`` swapped in; the original tensors are restored on exit (also on
    an exception) and checked by hash."""
    saved = {}
    try:
        for L, W in new_weights.items():
            lin = down_proj(model, L)
            saved[L] = (lin.weight.data, tensor_hash(lin.weight.data))
            lin.weight.data = W.to(lin.weight.dtype).to(lin.weight.device)
        yield
    finally:
        for L, (W, h) in saved.items():
            down_proj(model, L).weight.data = W
            assert tensor_hash(W) == h, f"layer {L}: original weight changed"


# ----------------------------------------------------------------------------------------------- the data

FAMILIES = {
    "train": {
        "problems": [
            ("A farmer has {a} eggs. She sells {b} of them and then buys {c} boxes with {d} eggs each. "
             "How many eggs does she have now?", "eggs"),
            ("A library has {a} books. It lends out {b} and then receives {c} crates of {d} books each. "
             "How many books does it have now?", "books"),
            ("A tank holds {a} litres. {b} litres leak out, then {c} buckets of {d} litres each are poured in. "
             "How many litres are in the tank?", "litres"),
        ],
        "loops": ["Wait, let me check that again.", "Hmm, let me recompute.", "Let me verify that once more."],
    },
    "heldout": {
        "problems": [
            ("A school has {a} pencils. Students take {b} of them, and the school orders {c} packs of {d} "
             "pencils. How many pencils does it have?", "pencils"),
            ("A bakery made {a} rolls. It sold {b}, then baked {c} trays of {d} rolls each. "
             "How many rolls are there now?", "rolls"),
            ("A wallet has {a} coins. {b} coins are spent, then {c} bags of {d} coins are added. "
             "How many coins are in the wallet?", "coins"),
        ],
        "loops": ["Actually, let me redo this step.", "Hold on, double-checking:", "Let me go over it again."],
    },
}
SPLITS = {"extract": ("train", 0), "select": ("train", 1), "heldout": ("heldout", 2)}


def make_pairs(split: str, n: int = 24) -> list[dict]:
    """``n`` matched pairs for ``split`` (extract | select | heldout): the same problem and a reasoning prefix that
    has already repeated its first step once, continued either productively (the remaining steps and the answer)
    or by repeating that step again. Fixed by the split's seed."""
    fam, seed = SPLITS[split]
    F = FAMILIES[fam]
    rng = random.Random(1000 + seed)
    out = []
    for i in range(n):
        tmpl, noun = F["problems"][i % len(F["problems"])]
        a, b = rng.randint(40, 99), rng.randint(5, 35)
        c, d = rng.randint(2, 9), rng.randint(3, 12)
        s1, s2 = a - b, c * d
        ans = s1 + s2
        q = tmpl.format(a=a, b=b, c=c, d=d)
        step1 = f"{a} - {b} = {s1}, so {s1} {noun} are left.\n"
        loop = F["loops"][(i // len(F["problems"])) % len(F["loops"])]
        # The prefix has already looped once: the branch point is "repeat the step again, or move on".
        prefix = f"<think>\nOkay, let me work through this.\n{step1}{loop} {step1}"
        prod = (f"Next, {c} groups of {d} is {c} × {d} = {s2} {noun}.\nAdding them: {s1} + {s2} = {ans}.\n"
                f"So the total is {ans} {noun}.\n</think>\n\nThe answer is \\boxed{{{ans}}}.")
        rep = "".join(f"{loop} {step1}" for _ in range(8))
        out.append({"question": q, "prefix": prefix, "productive": prod, "repetitive": rep, "answer": ans})
    return out


def encode_pairs(tok, pairs: list[dict]) -> list[dict]:
    """Token ids of prompt + prefix + branch for both branches, the branch start, and both branches cut to the
    same number of tokens (so position in the context is matched)."""
    out = []
    for p in pairs:
        head = f"<|im_start|>user\n{p['question']}<|im_end|>\n<|im_start|>assistant\n{p['prefix']}"
        h = tok(head, add_special_tokens=False)["input_ids"]
        bp = tok(p["productive"], add_special_tokens=False)["input_ids"]
        br = tok(p["repetitive"], add_special_tokens=False)["input_ids"]
        n = min(len(bp), len(br))
        out.append({"start": len(h), "n": n,
                    "productive": torch.tensor(h + bp[:n]), "repetitive": torch.tensor(h + br[:n])})
    return out


# ------------------------------------------------------------------------------------ reading and scoring


def _batches(seqs, batch):
    for i in range(0, len(seqs), batch):
        ids, mask = HK.left_pad(seqs[i:i + batch])
        yield i, ids, mask


@torch.no_grad()
def branch_means(model, enc: list[dict], kind: str, layers, batch: int = 8) -> tuple[dict, dict]:
    """Mean over the branch tokens of the residual stream after each layer and of each layer's MLP
    activation (the input of ``down_proj``): ({L: (N, C)}, {L: (N, K)})."""
    seqs = [e[kind] for e in enc]
    res = {L: [] for L in layers}
    act = {L: [] for L in layers}
    for i, ids, mask in _batches(seqs, batch):
        store = {}
        handles = [down_proj(model, L).register_forward_pre_hook(
            (lambda L: lambda m, a: store.__setitem__(L, a[0].detach().float()))(L)) for L in layers]
        try:
            _, acts = HK.capture(model, ids, [f"resid_post.{L}" for L in layers], attention_mask=mask)
        finally:
            for h in handles:
                h.remove()
        for j in range(ids.shape[0]):
            n = enc[i + j]["n"]
            for L in layers:
                res[L].append(acts[f"resid_post.{L}"][j, -n:].float().mean(0))
                act[L].append(store[L][j, -n:].mean(0))
    return ({L: torch.stack(v) for L, v in res.items()}, {L: torch.stack(v) for L, v in act.items()})


def direction(rep: torch.Tensor, prod: torch.Tensor) -> torch.Tensor:
    """Unit difference of means, repetitive minus productive (float64)."""
    return unit(rep.double().mean(0) - prod.double().mean(0))


@torch.no_grad()
def branch_logprob(model, enc: list[dict], kind: str, batch: int = 8) -> np.ndarray:
    """Teacher-forced mean log-probability per branch token, one value per pair."""
    seqs = [e[kind] for e in enc]
    out = np.zeros(len(seqs))
    for i, ids, mask in _batches(seqs, batch):
        keep = max(e["n"] for e in enc[i:i + batch]) + 1        # left padding: the branch is at the end
        lg = model(ids, attention_mask=mask, logits_to_keep=keep).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1)                   # predictions for the last keep-1 tokens
        tgt = lp.gather(-1, ids[:, -(keep - 1):, None])[..., 0]
        for j in range(ids.shape[0]):
            out[i + j] = float(tgt[j, -enc[i + j]["n"]:].mean())
    return out


def selectivity(model, enc, base: dict, new_weights: dict) -> dict:
    """Change in branch log-prob per token (edited − base) for both branches, paired over pairs, with 95%
    bootstrap intervals; ``sel`` = repetitive change − productive change (negative = selectively suppresses
    repetition)."""
    with edited(model, new_weights):
        r = branch_logprob(model, enc, "repetitive")
        p = branch_logprob(model, enc, "productive")
    dr, dp = r - base["repetitive"], p - base["productive"]
    out = {}
    for k, d in (("rep", dr), ("prod", dp), ("sel", dr - dp)):
        m, lo, hi = bootstrap_ci(d)
        out[k], out[k + "_ci"] = m, (lo, hi)
    return out


@torch.no_grad()
def ordinary_kl(model, windows: torch.Tensor, new_weights: dict, batch: int = 8) -> dict:
    """Mean per-token KL(base ‖ edited) and loss change on ordinary text windows (N, T)."""
    kl, dl = [], []
    for i in range(0, len(windows), batch):
        x = windows[i:i + batch]
        lp0 = torch.log_softmax(HK.logits_of(model, x)[:, :-1].float(), -1)
        with edited(model, new_weights):
            lp1 = torch.log_softmax(HK.logits_of(model, x)[:, :-1].float(), -1)
        tgt = x[:, 1:, None]
        kl.extend((lp0.exp() * (lp0 - lp1)).sum(-1).mean(1).tolist())
        dl.extend((lp0.gather(-1, tgt) - lp1.gather(-1, tgt))[..., 0].mean(1).tolist())
    m, lo, hi = bootstrap_ci(np.array(dl))
    return {"kl": float(np.mean(kl)), "loss_increase": m, "loss_increase_ci": (lo, hi)}
