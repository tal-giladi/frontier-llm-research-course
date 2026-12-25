"""Lesson 23.1 reference: GLM-5.4's ledger, damped loop update and two-bank attention."""

import math

import torch


def indexer_layers(cfg):
    n = cfg["prelude"] + cfg["core"] + cfg["coda"]
    lead, every = cfg["index_lead_full"], cfg["index_every"]
    # After the leading layers, the pattern in config.json is three shared layers, then one full.
    return [i for i in range(n) if i < lead or (i - lead) % every == every - 1]


def layer_params(cfg, i):
    """(stored, active per visit) parameters of layer i, without norms."""
    d, h = cfg["hidden"], cfg["heads"]
    qk = cfg["nope_dim"] + cfg["rope_dim"]
    attn = (d * cfg["q_lora"] + cfg["q_lora"] * h * qk
            + d * (cfg["kv_lora"] + cfg["rope_dim"])
            + cfg["kv_lora"] * h * (cfg["nope_dim"] + cfg["v_dim"])
            + h * cfg["v_dim"] * d)
    if i in indexer_layers(cfg):
        attn += cfg["q_lora"] * cfg["index_heads"] * cfg["index_dim"] + d * cfg["index_dim"] + d * cfg["index_heads"]
    if i < cfg["dense_layers"]:
        ffn = 3 * d * cfg["dense_ffn"]
        return attn + ffn, attn + ffn
    expert, router = 3 * d * cfg["moe_ffn"], d * cfg["experts"]
    stored = (cfg["experts"] + cfg["shared"]) * expert + router
    active = (cfg["top_k"] + cfg["shared"]) * expert + router
    return attn + stored, attn + active


def ledger(cfg):
    n = cfg["prelude"] + cfg["core"] + cfg["coda"]
    core = range(cfg["prelude"], cfg["prelude"] + cfg["core"])
    embed = 2 * cfg["vocab"] * cfg["hidden"]
    rows = [layer_params(cfg, i) for i in range(n)]
    stored = embed + sum(s for s, _ in rows)
    active = embed + sum(a for _, a in rows)
    applied = active + (cfg["cycles"] - 1) * sum(rows[i][1] for i in core)
    return dict(stored=stored, active=active, applied=applied,
                layers=n, applied_layers=n + (cfg["cycles"] - 1) * cfg["core"])


def kv_bytes(cfg, context, bytes_per_value=1.0):
    """Cache bytes after ``context`` tokens: (first bank, loop bank as shipped, loop bank if it were full)."""
    n = cfg["prelude"] + cfg["core"] + cfg["coda"]
    latent = cfg["kv_lora"] + cfg["rope_dim"]
    first = context * (n * latent + len(indexer_layers(cfg)) * cfg["index_dim"])
    extra = (cfg["cycles"] - 1) * cfg["core"] * latent
    return (first * bytes_per_value,
            min(context, cfg["loop_window"]) * extra * bytes_per_value,
            context * extra * bytes_per_value)


def damp(x_in, h, w, b):
    """x_in + beta (h - x_in) with one scalar beta per token; returns (x_out, beta)."""
    normed = x_in / x_in.pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()
    beta = torch.sigmoid((normed * w).sum(-1, keepdim=True) + b)
    return x_in + beta * (h - x_in), beta


def two_bank_attention(q, k1, v1, idx, k2, v2, window):
    """Second-pass attention, one head.

    q: [S, d] queries of pass 2. (k1, v1): [S, d] first-pass bank, read only at idx [S, k] (-1 = unused).
    (k2, v2): [S, d] second-pass bank, read in a causal window. One softmax spans both banks.
    """
    S, d = q.shape
    s1 = q @ k1.T / math.sqrt(d)
    s2 = q @ k2.T / math.sqrt(d)
    pos = torch.arange(S)
    picked = torch.zeros(S, S + 1, dtype=torch.bool)
    picked.scatter_(1, torch.where(idx < 0, S, idx), True)
    allow1 = picked[:, :S] & (pos[None] <= pos[:, None])
    age = pos[:, None] - pos[None]
    allow2 = (age >= 0) & (age < window)
    scores = torch.cat([s1.masked_fill(~allow1, -torch.inf), s2.masked_fill(~allow2, -torch.inf)], dim=1)
    p = scores.softmax(-1)
    return p[:, :S] @ v1 + p[:, S:] @ v2
