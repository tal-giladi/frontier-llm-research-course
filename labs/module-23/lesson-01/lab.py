"""Lesson 23.1 lab: rebuild GLM-5.4's ledger, its damped loop update and its two-bank attention.

``cfg`` is ``frontierlab.dossier.GLM54``. Run: pytest labs/module-23/lesson-01
"""

import torch


def indexer_layers(cfg):
    """Given: the layers that own a sparse-attention indexer (0, 1, 2, then one in four)."""
    n = cfg["prelude"] + cfg["core"] + cfg["coda"]
    lead, every = cfg["index_lead_full"], cfg["index_every"]
    return [i for i in range(n) if i < lead or (i - lead) % every == every - 1]


def layer_params(cfg, i):
    """(stored, active per visit) parameters of layer i, ignoring norms.

    MLA: q down, q up (heads x (nope + rope)), kv down (latent + rope), kv up (heads x (nope + v)), output.
    Indexer (owner layers only): q_lora -> index_heads x index_dim, hidden -> index_dim, hidden -> index_heads.
    FFN: three matrices. MoE layers add the router (hidden x experts).
    """
    raise NotImplementedError("TODO 1: count one layer")


def ledger(cfg):
    """dict(stored, active, applied, layers, applied_layers); embedding and output head included once."""
    raise NotImplementedError("TODO 2: add the layers up; core layers are stored once and applied `cycles` times")


def kv_bytes(cfg, context, bytes_per_value=1.0):
    """(first bank, loop bank as shipped, loop bank if every token were kept) in bytes."""
    raise NotImplementedError("TODO 3: latent + rope per layer, index keys per owner; the loop bank is a window")


def damp(x_in, h, w, b):
    """Return (x_in + beta (h - x_in), beta); beta = sigmoid(w . RMSNorm(x_in) + b), eps 1e-5, shape [..., 1]."""
    raise NotImplementedError("TODO 4: the damp gate")


def two_bank_attention(q, k1, v1, idx, k2, v2, window):
    """One head of second-pass attention; see the lesson's Build it section.

    q, k1, v1, k2, v2: [S, d]; idx: [S, k] first-pass top-k positions, -1 = unused.
    """
    raise NotImplementedError("TODO 5: mask each bank, then ONE softmax over both")
