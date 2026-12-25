"""Lesson 23.4 lab: DeepSeek-V4.1-Flash's layer plan, its 890 bytes, two-level index and bounded replay.

``cfg`` is ``frontierlab.dossier.DSV41``. Run: pytest labs/module-23/lesson-04, then replay.py
"""


def layer_plan(cfg):
    """One (mode, kv_layer, index_layer) per layer.

    mode: 'window' (ratio 0), 'full' (owns KV and indices), 'reindex' (own indices on shared KV) or 'reuse'.
    kv_layer / index_layer: the layer whose main KV / top-k indices this layer reads (None for 'window').
    """
    raise NotImplementedError("TODO 1: resolve the three modes from the config")


def kv_bytes_per_token(cfg):
    """Persistent global-cache bytes per input token.

    Each KV source keeps, per compressed entry, head_dim main values and index_dim index-key values at
    4 bits each, plus scales: cfg['main_kv_scale'] / cfg['index_key_scale'] = (values per scale, bytes).
    """
    raise NotImplementedError("TODO 2: derive the published 890")


def ledger(cfg):
    """dict(backbone, engram, prefill, decode) in parameters; ignore norms, mHC and Engram projections.

    Attention: hidden->q_lora->heads*head_dim; hidden->head_dim (window KV); output heads*head_dim in o_groups
    groups, each -> o_lora, then all -> hidden. KV source: compressor hidden->head_dim (twice if ratio > 1:
    value and gate) and head_dim->index_dim. Index source: q_lora->index_heads*index_dim, hidden->index_heads.
    prefill = encoder layers + embedding; decode = all layers + embedding + head.
    """
    raise NotImplementedError("TODO 3: parameters stored and touched")


def candidate_mask(scores, blocks, block_size):
    """[..., n] scores -> bool mask of the `blocks` best blocks (block score = max). Always keep the newest block."""
    raise NotImplementedError("TODO 4: level one of the hierarchical index")


def reindex(scores, candidates, k):
    """Top-k positions inside the candidate mask, in increasing position order."""
    raise NotImplementedError("TODO 5: level two")


def window_mask(length, window, start=0):
    """[n, n] bool attention mask for positions start..length-1: causal, `window` wide, nothing before start."""
    raise NotImplementedError("TODO 6: the truncated window used by bounded replay")
