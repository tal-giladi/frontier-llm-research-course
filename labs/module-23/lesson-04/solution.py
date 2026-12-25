"""Lesson 23.4 reference: DeepSeek-V4.1-Flash's layer plan, ledgers, hierarchical index and bounded replay."""

import torch


def layer_plan(cfg):
    plan, kv, idx = [], None, None
    for i, ratio in enumerate(cfg["compress_ratios"]):
        if ratio == 0:
            plan.append(("window", None, None))
            continue
        if i in cfg["kv_source_layers"]:
            kv, mode = i, "full"
        elif i in cfg["index_source_layers"]:
            mode = "reindex"
        else:
            mode = "reuse"
        if mode != "reuse":
            idx = i
        plan.append((mode, kv, idx))
    return plan


def kv_bytes_per_token(cfg):
    def entry(width, scale):
        per, size = scale
        return width / 2 + width / per * size

    one = entry(cfg["head_dim"], cfg["main_kv_scale"]) + entry(cfg["index_dim"], cfg["index_key_scale"])
    return sum(one / cfg["compress_ratios"][i] for i in cfg["kv_source_layers"])


def ledger(cfg):
    d, H = cfg["hidden"], cfg["heads"] * cfg["head_dim"]
    attn = d * cfg["q_lora"] + cfg["q_lora"] * H + d * cfg["head_dim"] + H * cfg["o_lora"] + cfg["o_groups"] * cfg["o_lora"] * d
    expert = 3 * d * cfg["moe_ffn"]
    router = cfg["experts"] * d
    stored, active = [], []
    for i in range(cfg["layers"]):
        extra = 0
        if i in cfg["kv_source_layers"]:
            extra += d * cfg["head_dim"] * (2 if cfg["compress_ratios"][i] > 1 else 1) + cfg["head_dim"] * cfg["index_dim"]
        if i in cfg["index_source_layers"]:
            extra += cfg["q_lora"] * cfg["index_heads"] * cfg["index_dim"] + d * cfg["index_heads"]
        stored.append(attn + extra + router + (cfg["experts"] + cfg["shared"]) * expert)
        active.append(attn + extra + router + (cfg["top_k"] + cfg["shared"]) * expert)
    emb = cfg["vocab"] * d
    engram = sum(cfg["engram_rows"]) * cfg["engram_dim"]
    return dict(backbone=sum(stored) + 2 * emb, engram=engram,
                prefill=sum(active[:cfg["encoder_layers"]]) + emb, decode=sum(active) + 2 * emb)


def candidate_mask(scores, blocks, block_size):
    n = scores.shape[-1]
    pad = -n % block_size
    s = torch.nn.functional.pad(scores, (0, pad), value=-torch.inf).unflatten(-1, (-1, block_size)).amax(-1)
    s[..., (n - 1) // block_size] = torch.inf                     # the newest block is always kept
    keep = torch.zeros_like(s, dtype=torch.bool)
    keep.scatter_(-1, s.topk(min(blocks, s.shape[-1]), -1).indices, True)
    return keep.repeat_interleave(block_size, -1)[..., :n]


def reindex(scores, candidates, k):
    return scores.masked_fill(~candidates, -torch.inf).topk(k, -1).indices.sort(-1).values


def window_mask(length, window, start=0):
    """Causal window mask over positions start .. length-1: nothing before ``start`` exists."""
    p = torch.arange(start, length)
    age = p[:, None] - p[None]
    return (age >= 0) & (age < window)
