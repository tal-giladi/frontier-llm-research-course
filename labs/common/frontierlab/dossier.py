"""Facts read from the released files of two models, for Module 23.

GLM54: zai-org/GLM-5.4 ``config.json`` and tensor shapes (checked 2026-12-25).
DSV41: deepseek-ai/DeepSeek-V4.1-Flash-1214 ``config.json`` and tensor shapes (checked 2026-12-25;
the config is identical to DeepSeek-V4.1-Flash's).

Only numbers live here. The arithmetic on them is the learner's (labs/module-23).
"""

from __future__ import annotations

GLM54 = dict(
    vocab=154_880, hidden=6_144,
    prelude=26, core=28, coda=24, cycles=2,          # 78 stored layers, 106 applied
    dense_layers=3, dense_ffn=12_288,
    experts=256, shared=1, top_k=8, moe_ffn=2_048,
    heads=64, q_lora=2_048, kv_lora=512, rope_dim=64, nope_dim=192, v_dim=256,
    index_heads=32, index_dim=128, index_topk=2_048,
    index_lead_full=3, index_every=4,                # layers 0-2 own an indexer, then one in four
    loop_window=128,
    # loop_region_gate_1_0 and _1_1 of zai-org/GLM-5.4-BF16: one scalar gate per pass
    gate_bias=(-0.033447266, -0.014953613), gate_weight_norm=(0.27458107, 0.17185038),
)

DSV41 = dict(
    vocab=129_280, hidden=5_120,
    layers=40, encoder_layers=20,
    experts=384, shared=1, top_k=6, moe_ffn=2_304,
    heads=64, head_dim=512, q_lora=1_280, o_groups=8, o_lora=1_024, window=128,
    # one entry per layer, as in config.json
    compress_ratios=(0,) * 2 + (2,) * 18 + (1,) * 20,
    kv_source_layers=(2, 8, 14, 20),
    index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
    candidate_source_layer=20, candidate_blocks=2_048, candidate_block_size=8,
    index_heads=32, index_dim=128, index_topk=512,
    streams=4,
    engram_layers=(1, 14), engram_rows=(384_006_168, 384_016_682), engram_dim=256,
    engram_orders=(2, 3, 4), engram_heads=8,
    # storage of the two persistent caches: (values per scale, bytes per scale)
    main_kv_scale=(16, 1), index_key_scale=(32, 1),
)
