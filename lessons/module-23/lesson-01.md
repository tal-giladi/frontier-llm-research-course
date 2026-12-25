---
id: "23.1"
module: 23
minutes: 65
practice_minutes: 60
prerequisites: ["03.1", "05.2", "06.1"]
objectives:
  - Trace a token through GLM-5.4's 26 prelude layers, 28 core layers run twice, and 24 coda layers.
  - Derive the 744B stored, about 40B active and 55.5B applied parameter figures, and the cache size, from the released config.
  - Implement the per-pass damp gate and the second pass's two-bank attention, and say which details are documented and which are inferred.
  - Write the full forward pass, the prompt format, the training memory budget and a production serving plan for the released checkpoint.
volatility: implementation
sources:
  - title: "GLM-5.4 model card, config.json and LICENSE"
    url: https://huggingface.co/zai-org/GLM-5.4
  - title: "GLM-5.4 announcement (Z.ai developer docs)"
    url: https://docs.z.ai/guides/llm/GLM-5.4
  - title: "SGLang cookbook: GLM-5.4"
    url: https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4
  - title: "vLLM recipe: GLM-5.4"
    url: https://recipes.vllm.ai/zai-org/GLM-5.4
  - title: "GLM-5 technical report (section 2.1, table 10)"
    url: https://arxiv.org/abs/2602.15763
  - title: "GLM-5.2 blog (IndexShare, 1M context)"
    url: https://huggingface.co/blog/zai-org/glm-52-blog
  - title: "DeepSeek-V3.2 report (lightning indexer, equation 1)"
    url: https://arxiv.org/abs/2512.02556
  - title: "GLM-4.5 technical report (tool-call format)"
    url: https://arxiv.org/abs/2508.06471
last_verified: "2026-12-25"
---

# 23.1 · GLM-5.4: the architecture

GLM-5.4, announced by Z.ai in late November 2026, is the first large open-weight model that runs part of its network twice for every token. It takes the 78-layer GLM-5 base, keeps the first 26 and the last 24 layers as they are, and runs the 28 layers in between two times. This lesson takes the model apart from its `config.json` down to every equation of its forward pass and its prompt format, rebuilds its parameter and cache ledger, sizes the cluster that trains it, and ends with a production serving plan for the released checkpoint.

## Why this matters at a frontier lab

A loop buys depth with compute instead of parameters. Whether that is a good trade depends on three numbers you can derive yourself: how much compute per token the loop adds, how much cache it adds, and how much training it took. GLM-5.4 is a rare case where a lab released the weights of a looped model at full scale, so you can check those numbers instead of trusting a chart.

## The idea

### The path of a token

```mermaid
flowchart LR
  E[Embeddings] --> P["Prelude<br/>layers 0-25"]
  P --> C1["Core, pass 1<br/>layers 26-53"]
  C1 --> G1["damp gate 1"]
  G1 --> C2["Core, pass 2<br/>same weights"]
  C2 --> G2["damp gate 2"]
  G2 --> K["Coda<br/>layers 54-77"]
  K --> O[Next token]
```

The config states the split directly: `loop_prelude_layers` 26, `loop_layers` 28, `loop_coda_layers` 24 and `loop_cycles` 2. The stored network has 78 layers; a token goes through $26 + 2 \times 28 + 24 = 106$ layer applications. The model type is `glm_loop` (Transformers 5.28.0).

Z.ai's announcement gives the reason for this shape: looped models trained from scratch still lag behind unlooped ones, so Z.ai converted an already pre-trained base by continued training. Lesson [23.2](lesson-02.md) covers that conversion.

### What did not change: the GLM-5 base

Everything outside the loop is GLM-5 as described in its report and the GLM-5.2 blog:

- **Width 6,144, vocabulary 154,880**, separate input and output embeddings.
- **MLA attention** (lesson [03.1](../module-03/lesson-01.md)): 64 heads; queries go through a rank-2,048 bottleneck; keys and values through one latent of 512 values plus a shared 64-value RoPE part. Each head has 192 non-rotated plus 64 rotated query/key dimensions and 256 value dimensions.
- **Sparse attention with a learned indexer** (DSA, lesson [05.2](../module-05/lesson-02.md)): an indexer with 32 heads of width 128 scores every earlier position, and each query attends to the top 2,048.
- **IndexShare** (from GLM-5.2): layers 0, 1 and 2 own an indexer, and after that one layer in four does (6, 10, 14, …, 74). The other layers reuse the top-2,048 positions of the last owner. That is 21 indexers for 78 layers. The GLM-5.2 blog reports 2.9 times fewer FLOPs per token at 1M context.
- **Experts:** layers 0–2 are dense SwiGLU layers of inner width 12,288. The other 75 layers have 256 routed experts (8 active, sigmoid scores, no auxiliary loss, outputs scaled by 2.5) plus one shared expert, each of inner width 2,048.
- **One MTP layer** for speculative decoding (lesson [06.1](../module-06/lesson-01.md)). The config flag `index_share_for_mtp_iteration` lets it reuse the sparse indices across draft steps.
- **Context** 1,048,576 tokens (RoPE base 8,000,000); maximum output 128K tokens.
- **Vision:** a 24-layer ViT of width 1,024 with 14-pixel patches and 2 × 2 merging, projected to 6,144. Inputs are text, images, video and files.

### The damp gate

Running the core twice with a plain residual would add the second pass's whole update on top of the first. GLM-5.4 instead blends. For each pass, with $x_{\text{in}}$ the input to the core and $h$ its output:

$$\beta = \sigma\!\big(w^\top \operatorname{RMSNorm}(x_{\text{in}}) + b\big), \qquad x_{\text{out}} = x_{\text{in}} + \beta\,(h - x_{\text{in}})$$

$\beta$ is one scalar per token. $\beta = 1$ keeps the core's output as is; $\beta = 0$ skips the pass. Each pass has its own $w \in \mathbb{R}^{6144}$ and $b$.

How sure is this form? The announcement says each iteration has "independent per-token gates" that write candidate updates back "proportionally", and the SGLang cookbook calls them "damp gates". The formula above is the one the course lab implements from the released gate tensors (one weight vector and one bias per pass in `zai-org/GLM-5.4-BF16`). We could not read the Transformers source for `glm_loop` on 2026-12-25, so treat the exact form, in particular that the gate reads $x_{\text{in}}$ before the pass, as **inferred from the weights, not documented**.

The announcement also describes what the gates learned: the first pass "writes conservatively with small gate values" and the second pass opens the gates. You will test what the released weights alone can tell you about that claim.

### Two banks in the second pass

In the first pass, each core layer behaves like an ordinary GLM-5 layer: it writes its keys and values to the cache (bank 1) and attends to the top-2,048 positions its indexer chose.

In the second pass, the same layer has a different input, so it produces new keys and values. Keeping all of them would add a second full cache for 28 layers. GLM-5.4 keeps only a **sliding window of 128** of them (`loop_swa_window`; bank 2). A second-pass query then attends to:

1. **Bank 1 at the first pass's top-2,048 positions.** The second pass runs no indexer of its own; it reuses the indices.
2. **Bank 2 over the last 128 tokens.**

The SGLang cookbook states both sources. Our lab joins them in **one softmax**, like DeepSeek's window and global entries in lesson [23.4](lesson-04.md); the cookbook does not say so explicitly, so this is again the course's reading.

### The forward pass, exactly

This is everything a training or serving implementation has to compute for one text token, at full size. Labels: **[D]** documented (config, report, cookbook), **[P]** standard practice in the DeepSeek-style MLA/MoE family that GLM-5's config fields follow, **[I]** the course's inference.

**Embedding.** $x_0 = E[\text{token}]$, $E \in \mathbb{R}^{154{,}880 \times 6{,}144}$ [D]. The output head is a separate matrix (`tie_word_embeddings: false`) [D].

**Every block** (pre-norm, RMSNorm with $\epsilon = 10^{-5}$) [D for eps; P for placement]:

$$x \leftarrow x + \operatorname{Attn}(\operatorname{RMSNorm}(x)), \qquad x \leftarrow x + \operatorname{FFN}(\operatorname{RMSNorm}(x))$$

**Attention (MLA + DSA)**, for input $u \in \mathbb{R}^{6144}$ at position $t$:

1. Queries: $c^Q = \operatorname{RMSNorm}(W^{DQ} u) \in \mathbb{R}^{2048}$, then $W^{UQ} c^Q \to 64$ heads $\times$ (192 non-rotated + 64 rotated) [D for sizes; P for the norm].
2. Keys and values: $W^{DKV} u \to$ a latent $c^{KV} \in \mathbb{R}^{512}$ plus a shared rotated key $k^R \in \mathbb{R}^{64}$; $\operatorname{RMSNorm}(c^{KV})$, then $W^{UK}, W^{UV}$ give each head 192 key and 256 value dimensions [D for sizes; P for the norm]. The cache stores only $c^{KV}$ and $k^R$: 576 values.
3. Rotary embedding on the 64 rotated dimensions, interleaved pairs, base 8,000,000 (`rope_interleave: true`). For images and video the 32 rotation pairs are split 8 / 12 / 12 between time, height and width (`mrope_section`) [D].
4. Score scale $1/\sqrt{256}$ (the query/key head width, `qk_head_dim` 256) [P].
5. **Indexer** (owner layers only): $I_{t,s} = \sum_{j=1}^{32} w_{t,j}\,\operatorname{ReLU}(q^I_{t,j}\cdot k^I_s)$, with $q^I$ from $c^Q$ (32 heads × 128), $k^I$ from $u$ through its own norm (`indexer.k_norm`), and $w$ from $u$ (`indexer.weights_proj`) [D for the formula in DeepSeek-V3.2, equation 1, and the tensor names in GLM-5.4's quantisation list; I that GLM uses it unchanged]. The indexer has its own interleaved RoPE (`indexer_rope_interleave`) [D].
6. Selection: the top 2,048 earlier positions by $I_{t,\cdot}$, with a **deterministic** top-k (lesson [23.3](lesson-03.md)) [D]. Non-owner layers reuse the last owner's selection [D]. With fewer than 2,048 earlier tokens, attention is simply dense.
7. Output: concatenate 64 × 256 values, project to 6,144.

**FFN.** Layers 0–2: SwiGLU, $W_2(\operatorname{SiLU}(W_g u) \odot W_u u)$ with inner width 12,288 (`hidden_act: silu`) [D]. Layers 3–77: MoE [D]:

$$s_e = \sigma(r_e^\top u) \ (\text{float32}), \quad \mathcal{T} = \operatorname{top8}_e\,(s_e + b_e), \quad y = \text{shared}(u) + 2.5 \sum_{e \in \mathcal{T}} \frac{s_e}{\sum_{e' \in \mathcal{T}} s_{e'}}\,\text{expert}_e(u)$$

The bias $b_e$ (`e_score_correction_bias`) picks experts but never weights them (`topk_method: noaux_tc`); it is moved outside the optimizer, up for under-used experts and down for over-used ones (lesson [23.2](lesson-02.md) gives the speed). `n_group: 1`, `topk_group: 1`: no group-limited routing.

**Loop** (layers 26–53, lesson text above): pass 1 → damp gate 1 → pass 2 with two banks and reused indices → damp gate 2 [D for structure; I for the gate formula].

**Output.** RMSNorm, then the 154,880-way head. **MTP:** one extra layer predicts token $t+2$ from the final hidden state at $t$ and the embedding of token $t+1$, sharing embedding and head [D for one layer; P for the input wiring as in DeepSeek-V3].

### Every field that matters in the released config

| Group | Fields (`text_config`) | Value |
|---|---|---|
| Size | `hidden_size`, `num_hidden_layers`, `vocab_size` | 6,144; 78; 154,880 |
| Loop | `loop_prelude_layers`, `loop_layers`, `loop_coda_layers`, `loop_cycles`, `loop_swa_window` | 26, 28, 24, 2, 128 |
| Attention | `num_attention_heads`, `num_key_value_heads`, `q_lora_rank`, `kv_lora_rank` | 64, 64, 2,048, 512 |
| Head widths | `qk_nope_head_dim`, `qk_rope_head_dim`, `qk_head_dim`, `v_head_dim` | 192, 64, 256, 256 |
| Indexer | `index_n_heads`, `index_head_dim`, `index_topk`, `indexer_types` | 32, 128, 2,048; "full" at 0, 1, 2, 6, 10, …, 74, else "shared" |
| MLP | `first_k_dense_replace`, `intermediate_size`, `moe_intermediate_size` | 3, 12,288, 2,048 |
| Experts | `n_routed_experts`, `num_experts_per_tok`, `n_shared_experts` | 256, 8, 1 |
| Router | `scoring_func`, `topk_method`, `norm_topk_prob`, `routed_scaling_factor`, `moe_router_dtype` | sigmoid, noaux_tc, true, 2.5, float32 |
| Position | `max_position_embeddings`, `rope_theta`, `mrope_section` | 1,048,576; 8,000,000; [8, 12, 12] |
| MTP | `num_nextn_predict_layers`, `index_share_for_mtp_iteration` | 1, true |
| Other | `attention_bias`, `rms_norm_eps`, `tie_word_embeddings` | false, 1e-5, false |
| Vision | `depth`, `hidden_size`, `num_heads`, `patch_size`, `spatial_merge_size`, `temporal_patch_size`, `out_hidden_size` | 24, 1,024, 16, 14, 2, 2, 6,144 |
| Weights | `quantization_config` | FP8 E4M3, dynamic activation scales; embeddings, head, norms, routers and indexer projections kept unquantised |

The FP8 checkpoint is `zai-org/GLM-5.4`; `zai-org/GLM-5.4-BF16` holds the same weights in BF16.

### The prompt format

From the released `chat_template.jinja`:

- Every prompt starts with `[gMASK]<sop>`. Turns are marked `<|system|>`, `<|user|>`, `<|assistant|>` and `<|observation|>` (tool results).
- The system block always carries a line `Reasoning Effort: Low`, `High` or `Max`; the default is Max.
- Generation starts after `<|assistant|><think>`. Earlier assistant turns are rendered as `<think>…</think>` followed by the answer. With `clear_thinking: false` (the default) earlier reasoning is kept; with `true` it is replaced by an empty `<think></think>`.
- Tools are declared inside `<tools></tools>` in the system block. A call is written `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>`, and its result comes back as `<tool_response>…</tool_response>` in an observation turn. Arguments are XML-like rather than JSON so that code needs no escaping (the design reason given in the GLM-4.5 report).
- Images and videos are placed as `<|begin_of_image|><|image|><|end_of_image|>` and the video equivalents.
- Generation stops at any of the token IDs 154820, 154827 or 154829 (`generation_config.json`).

A fine-tuning set that does not render exactly this format teaches the model a different one. Render training data with the released template, never by hand.

## Worked example

### The gate by hand

$x_{\text{in}} = (3, 4)$, $h = (13, -6)$, $w = 0$, $b = 0$. Then $\beta = \sigma(0) = 0.5$ and

$$x_{\text{out}} = (3, 4) + 0.5\,\big((13, -6) - (3, 4)\big) = (3, 4) + (5, -5) = (8, -1).$$

With $b = 50$, $\beta \approx 1$ and $x_{\text{out}} = h$. Scaling $x_{\text{in}}$ by 100 leaves $\beta$ unchanged, because the gate reads the normalised input.

### One softmax over two banks

A second-pass query has scores 1.0 and 0.0 against its two picked bank-1 entries and 0.0 against its one bank-2 entry. One softmax gives

$$\frac{e^{1}}{e^{1} + 2} = 0.576, \qquad \frac{1}{e^{1} + 2} = 0.212, \qquad 0.212.$$

Two separate softmaxes averaged would give 0.366, 0.134 and 0.5: the single window entry would get the largest weight just for being alone in its bank.

### The cache per token

Per layer, MLA stores 512 + 64 = 576 values per token. Each indexer owner also stores a 128-value index key:

$$78 \times 576 + 21 \times 128 = 44{,}928 + 2{,}688 = 47{,}616 \text{ values per token}.$$

At one byte per value (FP8) that is 47.6 KB per token, or 49.9 GB at 1,048,576 tokens. The loop bank is constant: $28 \times 128 \times 576 = 2{,}064{,}384$ bytes, about 2 MB. A full second cache would have cost 16.9 GB at 1M tokens.

## Shapes and cost

| Quantity | Formula | Result | Published |
|---|---|---|---|
| Attention, one layer | MLA projections | 165.0M | — |
| One expert | 3 × 6,144 × 2,048 | 37.7M | — |
| Stored | embeddings + 3 dense + 75 MoE layers + 21 indexers | 743.4B | 744B (GLM-5 report; ~754B with MTP and vision) |
| Read once per token | 8 + 1 experts per MoE layer | 41.2B, or 39.3B without embeddings | 40B active (GLM-5 report) |
| Applied per token | plus a second visit to layers 26–53 | 55.5B (+35%) | not published |
| Cache | above | 47,616 values/token | — |

Norms, the MTP layer and the vision tower are left out of the ledger. The 35% extra compute applies to every token, in prompts and in generation. It is not the "about 10% more training compute" of the announcement, which refers to a 30B conversion experiment (lesson [23.2](lesson-02.md)).

### Training memory and compute at full size

These are the numbers you plan a cluster with. They are arithmetic on the ledger, not published figures.

| Item | Formula | Size |
|---|---|---|
| BF16 weights | 744B × 2 bytes | 1.49 TB |
| BF16 gradients | 744B × 2 bytes | 1.49 TB |
| FP32 master weights | 744B × 4 bytes | 2.98 TB |
| Muon momentum (one FP32 buffer) | 744B × 4 bytes | 2.98 TB |
| Total model and optimizer state | | about 8.9 TB, before activations |
| Base run compute | 6 × 40B active × 28.5T tokens | $6.8 \times 10^{24}$ FLOPs |
| One looped training token | 6 × 55.5B | $3.3 \times 10^{11}$ FLOPs |

Muon keeps one buffer where AdamW keeps two, which saves about 3 TB at this size. Spread over 1,024 GPUs with fully sharded state, the 8.9 TB is under 9 GB per GPU, so at 200K-token sequences activations, not state, decide the layout. At a sustained 400 TFLOP/s per GPU (an assumed 40% of an H100's dense BF16 peak), the base run is about 4.7M GPU-hours: some 48 days on 4,096 GPUs. Z.ai does not publish its cluster.

### Serving it in production

**Hardware.** The FP8 checkpoint is about 760 GB (754B parameters at one byte, plus the parts kept in BF16). It fits one node of 8 × H200 (1,128 GB) or larger, not 8 × H100 80 GB (640 GB). The vLLM recipe serves it with tensor parallelism 8 on 8 × H200, and with data-parallel ranks on MI350X and GB200.

**Cache capacity.** Under tensor parallelism, MLA's single 576-value latent cannot be split by head, so every rank keeps the whole cache. Per H200, about 141 − 95 = 46 GB remain after weights. At BF16 (95.2 KB per token) that is about 480K tokens before activations, CUDA graphs and allocator reserve; vLLM measures about 335K. At FP8 KV it measures about 568K. This replication is why MLA models are often served with data-parallel attention instead of tensor-parallel attention for long contexts.

**The loop's pool.** The second pass's window cache is a separate small pool. SGLang sizes it with `--swa-full-tokens-ratio` (0.1 by default in the cookbook, 0.15 on prefill workers).

**Commands** (from the model card and recipes, checked 2026-12-25):

```bash
vllm serve zai-org/GLM-5.4 --tensor-parallel-size 8
```

Add `--kv-cache-dtype fp8` for the larger cache. For SGLang, use the cookbook's launch command for your platform; its context-parallel layouts reach 991K-token prompts with a time to first token of 47–60 s on GB300 / B300 nodes.

**Warm-up.** The first request above 512K tokens triggers a one-time DeepGEMM kernel compilation (SGLang), and a cold vLLM start JIT-compiles DeepGEMM kernels; raise `VLLM_ENGINE_READY_TIMEOUT_S` and send warm-up requests before taking traffic.

**Measured throughput** (vLLM recipe, 8 × H200, TP8, FP8 weights, BF16 KV, 1K in / 1K out, 64 concurrent requests): 1,386 output tokens/s with a median 44.5 ms per output token. Z.ai's API reports up to 200 tokens/s per stream off-peak and 70–80 at peak.

**Sampling.** Temperature 1.0, top-p 0.95, reasoning effort Max, thinking enabled and kept across turns (`clear_thinking: false`). Stream both text and tool calls. Budget for long outputs (up to 128K tokens), and watch for the "marathon thinking" Z.ai names as a limitation: set a maximum length per request and alert on its hit rate.

**Speculative decoding.** The built-in MTP layer drafts tokens and reuses the sparse indices across draft steps; enable it with your engine's MTP / NextN speculative option per the recipe.

**Licence.** The custom GLM-5.4 License is MIT-style (use, modify, fine-tune, redistribute with the notice), except that a model-as-a-service operator with more than USD 1 billion of revenue in 12 months must pass Z.ai's security review before commercial use. Read the `LICENSE` file before deploying.

## Build it

You will write the per-layer parameter count, the ledger, the cache counter, the damp gate and the two-bank attention. The model's facts are in `labs/common/frontierlab/dossier.py`, copied from the released config, together with the two released gate biases and the norms of the two gate weight vectors. The script `glm_ledger.py` then prints the ledger and what those gate values imply.

## What the evidence says

- **The layer split, attention and experts: PUBLICLY DOCUMENTED** in `config.json`, the SGLang cookbook and the vLLM recipe. Our ledger reproduces 744B stored, and 39.3B active without embeddings against the GLM-5 report's 40B.
- **The gate formula and the single softmax over two banks: INFERENCE** from the weights and the serving docs; the reference code was not reachable when this lesson was checked.
- **"Small gates in pass 1, open gates in pass 2":** company claim. The released biases are −0.033 and −0.015, so with the input direction ignored both gates sit at $\beta \approx 0.49$–$0.50$. For random input directions, 90% of $\beta$ values fall in 0.38–0.60 (pass 1) and 0.43–0.57 (pass 2). The gate can still saturate: the largest possible $|w^\top x|$ is 21.5 and 13.5. The claim is therefore about the directions real hidden states take, which you can only check by running the model on real text.
- **"Comparable to 2T–3T parameter models":** company claim from a win-rate chart, with no numeric table.
- **Shorter answers:** the announcement reports 10–14% shorter outputs on GPQA-Diamond and MMLU-Pro, mostly from shorter reasoning. It also names a limitation: the model tends to get caught in overly long "marathon thinking" loops.

## Lab

> [!NOTE]
> This lab rebuilds and measures mechanisms. It compares no trained models, so it has no experiment contract.

**Folder:** [`labs/module-23/lesson-01/`](../../labs/module-23/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-23/lesson-01` passes and your notes explain the gate numbers.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s | the steps below |

1. **Implement** the five TODOs in `lab.py`: `layer_params`, `ledger`, `kv_bytes`, `damp` and `two_bank_attention`. `indexer_layers` is given.
2. **Test:** `pytest labs/module-23/lesson-01`.
3. **Measure:** `python labs/module-23/lesson-01/glm_ledger.py`.
4. **Write** three sentences: how much the loop costs per token in compute and in cache, what the released gate biases do and do not tell you, and the experiment that would test the "small gates in pass 1" claim.

<details>
<summary>Hint for TODO 1</summary>

Count attention first: query down and up, the key/value latent with its RoPE part, the key/value up-projection, and the output. Add the indexer only for the 21 owner layers. A dense layer has one SwiGLU of width 12,288; a MoE layer stores 257 experts and a router but reads only 9 experts and the router.

</details>

<details>
<summary>Hint for TODO 5</summary>

Build the two score matrices, mask bank 1 to the picked and causal positions and bank 2 to the causal window, concatenate them along the key axis, and take one softmax. Mark unused index slots (−1) so that they select nothing.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-01/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-01`.

</details>

## Common mistakes

- **Quoting 744B as the compute per token.** That is storage. A token reads about 40B parameters once and 55.5B in total, because 28 layers run twice.
- **Assuming the second pass doubles the cache.** It adds a 128-token window per core layer, about 2 MB in all.
- **Running an indexer in the second pass.** It reuses the first pass's top-2,048 positions.
- **Confusing the two "extra compute" numbers.** +35% per token at inference; about +10% total training compute, measured on a 30B model.
- **Calling the gate formula documented.** It is inferred from the released weights.

## References

- Z.ai, *GLM-5.4* model card, `config.json` and `LICENSE` (checked 2026-12-25). https://huggingface.co/zai-org/GLM-5.4
- Z.ai, *GLM-5.4* announcement, developer docs (checked 2026-12-25). https://docs.z.ai/guides/llm/GLM-5.4
- SGLang, *GLM-5.4* cookbook (checked 2026-12-25). https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4
- vLLM, *GLM-5.4* recipe (checked 2026-12-25). https://recipes.vllm.ai/zai-org/GLM-5.4
- GLM-5 Team, *GLM-5*, 2026, section 2.1. https://arxiv.org/abs/2602.15763
- Z.ai, *GLM-5.2* blog, 2026. https://huggingface.co/blog/zai-org/glm-52-blog
- DeepSeek-AI, *DeepSeek-V3.2*, 2025, section 2.1. https://arxiv.org/abs/2512.02556
- GLM-4.5 Team, *GLM-4.5*, 2025, section 3.1. https://arxiv.org/abs/2508.06471
- Z.ai, `chat_template.jinja` and `generation_config.json` of GLM-5.4 (checked 2026-12-25). https://huggingface.co/zai-org/GLM-5.4

## Next

[23.2 · GLM-5.4: from base model to looped model](lesson-02.md)
