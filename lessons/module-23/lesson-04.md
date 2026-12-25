---
id: "23.4"
module: 23
minutes: 40
practice_minutes: 60
prerequisites: ["05.4", "06.2", "06.4"]
objectives:
  - Trace a prompt token and a generated token through DeepSeek-V4.1-Flash's encoder, decoder and shared caches.
  - Derive the published 890 cache bytes per token and the 552B, 196B, 8B and 16B parameter figures from the released config.
  - Explain which parts of the cache state are exact and which are approximate after a bounded replay.
volatility: implementation
sources:
  - title: "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (sections 2, 3.2 and 4.2.1)"
    url: https://arxiv.org/abs/2609.19969
  - title: "DeepSeek-V4.1-Flash-1214 model card, config.json and inference code"
    url: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
  - title: "DeepSeek-V4 report (CSA, HCA, mHC)"
    url: https://arxiv.org/abs/2606.19348
last_verified: "2026-12-25"
---

# 23.4 · DeepSeek-V4.1-Flash-1214: the architecture

DeepSeek-V4.1-Flash-1214 was released on 2026-12-14 under the MIT licence. Its `config.json` is identical to that of the first V4.1-Flash release (2026-09-10), so the September technical report describes its architecture. This lesson takes the whole model apart: 40 layers, 552B backbone parameters, 196B parameters of n-gram memory, and a global cache of 890 bytes per token.

## Why this matters at a frontier lab

An agent rereads a long, growing context at every tool call. Its bill is mostly prompt processing and cache storage, not generation. V4.1-Flash is designed around those two costs. If you can derive its numbers from its config, you can price your own variant before you train it.

## The idea

### The path of a token

```mermaid
flowchart LR
  T[Text embeddings] --> E
  I[Image: ViT + projector] --> E
  E["Causal encoder<br/>layers 0-19"] --> H["Encoder output"]
  H --> G["Decoder global KV<br/>made once, at layer 20"]
  H --> D["Decoder<br/>layers 20-39"]
  G --> D
  D --> O[Next token]
```

**Causal Encoder-Decoder (CED).** Layers 0–19 are the encoder and 20–39 the decoder. Both are causal. In general, CED lets a decoder layer project its global keys and values from the encoder's final hidden state instead of its own. In this model only layer 20 does so, and the other decoder layers share its cache. The prompt therefore only needs the encoder. The decoder runs over just the last 128 prompt tokens, to fill its local windows. That removes nearly half of the prompt's computation.

Training gets no such saving: every position has a loss, so all 40 layers run.

### CSA2: two sources of keys and values

Each layer attends to two sets of entries inside one softmax:

1. **Its own sliding window** of the last 128 tokens, stored in FP8.
2. **512 selected entries** of a compressed global cache, stored in FP4 and shared between layers.

Layers 0 and 1 have only the window. Every other layer has one of three fixed modes:

| Mode | Global KV | Top-512 indices | Layers |
|---|---|---|---|
| Full | computes its own | computes its own | 2, 8, 14, 20 |
| Reindex | shared | computes its own | 24, 28, 32, 36 |
| Reuse | shared | shared | the other 30 |

Encoder caches merge every 2 tokens into one entry. The decoder cache keeps one entry per token.

CSA2 simplifies the CSA of lesson [05.4](../module-05/lesson-04.md) in three ways. Neighbouring entries no longer overlap. The position embedding inside the compressor is gone. The index keys are projected from the main KV entry, not from a separate compression path. HCA is not used at all.

Details from the released inference code:

- **One KV head.** 64 query heads of width 512 share a single 512-wide vector that serves as both key and value.
- **Rotation.** RoPE acts on the last 64 of the 512 dimensions. Because the value is rotated too, the attention output is rotated back by the query's position.
- **Two RoPE settings.** Layers 0–1 use base 10,000. All other layers use base 160,000 with YaRN ×16 from 65,536 positions.
- **Sink.** Each head has a learned sink logit, so it can attend to nothing.
- **Compressor.** Per channel, a softmax over the 2 tokens of a group weights their values. An entry takes the position of its group's first token.
- **Low-rank projections.** Queries go 5,120 → 1,280 → 64 × 512. The output splits into 8 groups, each projected to 1,024, then all to 5,120.

### Hierarchical Sparse Indexer

An indexer has 32 query heads of width 128. A score is a weighted sum of rectified dot products, with weights predicted from the hidden state. Scanning a million entries in five decoder layers would be expensive, so only layer 20 scans everything:

1. Layer 20 scores all positions and takes its own top 512.
2. It also scores each block of 8 positions by its best member and keeps the best 2,048 blocks. The newest block is always kept.
3. Layers 24, 28, 32 and 36 pick their top 512 from those 16,384 candidates only.

This restriction was added during post-training and applied the same way in training and serving.

### Bounded replay: accepting an approximate state

Window caches are only useful for minutes, so V4.1 keeps them in a small host-memory pool and stores only the global cache for 72 hours or more. What if a returning request finds the global cache but not the windows?

Rebuilding the windows of $L$ stacked window layers exactly needs about $L \times 128$ tokens, because each layer looks 128 tokens further back. V4.1 replays **only the last 128 tokens** and accepts the error. The decoder uses the same shortcut on every prompt, and post-training simulated it.

### Residual streams: Single-Pass mHC

The model keeps 4 parallel residual streams (lesson [06.2](../module-06/lesson-02.md)). Each block reads a mix of them and writes back to all. In V4 the read weights depended on the current streams, which forced several passes over memory. Here each sublayer uses the read weights computed by the **previous** sublayer. One fused kernel can then do everything in a single pass. For $n$ streams, activation traffic falls from $4n+4$ to $2n+2$ vectors: from 20 to 10.

### Experts

Every layer has 384 routed experts, 6 active per token, plus 1 shared expert. Each is a SwiGLU with inner width 2,304. The router scores with $\sqrt{\text{softplus}(x)}$. Balancing biases decide **which** experts are picked but never scale their output; the chosen weights are normalised and multiplied by 1.5. Text and image tokens have separate biases. Activations are clamped at 10 to stay inside low-precision ranges.

### Engram: n-gram memory

Two lookup modules, at layers 1 and 14, add facts without computation (lesson [06.4](../module-06/lesson-04.md)):

- Token ids are first merged by normalised spelling, from 129,280 to 99,092 ids, so "The" and "the" share an entry.
- The last 2, 3 and 4 tokens are hashed, 8 ways each. That gives 24 lookups per module, each into its own table of about 16M rows of width 256.
- Table sizes are distinct primes. N-grams never cross an image.
- A gate per residual stream compares the retrieved key with the stream and decides how much of the value to add.

The addresses depend only on the input text, so the rows can be fetched from host memory in advance.

### Vision and drafting

**DeepSeek-ViT** has 32 layers of width 1,024, 16 heads, patches of 14 pixels and 2D-RoPE. Groups of 3 × 3 patches are merged, then a two-layer MLP maps them to width 5,120. Images up to about 1,344 × 1,344 pixels are supported.

**DSpark** replaces the usual MTP head for speculative decoding (lesson [15.2](../module-15/lesson-02.md)). Three blocks with 128 experts (3 active) read the inputs of layers 37–39 and draft 5 tokens in parallel. A rank-256 table then adjusts each draft for the token before it, and a confidence head estimates whether each draft will be accepted. The server uses that estimate to decide how many drafts to verify.

## Worked example

### 890 bytes, exactly

A main entry has 512 values at 4 bits, plus one 1-byte scale per 16 values:

$$512 \times \tfrac{1}{2} + \tfrac{512}{16} = 256 + 32 = 288 \text{ bytes}$$

Its index key has 128 values at 4 bits, plus one 1-byte scale per 32 values:

$$128 \times \tfrac{1}{2} + \tfrac{128}{32} = 64 + 4 = 68 \text{ bytes}$$

One entry is 356 bytes. The three encoder caches hold half an entry per token and the decoder cache a full one:

$$3 \times \tfrac{356}{2} + 356 = 534 + 356 = 890 \text{ bytes per token}$$

At 1,048,576 tokens that is 0.93 GB.

### What a block of candidates keeps

Layer 20 scores nine positions as 9, 0, 1, 1, 0, 5, 2, 2, 0. With blocks of 2, the block scores are 9, 1, 5, 2 and 0. Keeping 3 blocks gives the first (9), the third (5) and the newest (0, always kept). The block scoring 2 is dropped, even if a later layer would have loved it.

## Shapes and cost

| Quantity | Formula | Result | Published |
|---|---|---|---|
| One expert | 3 × 5,120 × 2,304 | 35.4M | — |
| Backbone | 40 × (attention + 385 experts) + embeddings | 551.5B | 552B |
| Engram tables | 768M rows × 256 | 196.6B | 196B |
| Used per prompt token | 20 layers, 7 experts each | 8.2B | 8B |
| Used per generated token | 40 layers, 7 experts each | 16.4B | 16B |
| Global cache | above | 890 B/token | 890 B/token |

The indexers' work per query at 1,048,576 tokens falls from 5,242,880 scored positions (five full scans) to 1,114,112, or 4.7 times fewer.

## Build it

You will write the mode resolver, both ledgers, the two-level index and the truncated window mask. The model's facts are in `labs/common/frontierlab/dossier.py`, copied from the released config. The replay script then measures the approximation on a stack of 20 random window layers.

## What the evidence says

- **The structure: PUBLICLY DOCUMENTED**, in the report, the config, the tensor shapes and the reference code. Our ledger reproduces every published size.
- **"No visible quality loss"** from CED, index reuse, FP4 caching and bounded replay: company claim. The report itself names selection errors and replayed states as possible failure points in untested cases.
- **Our replay toy** (random weights, so it shows the mechanism and not DeepSeek's model): with small layer updates, replaying one window gives 0% error in layer 1, 23% in layer 5 and 62% in layer 20. Four windows cut layer 20 to 1.3%. The error is real, which is why simulating the replay in training matters.
- **Our candidate toy** (synthetic scores): if a later layer's scores correlate 0.9 with layer 20's, 93% of its true top 512 are among the candidates. At 0.3 it is 35%. The design works only if the layers are trained to agree.
- **Compared with V4-Flash:** the report claims about a quarter of the global cache and an eighth of the persistent cache.

## Lab

> [!NOTE]
> This lab rebuilds and measures mechanisms. It compares no trained models, so it has no experiment contract.

**Folder:** [`labs/module-23/lesson-04/`](../../labs/module-23/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-23/lesson-04` passes and your notes explain the replay table.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s | the steps below |

1. **Implement** the six TODOs in `lab.py`: `layer_plan`, `kv_bytes_per_token`, `ledger`, `candidate_mask`, `reindex` and `window_mask`.
2. **Test:** `pytest labs/module-23/lesson-04`.
3. **Measure:** `python labs/module-23/lesson-04/replay.py`.
4. **Write** three sentences: why layer 1 is always exact, how many windows you would replay, and what you would test before shipping that choice.

<details>
<summary>Hint for TODO 1</summary>

Walk the layers in order and remember the last layer that wrote global KV and the last one that wrote indices. A Full layer updates both, a Reindex layer only the second.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-04/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-04`.

</details>

## Common mistakes

- **Quoting 8B active parameters for generation.** That is the prompt figure. Generation uses 16B.
- **Counting the sliding windows in the 890 bytes.** They are constant-size and stored elsewhere.
- **Calling the replay exact.** Only the first window layer is.
- **Assuming all decoder layers have their own global cache.** Layer 20 writes it, and 19 layers read it.
- **Treating 1214 as a new architecture.** The config did not change; the weights did.

## References

- DeepSeek-AI, *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, 2026. https://arxiv.org/abs/2609.19969
- DeepSeek-AI, *DeepSeek-V4.1-Flash-1214* model card, `config.json` and `inference/` (checked 2026-12-25). https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- DeepSeek-AI, *DeepSeek-V4*, 2026. https://arxiv.org/abs/2606.19348

## Next

[23.5 · DeepSeek-V4.1-Flash: pre-training](lesson-05.md)
