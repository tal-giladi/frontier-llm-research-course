---
id: "23.5"
module: 23
minutes: 35
practice_minutes: 50
prerequisites: ["23.4", "07.1", "08.3"]
objectives:
  - State DeepSeek-V4.1-Flash's pre-training recipe completely: data, schedule, batch, optimizers and their constants.
  - Implement the Sinkhorn-balanced update for embeddings and show what it equalises.
  - Explain why text and image tokens get separate balancing biases, and why the main cache is FP4 with a scale per 16 values.
volatility: implementation
sources:
  - title: "DeepSeek-V4.1-Flash report (sections 2.1.1, 2.4.4, 2.5, 3.1, 4)"
    url: https://arxiv.org/abs/2609.19969
  - title: "DeepSeek-V4.1-Flash-1214 model card and config.json"
    url: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
  - title: "SinkGD: Sinkhorn-balanced gradient descent (Scetbon et al., 2025)"
    url: https://arxiv.org/abs/2502.06742
last_verified: "2026-12-25"
---

# 23.5 · DeepSeek-V4.1-Flash: pre-training

V4.1-Flash was trained from scratch on 45 trillion tokens of text and images, with sparse attention from the first step and no instability, according to its report. This lesson lists everything the report says about that run, then builds the two pieces that are new: the optimizer for the giant embedding tables, and per-modality expert balancing.

## Why this matters at a frontier lab

A recipe is a list of decisions, and most reports leave half of them out. This one gives the schedule, the batch, all optimizer constants and the data rules. Knowing which settings are published lets you tell a reproduction apart from a guess.

## The idea

### The whole run

| Setting | Value |
|---|---|
| Tokens | 45T, text-only to multimodal 7 : 1 |
| Start | from scratch, sparse attention at 64K context, no dense warm-up |
| Context | 64K, extended to 1M at 34T tokens |
| Batch | 100.6M tokens, fixed (1,536 sequences of 65,536) |
| Learning rate | linear warm-up over 2,000 steps to 2.6e-4; constant to 28T; cosine to 2.6e-5 at 40T; constant to 45T |
| Steps | about 447,000 |
| Masking | attention never crosses document boundaries |
| Packing | best-fit, padding at most 1 in 10,000 tokens |
| MTP | none; the DSpark drafter is trained afterwards with the backbone frozen |

### Three optimizers

| Parameters | Optimizer | Constants |
|---|---|---|
| Linear weights of the backbone, Engram projections, vision projector | Muon | momentum 0.95, Nesterov, weight decay 0.1, update RMS rescaled to 0.18 |
| Query and key weights | head-wise Muon | each head orthogonalised separately |
| Norm weights, biases, scales | AdamW | β = (0.9, 0.95), ε = 1e-20, weight decay 0.1 on norms only |
| Token embedding, output head, Engram tables | Sinkhorn-balanced update | momentum 0.95, 11 steps, row mask 1e-3, ε = 1e-20, no weight decay, Engram learning rate ×5 |

**Head-wise Muon.** Plain Muon orthogonalises a whole query matrix at once, which gives every head the same preconditioner. Splitting by head lets each head update at its own scale. GLM-5 found the same thing with its "Muon Split" (lesson [07.1](../module-07/lesson-01.md)).

**Sinkhorn balancing.** Adam would need two extra copies of 197B Engram parameters. The balanced update keeps only a momentum buffer, as Muon does. Instead of orthogonalising, it rescales the update so that every row and every column have the same size:

1. Momentum, then a Nesterov look-ahead: $m \leftarrow \mu m + (1-\mu) g$, $u = \mu m + (1-\mu) g$.
2. Rows with $\lVert u_i \rVert \le 10^{-3}$ (tokens that barely appeared) are set to zero.
3. Divide each row by its length, then each column, and so on: 11 steps, starting and ending with rows.
4. Multiply by $\sqrt{d}$, so each row has RMS 1, and step $W \leftarrow W - 0.18\,\eta\, Z$.

A row is one token or n-gram, and a column is one hidden feature. A rare token whose gradient is tiny still gets a full-size update, the same as Adam would give it.

### Balancing experts per modality

DeepSeek balances experts without an auxiliary loss: each expert has a bias added to its score for selection only, raised when it is under-used and lowered when over-used. V4.1 keeps **two** sets of biases, one for text and one for image tokens, each updated from its own counts at speed 0.001. A small per-sequence balance loss (weight 1e-4) stays as a safeguard.

### Vision

The ViT was trained before the language model, in two phases:

1. **Contrastive**, on about 47B image–text pairs at up to 224 × 224 pixels.
2. **Generative**, with a small 4B MoE language model on 236B tokens at 544² to 1,344² pixels. The small model was then discarded.

During pre-training the ViT is frozen until the learning-rate decay starts. Its last norm and the projector train throughout. At 28T tokens it is unfrozen with a smaller learning rate.

### Data

- **Text:** a scaling ladder of models and data sizes guides the mix. Output of weaker models and poor machine translation is removed, treated as "implicit duplication". Newer code repositories are added. Domain experts define finer quality criteria.
- **Image–text pairs:** alt text is kept if it is relevant enough, and near-identical images are deduplicated.
- **Interleaved documents** from web pages and PDFs pass cheap filters first, then image-aware filters, then quality scoring by SmolVLM. Rejected documents are partly recycled into pairs.
- **Domain data:** grounding, OCR, image–code pairs and computer-use trajectories. Large-scale synthesis was avoided.
- **Merging:** where a sample exists in both pipelines, the multimodal version replaces the text one.

### Training systems

- The ViT runs outside the language model's parallel layout, in three phases per step: ViT forward, language model forward and backward, ViT backward.
- In contrastive training, each all-gather of features hides behind the other modality's computation.
- Images of a long sequence are spread across the context-parallel ranks, and each is loaded once.
- Layers that share caches can sit on different pipeline stages. A light copy of the shared indexer runs on each stage, shared states travel with the normal pipeline messages, and each state is freed after its last user's backward pass.
- Engram tables are split by rows, fetched in FP8 for the whole batch before each stage starts, and their gradients are returned after the backward pass.

### The cache format, trained in

The main global cache is stored as **E2M1**: 4-bit values with magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6, and one E4M3 scale per 16 values. This is NVFP4 without its second, global scale. The report argues the global scale is unnecessary: after RMSNorm, a 512-value entry cannot exceed about $\sqrt{512} \approx 22.6$ in any channel, and about 10 is seen in practice. The format reaches $448 \times 6 = 2{,}688$.

The format was added by quantisation-aware training **in post-training**, applied after RoPE. The window caches stay in FP8 because they proved sensitive. The indexer has used MXFP4 since V4.

## Worked example

### Sinkhorn on a 2 × 2 update

$u = \begin{pmatrix} 3 & 4 \\ 0.3 & 0.1 \end{pmatrix}$.

**Rows.** The lengths are 5 and 0.316, so the result is $\begin{pmatrix} 0.6 & 0.8 \\ 0.949 & 0.316 \end{pmatrix}$.

**Columns.** The lengths are 1.126 and 0.860, so the result is $\begin{pmatrix} 0.533 & 0.930 \\ 0.843 & 0.368 \end{pmatrix}$.

**Rows again.** The second row had been 30 times smaller than the first. Now both rows have length 1, and the columns are already close to equal. Signs never change: the update is rescaled, not rotated.

### E2M1 on one group

The values 12, −4.9, 3.4, 0.4 and 0.6 (the rest of the 16 are zero) have a largest magnitude of 12, so the scale is 12 / 6 = 2. Divided by the scale, the values are 6, −2.45, 1.7, 0.2 and 0.3. Rounded to the nearest level they become 6, −2, 1.5, 0 and 0.5, which gives back 12, −4, 3, 0 and 1.

## Shapes and cost

| Quantity | Value |
|---|---|
| Sinkhorn steps per update | 11 passes over the table |
| Optimizer state, embeddings and Engram | 1 buffer (Adam would need 2) |
| Main cache, per value | 4 + 8/16 = 4.5 bits |
| Indexer keys, per value | 4 + 8/32 = 4.25 bits |

DeepSeek keeps the row and column scales between passes, so it never writes the whole normalised table to memory.

## Build it

In `lab.py` you write the schedule, the balancing and the full step, per-modality bias updates, the E2M1 quantiser and the straight-through estimator. `recipe.py` then prints the schedule and runs three toys.

## What the evidence says

- **The recipe: PUBLICLY DOCUMENTED** (report, section 4.2). The corpus composition by source is not published.
- **"Sinkhorn balancing beats Adam for these tables," "head-wise Muon beats Muon" and "no instability":** company claims without ablation tables in the report. Head-wise Muon has independent support from GLM-5 and Kimi K3.
- **Our toys, measured 2026-12-25:**
  - On a Zipf-shaped table, 3 Sinkhorn steps take the column spread from 33× to 1.10×, and 11 steps to 1.000×. Row normalisation alone leaves 28.6×.
  - With one shared bias, the busiest expert takes 3.9× the mean load of image tokens, while the total looks balanced (1.01×). With one bias per modality, both stay at about 1.01–1.03×.
  - On normalised latents with uneven channels, E2M1 with a scale per 16 has 9.0% relative error, a scale per 32 10.7%, and MXFP4's power-of-two scale per 32 14.0%. That ordering matches the report's statement that the chosen format was more accurate.

## Lab

> [!NOTE]
> This lab rebuilds the recipe's pieces and tests them on toys. It compares no trained models, so it has no experiment contract.

**Folder:** [`labs/module-23/lesson-05/`](../../labs/module-23/) · **Time:** about 50 minutes · **Pass check:** `pytest labs/module-23/lesson-05` passes; your notes explain all three toy tables.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s, `recipe.py` under a minute | the steps below |

1. **Implement** the six TODOs in `lab.py`.
2. **Test:** `pytest labs/module-23/lesson-05`.
3. **Run:** `python labs/module-23/lesson-05/recipe.py`.
4. **Write:** what a shared bias hides in the expert table, and when you would choose a scale per 32 values.

<details>
<summary>Hint for TODO 2</summary>

Mask first, then loop `k` from 0 to `steps - 1`, normalising along dimension 1 (rows) when `k` is even and dimension 0 (columns) when it is odd. Masked rows are zero and stay zero, as long as you add `eps` to the divisor.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-05/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-05`.

</details>

## Common mistakes

- **Applying weight decay to the embedding tables.** The balanced update has none.
- **Letting the bias scale the expert output.** It only picks experts.
- **Quantising before RoPE** and assuming it matches the shipped cache. DeepSeek quantises after.
- **Starting the Sinkhorn loop with columns.** The algorithm starts and ends with rows; that is why the step count is odd.

## References

- DeepSeek-AI, *DeepSeek-V4.1-Flash*, 2026, sections 2.1.1, 2.4.4, 2.5, 3.1 and 4. https://arxiv.org/abs/2609.19969
- DeepSeek-AI, *DeepSeek-V4.1-Flash-1214* model card and `config.json`. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- Scetbon et al., *SinkGD*, 2025. https://arxiv.org/abs/2502.06742

## Next

[23.6 · DeepSeek-V4.1-Flash-1214: post-training](lesson-06.md)
