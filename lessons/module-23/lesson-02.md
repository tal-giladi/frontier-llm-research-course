---
id: "23.2"
module: 23
minutes: 35
practice_minutes: 60
prerequisites: ["23.1", "05.2", "07.1", "10.5"]
objectives:
  - State what is published about the GLM-5 base run, its sparse-attention conversion and the GLM-5.4 loop conversion, and what is not.
  - Implement a looped region, a fair equal-compute baseline, staged parameter freezing and indexer sharing.
  - Run a paired, equal-compute loop-conversion experiment and report its result with an interval.
volatility: implementation
sources:
  - title: "GLM-5 technical report (sections 2.1-2.3, appendix A)"
    url: https://arxiv.org/abs/2602.15763
  - title: "GLM-5.2 blog (IndexShare from mid-training, 1M context)"
    url: https://huggingface.co/blog/zai-org/glm-52-blog
  - title: "IndexCache: sharing indexers across layers (Bai et al., 2026)"
    url: https://arxiv.org/abs/2603.12201
  - title: "GLM-5.4 announcement (Z.ai developer docs)"
    url: https://docs.z.ai/guides/llm/GLM-5.4
last_verified: "2026-12-25"
---

# 23.2 · GLM-5.4: from base model to looped model

GLM-5.4 was not trained from scratch. Its weights went through four stages: GLM-5's dense-attention pre-training and mid-training, a short conversion to sparse attention, GLM-5.2's longer-context training with shared indexers, and finally a continued-training run that turned 28 layers into a loop. This lesson lists what Z.ai published about each stage, then runs a small version of the last one with a fair baseline.

## Why this matters at a frontier lab

Converting a trained model is far cheaper than training a new one, and most architecture changes at large scale now arrive this way: sparse attention, longer context, and here a loop. A conversion result means little without the right comparison, which is the same model trained for the same extra compute **without** the change. This lesson is about building that comparison.

## The idea

### Stage 1: the GLM-5 base run

| Setting | Value (GLM-5 report) |
|---|---|
| Tokens | 28.5T in all: about 27T of pre-training, then 1.55T of mid-training |
| Mid-training | 1T at 32K context, 500B at 128K, 50B at 200K (with some MRCR-style data) |
| Optimizer | Muon (lesson [07.1](../module-07/lesson-01.md)), with **Muon Split**: each head's up-projection is orthogonalised separately |
| Learning rate | warm-up from 0 to 2e-4, cosine decay to 4e-5 by the end of pre-training; mid-training decays linearly from 4e-5 to 1e-5 |
| Batch | batch-size warm-up, as in GLM-4.5; no value given |
| Data | web filtered by an embedding classifier and a world-knowledge classifier; 28% more unique deduplicated code; math and science from web, books and papers; about 10M issue–PR pairs (160B tokens) for software engineering |

Muon Split is why GLM-5 uses MLA. With plain Muon, MLA lagged grouped-query attention in Z.ai's ablation. With per-head orthogonalisation, MLA beat GQA-8 on four of seven benchmarks (HellaSwag, MMLU, C-Eval, RACE) and stayed behind on three (BBH, GSM8K, HumanEval) (table 1 of the report).

### Stage 2: dense to sparse attention

The base model was trained with dense MLA. DSA (lesson [05.2](../module-05/lesson-02.md)) was added at the end of mid-training, in two steps:

1. **Warm-up:** 1,000 steps of 14 sequences of 202,752 tokens, with the learning rate falling from 5e-3 to 2e-4. The indexer learns to predict where dense attention looks. The report says the base weights were frozen in its small ablation; it does not say so for the main run.
2. **Joint training:** 20B tokens of mid-training data at a constant 1e-5, everything trainable.

That is about 23B tokens in all, against 943.7B for DeepSeek-V3.2's conversion. On 128K retrieval and QA tests the dense and sparse bases score about the same (100.0 against 100.0 on multi-query needle tests, 79.7 against 86.0 on SQuAD, 66.3 against 63.0 on HotpotQA). The report's RULER table comes from a smaller GLM-4.7-Flash ablation, not from GLM-5 itself.

During RL, the indexer is frozen by default (lesson [23.3](lesson-03.md)).

### Stage 3: GLM-5.2's shared indexers and 1M context

GLM-5.2 kept the GLM-5 base but changed two things during training:

- **IndexShare** (from the IndexCache paper): after the first three layers, one layer in four keeps its indexer and the others reuse its top-k positions. It was trained in from mid-training at 128K sequence length, not added afterwards.
- **Context** grew from 200K to 1M tokens.

GLM-5.4's config has both, so its starting point was most likely the GLM-5.2 base. The announcement only says "the GLM-5 base model", so this is our **inference**.

### Stage 4: the loop conversion

What the announcement says:

- An already pre-trained base model was adapted into a loop by **continued training**.
- Looped models trained **from scratch** still lag behind unlooped models of the same size; that is the stated reason for converting.
- In a 30B experiment with identical parameter counts, the looped version needed **about 10% more total training compute** and showed clear gains. It was compared after a 200K long-context SFT, in thinking mode.
- The approach was checked at 1B, 4B, 30B and 750B.
- The gains were largest in math, scientific reasoning and long-context tasks.

What it does not say: the token count of the 750B conversion, its schedule, its data mix, how the gates were initialised, or what exactly the 30B baseline was trained on.

That last point matters most. "About 10% more compute" could compare the looped model with the base it started from, or with the base trained for the same extra compute. Only the second comparison isolates the loop. This lesson's experiment builds it.

### The fair baseline

A looped run of $N$ steps applies $L + (c - 1)\,L_{\text{core}}$ layers per token, where $L$ is the stored layer count, $L_{\text{core}}$ the looped layers and $c$ the number of passes. An unlooped model gets the same compute in

$$N_{\text{plain}} = N \cdot \frac{L + (c-1)\,L_{\text{core}}}{L}$$

steps. For GLM-5.4's shape, 1,000 looped steps are worth $1{,}000 \times 106 / 78 = 1{,}359$ plain ones.

The comparison must also be **paired**: every arm of a seed starts from the same pre-trained checkpoint and sees data from the same generator, so the differences between arms are not hidden by differences between seeds (lesson [01.4](../module-01/lesson-04.md)).

### Gate or overwrite?

A loop can replace the state after each pass ($\beta = 1$, "overwrite") or blend it with a learned gate. Right after conversion, a gate that starts at $\beta = 0.5$ keeps the model closer to what it computed before: half of the second pass's change is written. The toy below tests whether that still matters after training.

## Worked example

### A two-pass loop by hand

Let the core double its input, $h = 2x$, and let both gates be 0.5. From $x = (3, 4)$:

- Pass 1: $x_1 = x + 0.5\,(2x - x) = 1.5\,x = (4.5, 6)$.
- Pass 2: $x_2 = 1.5\,x_1 = 2.25\,x = (6.75, 9)$.

With overwrite, the result is $4x = (12, 16)$. The gated loop grows the state less, which is why its norm is easier to keep in range after conversion.

### The conversion budget

DSA warm-up: $1{,}000 \times 14 \times 202{,}752 = 2{,}838{,}528{,}000$ tokens. Add 20B of joint training: 22.84B tokens. That is 0.08% of the base model's 28.5T.

## Shapes and cost

| Stage | Tokens | Published |
|---|---|---|
| Pre-training | about 27T | yes |
| Mid-training | 1.55T | yes |
| DSA conversion | 22.84B | yes (step counts and batch) |
| IndexShare and 1M context (GLM-5.2) | — | no token count |
| Loop conversion (GLM-5.4) | — | no token count; "about 10% extra compute" on 30B |

## Build it

In `lab.py` you write the looped region, the fair step count, which parameters train in each stage, which indexer a layer uses, and the conversion budget. `toy.py` (given) is a six-layer transformer that multiplies permutations of three elements. The product does not commute, so later positions need more steps of composition and extra depth can help. `convert.py` pre-trains it, then spends equal compute three ways from the same checkpoint: train the plain model longer, loop layers 2–3 with gates, or loop them by overwrite.

## What the evidence says

- **The GLM-5 base run and the DSA conversion: PUBLICLY DOCUMENTED** (GLM-5 report, sections 2.1–2.3 and appendix A).
- **IndexShare and 1M context: PUBLICLY DOCUMENTED** for GLM-5.2. That GLM-5.4 started from that base is our inference.
- **"About 10% more compute, clear gains":** company claim from one 30B experiment, without a published baseline definition, token count or table.
- **Our toy** (8 paired seeds, 300 pre-training steps, then 200 looped steps or 267 plain ones): at equal compute the gated loop ends **0.016 ± 0.005 below** simply training the plain model longer (95% interval). Gated and overwrite loops tie (−0.000 ± 0.003). The gate does help at the moment of conversion: before any training the gated model keeps the checkpoint's accuracy (0.460 against 0.461), while overwrite drops to 0.428. During training the second gate opened slightly, from 0.50 to 0.57. A toy says nothing about GLM-5.4, but it shows how easily "the looped model improved" can come from the extra training rather than from the loop.
- **Other groups:** the course's research log (WAIT) records LoopTitan, which with matched controls attributes most looped-MoE gains to the network's shape and to a learning-rate effect, and other groups pointing the other way. There is no independent evaluation of GLM-5.4's loop yet.

## Lab

> [!NOTE]
> The convert run is an experiment. Its contract: question "does the loop beat the same compute spent on the plain model?"; arms plain, gated, overwrite; paired over seeds from one checkpoint; metric mean accuracy over the 12 positions; report the paired differences with 95% intervals.

**Folder:** [`labs/module-23/lesson-02/`](../../labs/module-23/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-23/lesson-02` passes and your report states the paired differences with their intervals.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU, with `--seeds 8` |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s; `--seeds 4` about 2.5 min, `--seeds 8` 3 to 5 min (16 threads) | the steps below |

1. **Implement** the five TODOs in `lab.py`.
2. **Test:** `pytest labs/module-23/lesson-02`.
3. **Run:** `python labs/module-23/lesson-02/convert.py --seeds 8`.
4. **Report** in five sentences: the two paired differences with intervals, what the accuracy right after conversion shows, how the loop state's norm and $\beta$ moved during training, and what you would change before trusting a "looped is better" result at larger scale.

<details>
<summary>Hint for TODO 1</summary>

Read the gate **before** the pass, from the same $x$ the core receives. With `overwrite=True` use $\beta = 1$ and do not call the gates at all.

</details>

<details>
<summary>Hint for TODO 4</summary>

The first three layers own their indexers. After that, layers 6, 10, 14, … own one. Any other layer uses the most recent owner before it, so layers 3, 4 and 5 use layer 2.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-02/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-02`.

</details>

## Common mistakes

- **Comparing the looped model with the checkpoint it started from.** Any extra training improves a model. Compare with the same compute spent without the loop.
- **Giving both arms the same number of steps.** A looped step costs more; the plain arm gets $106/78$ times as many.
- **Calling the DSA conversion lossless from the report's words.** Its own tables show small gains and losses by task, and its RULER table is from a smaller model.
- **Training the indexer during RL.** GLM freezes it by default there; only the conversion stages train it.

## References

- GLM-5 Team, *GLM-5*, 2026, sections 2.1–2.3 and appendix A. https://arxiv.org/abs/2602.15763
- Z.ai, *GLM-5.2* blog, 2026. https://huggingface.co/blog/zai-org/glm-52-blog
- Bai et al., *IndexCache*, 2026. https://arxiv.org/abs/2603.12201
- Z.ai, *GLM-5.4* announcement, developer docs (checked 2026-12-25). https://docs.z.ai/guides/llm/GLM-5.4

## Next

[23.3 · GLM-5.4: post-training](lesson-03.md)
