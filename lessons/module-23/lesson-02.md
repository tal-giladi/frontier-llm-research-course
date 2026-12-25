---
id: "23.2"
module: 23
minutes: 60
practice_minutes: 60
prerequisites: ["23.1", "05.2", "07.1", "10.5"]
objectives:
  - State what is published about the GLM-5 base run, its sparse-attention conversion and the GLM-5.4 loop conversion, and what is not.
  - Write a full-size build plan from tokenizer to looped model, with every published setting and a labelled default for every missing one.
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
  - title: "GLM-4.5 technical report (section 2.4: inherited hyperparameters)"
    url: https://arxiv.org/abs/2508.06471
  - title: "DeepSeek-V3.2 report (section 2.1: indexer training)"
    url: https://arxiv.org/abs/2512.02556
last_verified: "2026-12-25"
---

# 23.2 · GLM-5.4: from base model to looped model

GLM-5.4 was not trained from scratch. Its weights went through four stages: GLM-5's dense-attention pre-training and mid-training, a short conversion to sparse attention, GLM-5.2's longer-context training with shared indexers, and finally a continued-training run that turned 28 layers into a loop. This lesson turns everything Z.ai and its predecessors published into a stage-by-stage plan for building such a model at full size, marks every setting that was never published with a default you can defend, and then tests the last stage with a fair baseline.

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

### The full build plan at real size

This is the plan a team would follow to produce a GLM-5.4-class model from an empty cluster. Each value is labelled: **[5]** GLM-5 report, **[4.5]** GLM-4.5 report (GLM-5 states that its other hyperparameters "are the same as those of GLM-4.5"), **[5.2]** GLM-5.2 blog, **[5.4]** GLM-5.4 announcement or config, **[DS]** DeepSeek-V3.2's published recipe for the same sparse attention, **[C]** the course's default where nothing is published. Change a [C] value freely; change a published one only with a reason.

| Stage | Tokens | Context | Learning rate | What trains |
|---|---|---|---|---|
| 0. Tokenizer | — | — | — | 154,880-entry vocabulary [5] |
| 1. Pre-training | about 27T [5] | 4,096 [4.5] | 0 → 2e-4 warm-up, cosine to 4e-5 [5] | everything, dense MLA |
| 2a. Mid-training | 1T [5] | 32K [5] | linear 4e-5 → 1e-5 across all of stage 2 [5] | everything |
| 2b. Mid-training | 500B [5] | 128K [5] | (continues) | everything |
| 2c. Mid-training | 50B [5] | 200K [5] | (continues) | everything |
| 3a. Sparse warm-up | 1,000 × 14 × 202,752 = 2.84B [5] | 202,752 [5] | 5e-3 → 2e-4 [5] | indexers only [DS; 5 for its ablation] |
| 3b. Sparse adaptation | 20B [5] | mid-training mix [5] | constant 1e-5 [5] | everything |
| 4. Context to 1M | not published [5.2] | 200K → 1M [5.2] | [C] 1e-5 constant | everything |
| 5. Loop conversion | not published [5.4]; [C] about 2T | [C] the stage-2 mix, long documents included | [C] 1e-5 constant after a short re-warm-up | everything, gates new |

**Stage 0: tokenizer.** The construction is not published. GLM-4.5 had 151,552 entries and GLM-5 has 154,880 [5]. [C] For any build meant to run against GLM tooling, reuse the released tokenizer and chat template; train a new one only if your data's languages differ, and then measure bytes per token on every language before stage 1.

**Stage 1: pre-training.**

- *Optimizer:* Muon on every matrix except the word embedding, biases and RMSNorm weights [4.5], with 5 Newton–Schulz steps, momentum 0.95, update RMS scaled to 0.2 and weight decay 0.1 [4.5]; Muon Split on the per-head up-projections $W^{UQ}, W^{UK}, W^{UV}$, each head orthogonalised separately [5]. GLM-5 reports that with Muon Split the attention logits stay stable "without any clipping strategy" [5]. [C] AdamW for the excluded parameters with β = (0.9, 0.95), ε = 1e-8 and no weight decay on norms and biases. No dropout [4.5].
- *Batch:* grows from 16M to 64M tokens over the first 500B tokens, then constant [4.5].
- *Schedule:* cosine (chosen over WSD) [4.5]; warm-up length not published, [C] 2,000 steps.
- *Experts:* aux-loss-free balancing, bias speed 0.001 for the first 15T tokens and 0 afterwards [4.5]; a sequence-level balance loss of weight 0.0001 [4.5].
- *MTP:* 3 MTP layers with shared parameters during training [5]; loss weight 0.3 for the first 15T tokens, then 0.1 [4.5].
- *Data:* web with an embedding-based quality classifier and a world-knowledge classifier, code with 28% more unique deduplicated tokens and per-language classifiers for low-resource languages, math and science from web, books and papers with LLM-scored educational filtering and synthetic text removed [5]. GLM-4.5 ran two data phases, general web first and then up-sampled code, math and science [4.5]. Mixture ratios are not published; set them with micro-anneals (lesson [10.4](../module-10/lesson-04.md)).
- *Systems:* pipeline ZeRO-2 gradient sharding (each stage keeps 1/dp of the gradients), Muon that all-gathers only the shards it owns, activation offload per layer, a sequence-chunked output projection, and the MTP output layer co-located with the main head on the last pipeline stage [5]. Tensor, pipeline, expert and context parallel sizes are not published; [C] start from lesson [09.1](../module-09/lesson-01.md)'s layout search with expert parallelism across nodes and pipeline parallelism over the 78 layers.
- *Precision:* not published for GLM-5 training. [C] BF16 with FP32 master weights; FP8 matmuls only after a passing run of lesson [08.2](../module-08/lesson-02.md)'s checks.

**Stage 2: mid-training.** Three context stages, best-fit packing (GLM-4.5 packed only from mid-training on [4.5]), and up-sampled long documents and synthetic agent trajectories [5]. Data: repository-level code, about 10M issue–PR pairs (160B unique tokens), natural long documents and synthetic long-context packing in the style of NExtLong and EntropyLong [5]. RoPE: GLM-4.5 raised the base from 10,000 to 1,000,000 at the 32K stage [4.5]; GLM-5.4's config ends at 8,000,000, and when it was raised is not published ([C] raise it at each context stage, lesson [04.3](../module-04/lesson-03.md)).

**Stage 3: sparse attention.** GLM-5 converts after mid-training [5]. The warm-up loss is not stated by GLM-5; [DS] train each indexer to match the main attention summed over heads and normalised over positions,

$$\mathcal{L}^I = \sum_t \operatorname{KL}\!\big(p_{t,:}\ \big\|\ \operatorname{softmax}(I_{t,:})\big),$$

with every other parameter frozen. In the adaptation stage, [DS] the loss is taken over the selected 2,048 positions only, the indexer's input is detached so that the language-model loss never trains the indexer and the indexer loss never trains the model, and the indexer can run in FP8. With IndexShare, [IndexCache] each indexer that is kept is trained against the **average** attention of all the layers that use its selection.

*Order of IndexShare.* GLM-5.2 trained IndexShare "from mid-training with 128K sequence length" [5.2]. [C] For a new build, convert to sparse attention at the start of stage 2b instead of after 2c, with IndexShare from the start (owners 0, 1, 2 and every fourth layer from 6, as in the config). That gives the 128K and 200K stages the cheaper attention and trains the shared selection on all long-context data.

**Stage 4: context to 1M.** GLM-5.2 extended from 200K to 1M tokens [5.2] and its MTP to 7 shared-parameter draft steps with the indexer on the first step, KV sharing, rejection sampling and an end-to-end total-variation loss, which raised the coding acceptance length from 4.56 to 5.47 [5.2]. GLM-5.4's config keeps one MTP layer with index sharing [5.4]. The extension recipe is not published. [C] Two stages, 200K → 512K → 1M, each 20–50B tokens of the stage-2 mix with long documents up-sampled, RoPE base 8,000,000, context-parallel attention; gate each stage on RULER and MRCR at its new length and on the short-context suite (lesson [04.1](../module-04/lesson-01.md)).

**Stage 5: the loop.** Published: continued training of a pre-trained base, about 10% more total training compute at 30B, checked at 1B, 4B, 30B and 750B [5.4]. The course's defaults for the rest:

- *Start point:* the final 1M-context base.
- *Gates:* $w = 0$, $b = 0$, so $\beta = 0.5$ at the start. The released biases (−0.033 and −0.015) are consistent with such a start.
- *Budget:* if 10% of the base run's $6.8 \times 10^{24}$ FLOPs holds at 750B, then at $6 \times 55.5\text{B}$ FLOPs per looped token that is about 2T tokens. [C] Plan 1–2T and stop on the curve, not on the budget.
- *Data and schedule:* the stage-2 mix including long documents, constant learning rate 1e-5 after a 1,000-step re-warm-up from 0 (the optimizer state of the new gates starts empty).
- *Validate small first:* repeat the conversion at two smaller sizes, each against an **equal-compute unlooped control** (above), before committing the 750B run.
- *Systems:* each micro-batch visits layers 26–53 twice. With pipeline parallelism, run pass 2 as a second virtual stage on the same GPUs (as in interleaved schedules, lesson [09.2](../module-09/lesson-02.md)), or the pipeline stalls. The attention kernel must implement the two-bank softmax and the 128-token window cache, and the backward pass must send gradients through both passes into the same weights.
- *Monitor:* the distribution of $\beta$ per pass and per token type, the hidden-state norm after each pass, the loss gap to the unlooped twin at equal compute, and output length on reasoning prompts after a quick SFT probe (the "marathon thinking" Z.ai reports).

### Checks between stages

Do not start a stage until the previous checkpoint passes. [C] A minimal set:

| After | Check | Stop if |
|---|---|---|
| 1 | loss against your scaling-law prediction (lesson [11.3](../module-11/lesson-03.md)); expert load spread; MTP acceptance | the loss is above the predicted band, or an expert stays dead |
| 2 | short-context suite unchanged; needle and MRCR at each new length | short-context scores fall beyond the noise floor |
| 3 | dense against sparse model on 128K retrieval and QA; indexer recall of the dense top-2,048 | the sparse model loses more than the noise floor |
| 4 | RULER and MRCR up to 1M; short-context suite | short-context regression |
| 5 | looped model against the equal-compute unlooped twin, paired, with intervals | the interval includes zero or favours the twin |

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

Compute per stage at $6 \times$ active parameters per token (attention FLOPs left out):

| Stage | Tokens | Parameters applied per token | FLOPs | Share of the base run |
|---|---|---|---|---|
| Pre-training | 27T | 40B | $6.5 \times 10^{24}$ | 95% |
| Mid-training | 1.55T | 40B | $3.7 \times 10^{23}$ | 5% |
| Sparse conversion | 22.8B | 40B | $5.5 \times 10^{21}$ | 0.1% |
| Loop conversion (course estimate) | about 2T | 55.5B | $6.7 \times 10^{23}$ | about 10% |

At long context the attention terms are no longer small. That is what the sparse stage buys: GLM-5.2 reports 2.9 times fewer FLOPs per token at 1M with IndexShare.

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
- GLM-4.5 Team, *GLM-4.5*, 2025, sections 2.3 and 2.4. https://arxiv.org/abs/2508.06471
- DeepSeek-AI, *DeepSeek-V3.2*, 2025, section 2.1. https://arxiv.org/abs/2512.02556

## Next

[23.3 · GLM-5.4: post-training](lesson-03.md)
