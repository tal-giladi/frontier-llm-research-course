---
id: "17.6"
module: 17
minutes: 40
practice_minutes: 60
prerequisites: ["17.4", "01.3", "01.4"]
objectives:
  - Derive what a rank-one directional edit W' = W − α û(ûᵀW) does to every column of a matrix that writes into the residual stream, for α = 1, 2 and 6, on all columns or on a chosen subset.
  - Find a behaviour direction by difference of means on matched contrastive continuations and choose the columns that write it with a writer score.
  - Test a weight edit with a teacher-forced dose response on held-out text, a norm-matched random-direction control, layer isolation and an off-target check, and report it with 95% intervals.
  - State what the MIT weight-space-programming result shows and does not show, which baselines it lacks, and how it relates to refusal-direction orthogonalisation, ROME/MEMIT and task arithmetic.
volatility: concept
sources:
  - title: "Takehi, Teoh, Zhang, Khattab (MIT CSAIL) — Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights (blog, 2026-11-02), Experiment 8"
    url: https://rikiyat.github.io/blog/weight-space-programming/
  - title: "Experiment logs, code and edit files (exp8_math; commit 4d09ba6, 2026-10-29; logs CC BY 4.0, scripts MIT)"
    url: https://github.com/RikiyaT/lm_understand-logs
  - title: "The edited model, RikiyaT/Qwen3.5-0.8B-weight-space-programming (Apache-2.0)"
    url: https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming
  - title: "Replicating Astra's Weight Edit in Qwen3.5-0.8B (unreviewed author draft on aiXiv, November 2026)"
    url: https://aixiv-us.oss-us-west-1.aliyuncs.com/aixiv/prod/35771bb1-1fe5-428d-ab9d-1668fd5c106e_wsp_loopfix_author_draft.pdf
  - title: "Arditi et al. — Refusal in Language Models Is Mediated by a Single Direction (2024): sections 2.3, 4.1, appendix E"
    url: https://arxiv.org/abs/2406.11717
  - title: "Meng et al. — Locating and Editing Factual Associations in GPT (ROME, NeurIPS 2022)"
    url: https://arxiv.org/abs/2202.05262
  - title: "Meng et al. — Mass-Editing Memory in a Transformer (MEMIT)"
    url: https://arxiv.org/abs/2210.07229
  - title: "Ilharco et al. — Editing Models with Task Arithmetic (ICLR 2023)"
    url: https://arxiv.org/abs/2212.04089
  - title: "Qwen3.5-0.8B model card (thinking-loop warning, sampling settings)"
    url: https://huggingface.co/Qwen/Qwen3.5-0.8B
  - title: "Hu, Tang, Li et al. — Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations (arXiv preprint, 2026-11-06)"
    url: https://arxiv.org/abs/2611.09382
  - title: "Cochran — How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B (arXiv preprint, 2026-12-03)"
    url: https://arxiv.org/abs/2612.05890
last_verified: "2026-12-06"
---

# 17.6 · Editing weights directly

Lesson 17.4 added a direction to the residual stream while the model runs. This lesson makes the change permanent: edit the matrices that write into the stream so they stop writing a direction, or write it backwards. The occasion is a November 2026 result from MIT in which an LLM, given code, weights and fifty forward passes but no gradients, edited 131,072 weights of Qwen3.5-0.8B and took its MATH-500 score from 7.9% to 48.1%. You learn the linear algebra of the edit, how to find the direction and the columns, and — in the voice of Module 1 — how to tell whether an edit helped and what it helped with. The lab builds the same kind of edit on Qwen3-0.6B for a looping-versus-productive direction and tests it with the controls the published run had and the ones it did not.

> [!NOTE]
> The best-known use of weight orthogonalisation removes a model's refusal direction. The course describes that work from the paper only. Its lab edits a harmless direction — looping arithmetic reasoning versus productive reasoning — and no step extracts, removes or reverses a refusal or safety direction.

## Why this matters at a frontier lab

A weight edit ships. A steering hook lives in the serving stack and can be switched off; an edited checkpoint is the model, for every user and every prompt, including the ones nobody tested. That raises the bar on evidence: the edit must do what it claims on held-out inputs, it must do it because of the direction and not because any perturbation of those neurons would, and its regressions must be counted, not averaged away. The MIT result adds a second question that labs now face: when an LLM agent proposes a change to a model, how do you check the change — and the agent's own report of it — before you believe it? Both come down to the experiment discipline of Module 1 applied to a new kind of intervention.

## The idea

### The residual stream is written by columns

In a transformer layer the MLP's output is $W_{\text{down}}\, a$, where $a \in \mathbb{R}^K$ are the neuron activations and $W_{\text{down}} \in \mathbb{R}^{C \times K}$ (for Qwen3.5-0.8B, $C = 1{,}024$ and $K = 3{,}584$; for Qwen3-0.6B, $1{,}024$ and $3{,}072$). Written out,

$$W_{\text{down}}\, a = \sum_{j=1}^{K} a_j\, W_{\text{down}}[:, j],$$

so column $j$ is a fixed **write vector**: whatever the token, neuron $j$ adds a multiple of that column to the stream. The same holds for attention's $W_O$ (one block of columns per head) and for the embedding rows. Changing a column changes what that neuron writes, at every position of every prompt.

### Removing a direction: projection as a rank-one update

For a unit vector $\hat u \in \mathbb{R}^C$, the projector $\hat u \hat u^\top$ extracts the component along $\hat u$. The edit

$$W' = W - \alpha\, \hat u\,(\hat u^\top W) = (I - \alpha\, \hat u \hat u^\top)\, W$$

leaves every column's component orthogonal to $\hat u$ unchanged and multiplies its component along $\hat u$ by $1 - \alpha$:

| α | Component along $\hat u$ | Name |
|---|---|---|
| 1 | 0 | removal: **weight orthogonalisation** (the matrix can no longer write along $\hat u$) |
| 2 | −1 × | reflection |
| 6 | −5 × | reversal and amplification (the published Qwen3.5-0.8B edit) |

The change $\Delta W = -\alpha\, \hat u (\hat u^\top W)$ is an outer product, so it has rank one and Frobenius norm $|\alpha|\, \lVert \hat u^\top W \rVert$. With α = 1, the edited matrix's output satisfies $\hat u^\top W' a = 0$ for every input $a$: the weight edit is exactly **directional ablation** of that one component's output, $x' = x - \hat u \hat u^\top x$, applied at every token for free.

**Column-sparse version.** Restricting the edit to a set of columns $J$,

$$W'[:, J] = W[:, J] - \alpha\, \hat u\,\big(\hat u^\top W[:, J]\big), \qquad W'[:, j] = W[:, j] \text{ for } j \notin J,$$

changes $C \cdot |J|$ weights (64 columns × 1,024 rows = 65,536 per layer in the published edit) and leaves every other neuron's write vector bit-for-bit as it was.

**What one edited matrix does not do.** Arditi et al. (2024) orthogonalise *every* matrix that writes into the residual stream — embeddings, every attention output, every MLP output — and prove the result equals ablating the direction from the stream at every layer and position (section 4.1, appendix E). Editing two `down_proj` matrices only stops *those two* from writing along $\hat u$; attention heads, other MLPs and the embeddings can still put $\hat u$ into the stream. A partial edit is a narrower, cheaper intervention, and its effect has to be measured, not inferred from the full-orthogonalisation proof.

### Finding the direction: difference of means on matched continuations

The direction comes from contrastive activations, as in lesson 17.4. Take pairs of texts with the same prompt and reasoning prefix, one continued productively and one looping, and read the residual stream after layer $L$ averaged over the continuation tokens:

$$u_L = \frac{1}{N}\sum_{i=1}^{N}\Big(\bar h_L(\text{loop}_i) - \bar h_L(\text{productive}_i)\Big), \qquad \hat u_L = u_L / \lVert u_L \rVert.$$

This is the published edit's method too: the logs' code (`runs/p50c/tool_calls.jsonl`, the kernel's `mlp_direction_edit`) takes the residual stream after the edited layer, averages it over the last 36 tokens of four matched productive/repetitive pairs, subtracts productive from repetitive and normalises. Four pairs is a very small contrast set; the lab uses 24.

**Choosing columns: the writer score.** Neuron $j$ contributes to the difference along $\hat u$ by

$$s_j = \big(\hat u^\top W[:, j]\big)\cdot\big(\bar a_j(\text{loop}) - \bar a_j(\text{productive})\big),$$

how much its column points along $\hat u$ times how much more it fires on looping text. The published edit kept the 64 columns per layer with the largest $s_j$ (the logs' "top64"). $\sum_j s_j = \hat u^\top W\,\Delta \bar a$ is the MLP's whole contribution along $\hat u$, which also ranks layers.

### Testing an edit

Accuracy on a benchmark is the end point, but it is expensive, noisy and confounded with everything else the edit does. Five cheaper, sharper tests come first:

1. **Teacher-forced dose response.** Score fixed held-out texts, not generations: the mean log-probability per token of looping continuations and of productive continuations, before and after the edit, at several α. A specific edit lowers the first and leaves the second; **selectivity** = change on looping − change on productive.
2. **Matched random control.** Edit the same columns along random unit directions orthogonal to $\hat u$, with α chosen so $\lVert \Delta W \rVert_F$ is the same. If they move looping text as much, the direction is not what matters — the perturbation is.
3. **Layer isolation.** Each edited layer alone. If one layer carries the effect, the other is cost without benefit.
4. **Held-out generation, paired.** Generate with original and edited weights on the same new problems with the same sampling; report the paired difference with its standard error, and the counts of **rescues** (wrong → right) and **regressions** (right → wrong). An average hides a model that fixes 60 answers and breaks 40.
5. **Off-target.** KL from the original model and loss change on ordinary text; benchmarks outside the target area.

And one more that the published run did not do: compare with **the cheapest other fix for the same failure** (decoding changes, a larger token budget, fine-tuning), on the same problems.

### The MIT result

Takehi, Teoh, Zhang and Khattab (MIT CSAIL, blog post of 2 November 2026; no paper) gave GPT-6 Astra, through the Codex CLI at maximum reasoning effort, a persistent Python kernel over Qwen3.5-0.8B's weights (CPU only, no internet, at most 300 code runs), practice problems (7,469 GSM8K train, 7,275 MATH train, 714 AIME answers) and a forward-pass tool with a budget of 10, 25 or 50 passes. One pass is a generation of up to 512 practice answers (or 256 each from original and edited weights) or a teacher-forced read of up to 1,024 texts returning log-probs, hidden states, MLP activations or attention. Forbidden: gradients or any training, running the model in the kernel, the internet; the `save_edit` tool refused edits to the final norm, the embeddings/output layer, and whole-tensor rescaling (logs, `exp8_math/README.md`).

- **Diagnosis.** The first pass: 85 of 96 practice answers ran to the 32,768-token limit, and none of the 11 that finished was wrong (`runs/p50c/requests/fwd_1.done.json`). The Qwen3.5-0.8B model card itself warns the model is "more prone to entering thinking loops" than its larger siblings.
- **The 50-pass edit (run p50c, 158 turns, 80 code runs, 20.3 hours).** $W' = W_0 - 6\,\hat u\,(\hat u^\top W_0)$ on the 64 top-writer columns of `mlp.down_proj` in layers 15 and 19 — 131,072 weights, 0.016% of the model, a relative change of 10.6% and 8.1% of the two matrices (`work_notes/final_report.md`, `edit/manifest.json`). It is a reversal and amplification, not a removal: the edited columns now write *against* the loop direction at five times their old strength. The course rebuilt both tensors from the base checkpoint with the logs' `apply_edit.py` (hashes match) and fitted them: each change is rank one to 0.23% and 0.29% (bf16 rounding), α fits to 6.000 in both layers, and the two layers' directions have cosine 0.849 — the same numbers as the independent replication below.
- **Its own controls, on practice data.** Teacher-forced dose response on matched repetitive vs productive branches: α = 1, 2, 4 (all columns) changed repetitive log-prob by −0.024, −0.049, −0.104 nats/token and productive by +0.002, +0.003, +0.005; the final top-64, α = 6 edit −0.103 vs −0.009. A random direction orthogonal to $\hat u$, norm-matched, moved them by +0.010 and +0.004, and in generation gained +1.56 points (SE 3.52) on 128 answers. Layer 15 alone at α = 4: −0.081; layer 19 alone: −0.034. Strength in generation (paired, 128-problem practice sets): α = 1, 2, 3 gave +24.2, +34.8, +39.8 points (the α = 3 run reused the α = 2 set). Final confirmation on 1,152 practice problems never used for selection: 10.6% → 60.4%, +49.8 points (SE 1.5), 579 rescues and 5 regressions; 576 of the rescues had been truncated before (`work_notes/experiment_history.md`, `final_report.md`).
- **Held-out benchmarks (never shown to the editor; thinking on, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, cap 32,768).**

| Benchmark (samples per problem) | Unedited | 10 passes | 25 passes | 50 passes |
|---|---|---|---|---|
| MATH-500 (4) | 7.9 | 12.3 | 14.1 | 48.1 |
| GSM8K test (2) | 13.8 | 25.7 | 25.1 | 67.1 |
| AMC23 (16) | 0.5 | 1.1 | 1.1 | 23.4 |
| Minerva Math (4) | 1.5 | 3.9 | 3.5 | 25.4 |
| OlympiadBench (4) | 1.3 | 2.4 | 3.9 | 21.8 |
| MMLU-Pro, fixed 1,000 (1) | 40.3 | 40.0 | 44.7 | 45.5 |
| GPQA Diamond (4) | 22.7 | 29.4 | 30.1 | 36.6 |
| IFEval strict prompt-level (2) | 21.0 | 49.0 | 39.9 | 62.3 |
| MATH-500 answers cut at the cap | 93.0% | 87.2% | 86.4% | 33.1% |

  Source: `eval/*/merged.json`. The post's figure shows 24.5 for unedited GPQA Diamond, an interim value at 149 of 198 questions; the finished number is 22.7 (logs README). The 10-pass run's edit was different (all columns of 30 attention and MLP output matrices in layers 8–22, $W - 1.5\,\hat u(\hat u^\top W)$), and the 25-pass run zeroed one attention head (layer 15, head 7); both left 86–87% of answers truncated.
- **A model that does not loop.** On Gemma 3 270M, which hits its token limit on only 8.5% of MATH-500 answers, no run moved MATH-500 by more than about a point (6.8 → 7.0, 7.6, 7.7, 7.0 at 5–50 passes). The authors' reading: an edit can remove an obstacle that hid an ability, not add one.

### What it does and does not show

It shows that an LLM agent, without gradients, found a 131,072-weight edit that turns a model which almost never finishes its reasoning into one that usually does, and that the gain transfers to held-out benchmarks, including non-math ones (IFEval, GPQA) where unfinished thinking was also the failure. The agent ran sensible controls of its own and froze the edit before a large fresh confirmation.

It does not show:

- **That the edit adds mathematical ability.** 576 of 579 practice rescues were answers that used to hit the limit; MMLU-Pro, where only 29% of answers were cut, moved 5 points, not 40. The Gemma null is consistent with "remove an obstacle".
- **That editing beats other fixes.** The only baseline is the unedited model under one decoding setup. Not tested: decoding changes, a larger budget (the model card recommends up to 81,920 tokens for hard math, and temperature 1.0 for thinking text tasks; the evaluation used 0.6 and 32,768), non-thinking mode, fine-tuning or LoRA on finished traces. An unreviewed replication (below) found a repetition penalty of 1.1 recovers about half the gain and a loop-break-and-close procedure about two-thirds — the edit still came out 17 points ahead on its sample, but the comparison is what makes that number meaningful.
- **That the agent's search is what made it work.** The same replication reproduced 93% of the gain with a plain difference-of-means script — once it was handed the edit's layers, α = 6 and 64 columns. With α = 1 the script gained 7 points, with automatically chosen layers 30. The hard part is the choices, and nobody has yet compared an LLM editor with a scripted search under the same budget.
- **Robustness of the search.** One run per budget; the 10- and 25-pass runs found different, much weaker edits. Results at 50 passes rest on one trajectory.
- **"Natively".** The editor read weights through Python and measured behaviour through forward passes; it did not read raw weights in its context.

**Independent replication (unreviewed draft, aiXiv, November 2026; authors not named in the PDF).** On 64 practice problems × 4 samples (vLLM 0.33.0, the original sampling): unedited 10.2%, released edit 64.8% (+54.7 ± 4.8, 140 rescues, 0 regressions, truncation 90.2% → 15.2%); one random direction at α = 6 on the same columns, norm-matched: −0.4 ± 2.1; script with Astra's layers 15 + 19 at α = 1, 3, 6: +7.0, +44.5, +50.8; presence penalty 2.0: +7.4; repetition penalty 1.1: +29.7; loop-break: +37.5. Screening six other small reasoning models (Qwen3-0.6B, Qwen3-1.7B, Qwen3.5-2B and three others) found 0–20% truncation, against 88.7% for Qwen3.5-0.8B. MATH-500 and GSM8K test were not yet run. The model's Hugging Face card reports a separate re-run of the edited model on full MATH-500: 51.0%, 31.6% truncated.

### Related edits

| Method | What changes | Direction or target from | Scope |
|---|---|---|---|
| Weight orthogonalisation (Arditi et al. 2024) | every residual-writing matrix, $W - \hat r \hat r^\top W$ | difference of means, refusal prompts; layer < 0.8 L, KL < 0.1 on harmless prompts | removes one behaviour direction everywhere; 13 chat models up to 72B; MMLU, ARC, GSM8K mostly within 99% intervals, TruthfulQA drops |
| ROME (Meng et al. 2022) | one mid-layer MLP output matrix, rank-one update | causal tracing over the subject tokens; a key–value solve | one fact |
| MEMIT (Meng et al. 2022) | several MLP layers | the same, spread over layers | thousands of facts (GPT-J, GPT-NeoX) |
| Task arithmetic (Ilharco et al. 2023) | all weights, $\theta + \lambda\tau$ with $\tau = \theta_{\text{ft}} - \theta_{\text{pre}}$ | a fine-tune | a whole task; negation forgets it |
| Weight-space programming (2026) | whatever the agent chooses (here, 128 columns, rank one per layer) | the agent's own measurements | a behaviour found by search on practice data |

The published Qwen edit is closest to Arditi et al.'s orthogonalisation in mechanism (one direction, the residual stream's write matrices) and to ROME in footprint (two MLP output matrices, rank one each). What is new is who chose it and how: an LLM searching with a forward-pass budget instead of a fixed recipe — which also makes it the least reproducible of the five.

## Worked example

**α on one column.** A column $w = (3, 4)$ and $\hat u = (0, 1)$: $\hat u^\top w = 4$. With α = 1, $w' = (3, 4) - 1 \cdot (0, 1) \cdot 4 = (3, 0)$; α = 2 gives $(3, -4)$; α = 6 gives $(3, 4 - 24) = (3, -20)$, i.e. −5 times the old component.

**Change norm and the matched control.** For 64 columns with $\lVert \hat u^\top W_J \rVert = 0.5$, the edit at α = 6 has $\lVert \Delta W \rVert_F = 3.0$. A random orthogonal direction $\hat r$ with $\lVert \hat r^\top W_J \rVert = 0.1$ needs $\alpha_r = 3.0 / 0.1 = 30$ to match. Matching α instead of the norm would give the control a change five times smaller and make any edit look specific.

**Counting the published edit.** 2 layers × 64 columns × 1,024 rows = 131,072 weights; the model has about 0.8 billion, so 0.016%. In bf16, 130,188 of them actually changed bits (the rest round back to the same value).

**Rescues, regressions, and the standard error.** 1,152 paired problems, 579 rescues, 5 regressions: the gain is (579 − 5) / 1,152 = 49.8 points. Each problem's difference is +1, −1 or 0, so the variance is $(579 + 5)/1{,}152 - 0.498^2 = 0.259$ and the standard error $\sqrt{0.259/1{,}151} = 0.015$: 1.5 points, as reported.

**What the cap measures.** The unedited model's MATH-500 answers averaged 30,868 tokens with a 32,768 cap; the edited model's correct practice answers had a median of 9,172. Evaluating both with an 8,192-token cap cuts off most of the edited model's correct answers too. A short-cap number measures "finishes within the cap", and it is not comparable to the published 48.1%.

## Shapes and cost

| Tensor | Shape | dtype | Device |
|---|---|---|---|
| Qwen3-0.6B `mlp.down_proj.weight`, one layer | (1,024, 3,072) | float32 (edit computed in float64) | CPU |
| direction $\hat u_L$ | (1,024,) | float64 | CPU |
| writer scores, one layer | (3,072,) | float64 | CPU |
| matched pair, tokenised | prompt + prefix 93–101 tokens, branch 53–62 tokens (both branches of a pair cut to the same length) | int64 | CPU |
| residual means for extraction | 28 layers × (24, 1,024) per branch type | float32 | CPU |
| published edit, one layer (Qwen3.5-0.8B) | (1,024, 3,584), 64 columns changed | bf16 | any |

**Cost of the edit itself:** nothing to speak of — $\hat u^\top W_J$ is 1,024 × 64 multiply-adds per layer. **Cost of finding and testing it** is all forward passes. In the lab, every condition scores 24 held-out pairs × 2 texts of about 155 tokens on Qwen3-0.6B (0.44B non-embedding parameters): $48 \cdot 155 \cdot 2 \cdot 4.4\times10^8 \approx 6.5\times10^{12}$ FLOPs, plus the output layer at the branch positions only — about 45 seconds per condition on the course laptop. The whole script took 29 minutes, more than half of it the 19 random directions. The published 50-pass run could request up to 512 answers of up to 32,768 tokens per pass — on the order of $10^7$ generated tokens per pass — plus 20.3 hours of a frontier model's time; the replication's four smaller editor runs stopped at a spending limit after 18–23 passes.

## Build it

```python
from frontierlab.interp import hf, weightedit as WE

model, tok = hf.load("qwen3-0.6b")
ext = WE.encode_pairs(tok, WE.make_pairs("extract"))                 # matched looping / productive branches
rr, ra = WE.branch_means(model, ext, "repetitive", range(28))        # residual and MLP activations, branch tokens
pr, pa = WE.branch_means(model, ext, "productive", range(28))
u = WE.direction(rr[19], pr[19])                                     # unit difference of means
W = WE.down_proj(model, 19).weight.data
cols = WE.top_columns(WE.writer_scores(W, u, ra[19].mean(0) - pa[19].mean(0)), 64)
new = {19: WE.ablate_columns(W, u, cols, alpha=6.0)}
held = WE.encode_pairs(tok, WE.make_pairs("heldout"))
base = {k: WE.branch_logprob(model, held, k) for k in ("repetitive", "productive")}
WE.selectivity(model, held, base, new)                               # changes with 95% intervals; weights restored after
```

`frontierlab/interp/weightedit.py`. Correctness checks (`pytest labs/common/tests/test_interp.py -k "orthogonalisation or column_edit or repetition_pairs"`): orthogonalising `down_proj` gives exactly the projected MLP output at every token, and the original tensor is restored after the `edited` context; a column edit at α = 6 multiplies the component along $\hat u$ by −5 and leaves other columns bit-for-bit unchanged; random directions are unit length and orthogonal to $\hat u$, and the matched α equalises $\lVert \Delta W \rVert_F$; the splits are disjoint and fixed; left-padded batched log-probs match single runs.

## What the evidence says

- **Weight orthogonalisation of one direction: ESTABLISHED as a technique.** Arditi et al. (2024) removed a difference-of-means refusal direction from every residual-writing matrix of 13 open chat models up to 72B; ablation and orthogonalisation are provably equivalent; MMLU, ARC and GSM8K stayed mostly within 99% intervals while TruthfulQA dropped (PUBLICLY DOCUMENTED). Rank-one MLP edits for facts (ROME, MEMIT) are likewise established, for a different target.
- **Weight edits found by an LLM agent: PROMISING, one lab, one target model.** The MIT post's held-out gains are large and come with logs detailed enough to rebuild the edit bit for bit (done for this lesson: hashes, α = 6.000, rank one, cosine 0.849). One run per budget; only the 50-pass run worked; the only baseline is the unedited model. The unreviewed replication reproduces the released edit's practice-set gain (+54.7 ± 4.8 points, 0 regressions), finds a plain difference-of-means script recovers 93% of it once given the edit's layers, α and column count, and finds decoding changes recover 14–69% of it. Neither the post nor the replication has a fine-tuning baseline or a matched comparison of LLM and scripted search.
- **Update (2026-11-30): a second group's editing runs.** Hu, Tang, Li et al. (arXiv 2611.09382, 6 November 2026; preprint) ran 16 LLM editing trajectories on Qwen3.5-0.8B and Qwen3.5-9B across seven benchmarks and report gains of up to 29.45 points on MATH-500 (one from changing only 1,023 parameters), 36.72 on IFEval and 17.11 on SciBench; a math edit transferred to GPQA Diamond, IFEval and SciBench but not SciCode; and results varied widely across trajectories: 6 of the 16 kept the original weights because no candidate could be validated reliably. The abstract does not say how much of the gain is finished-versus-truncated answers or report decoding baselines, so it supports "edits found by search can transfer" and "the search is unreliable", not "editing adds ability" (PROMISING, abstract-level). The MIT post itself gained a "Response to Comments" section on 2026-11-12: the authors say weight-space programming "is not a method" but a capability, that their baselines test narrow claims rather than rank editing against other fixes, and that turning thinking off raises the base score by avoiding the loops rather than repairing the weights. No new numbers were added, so the missing decoding and fine-tuning baselines above are still missing.
- **Update (2026-12-06): the non-thinking baseline, run and preregistered.** Cochran (AI for Altruism; arXiv 2612.05890, 3 December 2026; a single-author preprint with a public preregistration) ran the "non-thinking mode" baseline listed as missing above. With the released edited checkpoint (revision `d1671a1`) and the base model (revision `2fc0636`), on MATH-500 with 4 samples per problem in vLLM, it first reproduces the thinking-on arms under the original settings (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, cap 32,768): unedited 7.8%, edited 51.2% (published 7.9% and 48.1%). It then adds thinking-off arms under the model card's non-thinking benchmark settings (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, cap 8,192): unedited 43.4%, edited 45.0%. Worked: the thinking-on gap is 51.2 − 7.8 = 43.4 points; switching thinking off without touching the weights recovers 43.4 − 7.8 = 35.6 of them, and 35.6 / 43.4 = 0.82 (bootstrap 95% interval 77–87%). The edit still wins in its best configuration: edited thinking-on minus unedited thinking-off is +7.85 points (paired; 90% CI 5.79 to 9.91, wholly above the preregistered 5-point margin), at 5.9 times the tokens per answer (21,671 against 3,702; the unedited thinking-on arm spends 30,908). With thinking off, the edit's own effect is +1.60 points (90% CI −0.27 to 3.47): equivalent to zero within the 5-point margin (TOST, α = 0.05). Reading: the MATH-500 benefit lives in the thinking-on configuration, where the edit repairs loops; most of the headline gain is available from an inference setting, and the remaining edge has to be weighed against about six times the tokens. The paper's own limits: the main comparison changes weights, mode, sampling settings and token cap at once, so it does not isolate the edit; MATH-500 only; one edit on one model; vLLM sampling is not bitwise deterministic and its software versions differ from the original; the loop check was added after the results were seen. It agrees with the MIT authors' qualitative response above. Still missing: a fine-tuning baseline and a token-matched comparison. One preregistered re-test, not yet reproduced (PROMISING as evidence); it sharpens this lesson's "what it does not show" rather than overturning the published numbers, which it reproduces.
- **What the edit is: a loop remover, MODEL-SPECIFIC.** The gain appears where the base model fails by not finishing (Qwen3.5-0.8B: 88–93% truncation) and not where it fails by reasoning (Gemma 3 270M; small reasoning models with 0% truncation have nothing to rescue).
- **Course measurement (free CPU, 2026-11-11; Qwen3-0.6B `c1899de`, float32, torch 2.14.1, transformers 5.18.0; 29 minutes; held-out family, 24 pairs, 95% bootstrap intervals; changes in log-prob per branch token).**
  - Baseline: on held-out pairs whose prefix has already repeated a step once, the model gives the next repetition −0.88 per token and the productive continuation −1.75 — even a model that does not loop in practice finds a second repetition easy once a first one is in its context.
  - Extraction chose layers 19 and 21 of 28 (the largest MLP contributions along $\hat u_L$ among layers 4–22; cosine between their directions 0.870); the top 64 of 3,072 columns carry 47% and 51% of the positive writer score. Selection chose α = 6 (selectivity −0.169 on the selection split, ordinary-text KL 0.022).
  - Held-out dose response, top-64 columns: α = −2, −1: selectivity +0.024 [+0.017, +0.031], +0.014 [+0.010, +0.017] (amplifying the direction makes repetition more likely); α = 1, 2, 4, 6: −0.016 [−0.020, −0.013], −0.034 [−0.041, −0.027], −0.077 [−0.090, −0.065], −0.135 [−0.154, −0.117]. At α = 6, repetitive −0.164 [−0.184, −0.146], productive −0.030 [−0.034, −0.025]: monotonic in α, the right sign on both sides, on problems and loop phrasings never used for extraction.
  - Orthogonalising *all* 3,072 columns at α = 1 (6.3M weights): repetitive −0.037, productive −0.027, selectivity −0.010 [−0.014, −0.005] — about twice the repetition suppression of the 64-column edit at α = 1 (−0.020) but seven times the damage to productive text (−0.027 against −0.004). Most of the matrix's writing along $\hat u$ is not about looping.
  - Random directions orthogonal to $\hat u$, same columns, matched $\lVert \Delta W \rVert_F$, α sign kept (19 draws): selectivity mean +0.005, most negative −0.031, against −0.135 for the edit: rank $p_{\text{random}}$ = 0.05, the smallest 19 draws can give.
  - Layer isolation at α = 6: layer 19 alone −0.144 [−0.160, −0.130] (repetitive −0.151, productive −0.007, *more* selective than both layers); layer 21 alone +0.026 [+0.020, +0.031] (no effect on repetition, a small cost on productive text). The selection rule's second layer adds only cost — the same pattern as the published run, whose layer 19 alone did less than half of what layer 15 alone did.
  - Off-target on ordinary text: KL 0.022 nats/token and loss +0.028 [+0.013, +0.043] at α = 6 (131,072 weights, 0.022% of the model, relative change 7.2% and 6.1% of the two matrices); KL 0.005 for whole-matrix orthogonalisation.
  - **The design the course threw away.** The first version of the pairs put the loop's opening phrase ("Wait, let me check that again.") at the branch point, so the repetitive branch began with new text and only then copied. The difference of means then pointed the other way in effect: removing it made *repetition more likely* (held-out α = 1: repetitive +0.032 [+0.027, +0.036]; α = 6: +0.106), with the same extraction rule and layers. In a model that rarely loops, a "repetitive minus productive" direction read at the start of a loop can carry the model's *brake* on repetition rather than the accelerator. Only the causal test tells you which; the sign of a difference of means does not.
  - What this supports: on Qwen3-0.6B, editing the 64 top-writer columns of layer 19's `down_proj` along a difference-of-means looping direction selectively lowers the probability of continuing a teacher-forced loop on held-out problems and phrasings, more than any of 19 norm-matched random edits, with a small ordinary-text cost; layer 21 should be dropped. It does **not** show anything about accuracy: Qwen3-0.6B does not loop when it generates, so there is nothing for this edit to rescue. That is the main-path question, on a model that does.

## Lab

**Folder:** [`labs/module-17/lesson-06/`](../../labs/module-17/) · **Time:** about 60 minutes (29 minutes unattended) · **Pass check:** `pytest labs/module-17/lesson-06` passes; `wedit_lab.py` prints all eight parts; your write-up gives the held-out selectivity at the chosen α with its interval, the random-control p-value, the per-layer result and the ordinary-text KL, and ends with the claim the evidence supports.

### Experiment contract

- **Question:** does removing or reversing a looping direction in two MLP `down_proj` matrices of Qwen3-0.6B make looping continuations less likely without making productive ones less likely, on problems and loop phrasings it was not extracted on, more than an equally large edit along a random direction? Decision informed: whether a direction-based weight edit is worth testing in generation on a model that actually loops (main path: the published Qwen3.5-0.8B edit and your own).
- **Hypothesis:** yes, with selectivity growing with α and random directions near zero. Status: reported by the published run's own teacher-forced controls on Qwen3.5-0.8B; not known for a model that does not loop.
- **Baseline:** the unedited model on the same pairs.
- **Changed variable:** the edit (direction, columns, α). **Controlled:** model and revision; the pairs and splits (fixed in `weightedit.make_pairs`); the layers and columns (chosen on the extraction split by a fixed rule); branch length (equal within a pair); the metric.
- **Comparison axis:** equal $\lVert \Delta W \rVert_F$ for the random control; the same pairs for every condition.
- **Budget:** free CPU, measured 29 minutes; main path under 1 GPU-hour (PROJECTED).
- **Metrics and decision rule:** change in mean log-prob per branch token (edited − base) for both branches and their difference (selectivity), each with a 95% bootstrap interval over 24 held-out pairs. Two layers (the largest MLP contributions along $\hat u_L$ among layers 4–22) and 64 columns per layer are chosen on the extraction split; α on the selection split only (the most negative selectivity among α ∈ {−2, −1, 1, 2, 4, 6} with ordinary-text KL below 0.05 nats/token; negative α amplifies the component, so the sweep can also show the opposite sign). The edit is "direction-specific" if, on the held-out split, the selectivity interval lies below 0, the productive change's interval includes 0 or is smaller than a fifth of the repetitive change, and the rank p-value against 19 random directions is ≤ 0.05.
- **Correctness checks:** `pytest labs/common/tests/test_interp.py -k "orthogonalisation or column_edit or repetition_pairs"`; `pytest labs/module-17/lesson-06`.
- **Fallback evidence:** the published run's teacher-forced controls and the replication's numbers, labelled as published.
- **Limits:** one small model that does not loop in practice (0% truncation in the replication's screen), so the lab measures the mechanism, not a rescue; template-generated arithmetic text; teacher forcing only, no generation; 24 pairs per split; one direction construction.

### Variants

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× GPU with ≥ 16 GB. Not run in this build | `python labs/module-17/lesson-06/wedit_lab.py --print`: rebuild the published edit from the logs (CPU), inspect it with `published_edit.py`, then base vs edited on a MATH-500 subset with vLLM at a cap of 16,384 or more. **PROJECTED:** 64 problems × 2 models × ≤ 16,384 tokens ≈ 2M generated tokens, well under 1 GPU-hour |
| Free GPU (Colab/Kaggle T4) | T4 | the same subset in float16 with 32 problems and a cap of 8,192, reported as "finishes within 8,192 tokens", not as MATH-500 accuracy |
| Free CPU | laptop; measured 29 min | `python labs/module-17/lesson-06/wedit_lab.py`; and part A of `published_edit.py` (1.75 GB download, about 10 s) |

Why Qwen3-0.6B and not Qwen3.5-0.8B on CPU: it is the course's pinned free-CPU model (already downloaded for 17.2, 17.4 and 17.5), its layout is the one `frontierlab.interp.hooks` is tested on, and the lab's many conditions fit in about half an hour. Qwen3.5-0.8B mixes Gated DeltaNet and gated-attention layers, which the course's hook code does not cover, and the published evaluation — answers of up to 32,768 tokens — is a GPU job. The cost is that Qwen3-0.6B does not loop on its own, so its edit can only be tested on teacher-forced loops.

### Steps

1. **Implement** the four TODOs in `lab.py` (`ablate_direction`, `ablate_columns`, `writer_scores`, `matched_alpha`) and run `pytest labs/module-17/lesson-06`.
2. **Predict, then run** `python labs/module-17/lesson-06/wedit_lab.py`. Before part 4 prints, write down which α you expect the rule to pick and why the rule includes a KL limit.
3. **Read the dose response** (part 5). Does selectivity keep growing with α, and does it change sign for α < 0? Compare α = 1 on all columns (orthogonalisation) with α = 1 on 64 columns: why is the whole-matrix edit less selective although it changes 48 times as many weights?
4. **Controls** (part 6). How many of the 19 random directions reach the edit's selectivity? Which layer carries the effect, and what would you remove from the edit?
5. **Off-target** (part 7). Is the KL at α = 6 small enough that you would ship this edit? What would you need to measure before saying so?
6. **Optional, CPU.** Rebuild the published edit with the logs' `apply_edit.py` and run part A of `published_edit.py`. Confirm α = 6, rank one, 64 columns per layer, and the cosine between the layers' directions.
7. **Optional, GPU.** Run part B with a 16,384-token cap on 64 problems; report the paired gain, rescues and regressions, and the share of each model's answers cut at the cap. Then write one sentence on what a cap of 8,192 would have measured instead.
8. **Write the claim** the evidence supports, and the one baseline you would add before claiming that weight editing is the right fix for a looping model.

<details>
<summary>Hint for TODO 2</summary>

Clone `W`, then assign the edited columns: `out[:, cols] = ablate_direction(W[:, cols], u, alpha)`. Slicing with a list of indices copies, so you cannot edit `W[:, cols]` in place and expect `W` to change — which is also why the clone protects the input.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-17/lesson-06/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-17/lesson-06`. The build's measured numbers are in "What the evidence says".

</details>

## Common mistakes

- **Calling α = 6 "removal".** Only α = 1 removes the component; larger α writes the opposite direction. Say which one you did.
- **Trusting the sign of a difference of means.** "Looping minus productive" can point at the model's brake on looping as easily as at the loop; the course's first pair design did. Sweep α through both signs and let the dose response decide.
- **Inferring a partial edit from the full-orthogonalisation proof.** Editing two matrices does not remove the direction from the stream; other components still write it.
- **Matching α instead of the change norm in the random control.** A random direction usually has a smaller projection onto the columns; at the same α its edit is smaller and the comparison flatters the real one.
- **Choosing α, layers or columns on the evaluation set.** Each choice made on the numbers you report inflates them; the lab fixes extraction, selection and held-out splits before running.
- **Reporting only the mean gain.** Count rescues and regressions; a large mean can hide many broken answers.
- **Comparing only with the unedited model.** An edit that fixes looping must beat the cheap fixes for looping — decoding settings, budget, fine-tuning — on the same problems before it is "the" fix.
- **Evaluating with a short token cap and comparing with published numbers.** The cap changes what is measured.
- **Trusting an agent's report.** Re-derive the edit from the tensors, as step 6 does, and re-run its key control; the logs make that possible here.

## References

- R. Takehi, J. Teoh, A. Zhang, O. Khattab, *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*, MIT CSAIL blog, 2026-11-02. https://rikiyat.github.io/blog/weight-space-programming/
- Experiment logs: https://github.com/RikiyaT/lm_understand-logs (commit `4d09ba6`, `exp8_math/`). Edited model: https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming
- *Replicating Astra's Weight Edit in Qwen3.5-0.8B*, unreviewed author draft, aiXiv, 2026. https://aixiv-us.oss-us-west-1.aliyuncs.com/aixiv/prod/35771bb1-1fe5-428d-ab9d-1668fd5c106e_wsp_loopfix_author_draft.pdf
- A. Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, 2024 (v3). https://arxiv.org/abs/2406.11717
- K. Meng, D. Bau, A. Andonian, Y. Belinkov, *Locating and Editing Factual Associations in GPT*, NeurIPS 2022. https://arxiv.org/abs/2202.05262
- K. Meng, A. Sen Sharma, A. Andonian, Y. Belinkov, D. Bau, *Mass-Editing Memory in a Transformer*, 2022 (v2 2023). https://arxiv.org/abs/2210.07229
- G. Ilharco et al., *Editing Models with Task Arithmetic*, ICLR 2023. https://arxiv.org/abs/2212.04089
- Qwen, *Qwen3.5-0.8B* model card. https://huggingface.co/Qwen/Qwen3.5-0.8B
- J. Hu, C. Tang, W. Li et al., *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations*, arXiv preprint, 2026. https://arxiv.org/abs/2611.09382
- T. O. Cochran, *How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B*, arXiv preprint, 2026. https://arxiv.org/abs/2612.05890 (preregistration https://osf.io/w4g7u; code and per-answer outputs https://osf.io/3r9vq)
- Software and model versions used in this lab: [references/versions.md](../../references/versions.md).

## Next

The [Module 17 project](../../projects/module-17-causal-claim.md): one supported causal claim about an open model's behaviour — a weight edit is a valid intervention for it, held to the same controls. Module 18 then applies these tools to model organisms of misalignment.
