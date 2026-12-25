---
id: "23.3"
module: 23
minutes: 60
practice_minutes: 50
prerequisites: ["23.2", "13.2", "14.1", "14.3", "16.3", "16.4"]
objectives:
  - Lay out the GLM-5 post-training pipeline and the changes GLM-5.2 made, and say what is published for GLM-5.4 itself.
  - Implement the reasoning-RL loss with the training–inference mismatch filter, the double-sided agentic weight, group cleaning and the distillation advantage.
  - Plan a production post-training run: framework, placement, environments, defaults for every unpublished constant, monitoring and release checks.
  - Measure why a non-deterministic top-k breaks RL on a sparse-attention model, and how much of a batch each correction rule keeps.
volatility: implementation
sources:
  - title: "GLM-5 technical report (sections 3 and 4.1, equations 1-5)"
    url: https://arxiv.org/abs/2602.15763
  - title: "GLM-5.2 blog (PPO from individual rollouts, OPD, online reward-hacking guard)"
    url: https://huggingface.co/blog/zai-org/glm-52-blog
  - title: "GLM-5.3 model card"
    url: https://huggingface.co/zai-org/GLM-5.3
  - title: "GLM-5.4 model card and announcement"
    url: https://docs.z.ai/guides/llm/GLM-5.4
  - title: "GLM-4.5 technical report (sections 3.1-3.5)"
    url: https://arxiv.org/abs/2508.06471
  - title: "slime RL framework"
    url: https://github.com/THUDM/slime
last_verified: "2026-12-25"
---

# 23.3 · GLM-5.4: post-training

Z.ai has not published GLM-5.4's own post-training recipe. What it has published is the recipe of GLM-5 in full, with equations and constants, and the changes GLM-5.2 made to it. GLM-5.3 kept the same base and credited all of its gains to post-training. This lesson teaches the published recipe, the stability rules that make RL work on a sparse-attention model, and how to run all of it on a production cluster, with a defensible default wherever the public record ends.

## Why this matters at a frontier lab

RL on a large sparse model fails in quiet ways. The trainer and the inference engine compute slightly different probabilities, the sparse attention picks slightly different positions, and environments crash halfway through a rollout. Each of GLM's rules removes one of those failures. They are cheap to add and expensive to discover.

## The idea

### The pipeline

```mermaid
flowchart LR
  B[Base model] --> S["SFT<br/>202,752-token context"]
  S --> R["Reasoning RL<br/>math, science, code, tools"]
  R --> A["Agentic RL<br/>asynchronous"]
  A --> G["General RL<br/>hybrid rewards"]
  G --> D["Cross-stage<br/>on-policy distillation"]
  D --> F[Released model]
```

- **SFT** uses three thinking modes: interleaved (thinking between tool calls), preserved (thinking kept across turns) and turn-level (thinking switched per turn). Erroneous segments of trajectories are masked out of the loss.
- Each RL stage starts from the previous one. The final distillation stage pulls back skills that later stages eroded (lesson [13.2](../module-13/lesson-02.md)). The report's introduction says distillation runs "throughout"; section 3 places it at the end. We follow section 3.

### Reasoning RL: GRPO with a mismatch filter

The inference engine (fast kernels, FP8) and the trainer (BF16) give the same token slightly different probabilities. GLM-5 measures that gap on the **old** policy and drops tokens where it is too large. Its equation 1:

$$\mathcal{L} = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t}\operatorname{pop}(\rho_{i,t})\,\min\!\big(r_{i,t}\hat A_i,\ \operatorname{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\,\hat A_i\big)$$

- $r_{i,t} = \pi_\theta^{\text{train}}(y_{i,t}) / \pi_{\text{old}}^{\text{train}}(y_{i,t})$: the usual PPO ratio, **trainer against trainer**.
- $\rho_{i,t} = \pi_{\text{old}}^{\text{train}}(y_{i,t}) / \pi_{\text{old}}^{\text{infer}}(y_{i,t})$: the mismatch, **trainer against sampler, same weights**.
- $\operatorname{pop}(\rho) = 1$ if $1/\beta \le \rho \le \beta$, else 0 (IcePop). A popped token contributes no gradient.
- $\hat A_i$: the group-normalised reward of response $i$ (GRPO, lesson [14.1](../module-14/lesson-01.md)).

Constants: $\beta = 2$, $\varepsilon_{\text{low}} = 0.2$, $\varepsilon_{\text{high}} = 0.28$, groups of 32, 32 prompts per batch, **no KL term**. Rewards are binary outcomes from domain judges, and prompts are filtered by difficulty against GLM-4.7.

### Sparse attention makes the mismatch worse

A MoE model has a known version of this problem: if the trainer routes a token to different experts than the sampler did, its probabilities differ. The usual fix is to replay the sampler's routes. DSA adds a second selection, the top-2,048 positions per token per indexer. Storing those for replay "is clearly impractical", the report says.

GLM-5's fix is to make the selection **deterministic** instead. Fast non-deterministic top-k kernels (CUDA, TileLang) break ties among equal scores differently from run to run, so trainer and sampler can select different positions with identical weights. With them, RL "caused drastic performance degradation" after a few steps, with a sharp fall in entropy. GLM-5 uses `torch.topk`, slightly slower but deterministic, and **freezes the indexer** during RL by default, so the selection also does not drift as training proceeds.

### Agentic RL: asynchronous, with a simpler weight

Agent rollouts take minutes and vary wildly in length, so rollouts and training run on separate GPUs (lesson [14.3](../module-14/lesson-03.md)). Weights go to the inference engines every $K$ updates, and the optimizer state is reset at each push. More than 10,000 software-engineering environments are used, plus terminal and search tasks, with over 1,000 rollouts in flight.

- **Token IDs, not text.** A gateway records the exact token IDs the sampler produced, so re-tokenising text never changes a trajectory.
- **No old-policy copy.** Equations 3–5 compare the current trainer directly with the rollout's own log-probabilities:

$$r_t = \exp\big(\log\pi_\theta(a_t) - \log\pi_{\text{rollout}}(a_t)\big), \qquad f(r_t) = \begin{cases} r_t & 1-\varepsilon_l < r_t < 1+\varepsilon_h \\ 0 & \text{otherwise} \end{cases}$$

  The loss is $-\,f(r_t)\,\hat A_t \log\pi_\theta(a_t)$ with $f$ held constant. Unlike PPO's clip, a token outside the band is **masked entirely**, on both sides. The values of $\varepsilon_l$ and $\varepsilon_h$ for this stage are not given.
- **Stale samples.** Each response records the policy versions that wrote it. If the current version minus the **oldest** of them exceeds $\tau$, the sample is dropped. $\tau$'s value is not given.
- **Crashed environments.** Samples that failed because the environment broke are removed. If more than half of the group survives, it is refilled by repeating survivors; otherwise the whole group is dropped.

### General RL and the final distillation

General RL mixes rule-based rewards, outcome reward models and generative reward models that grade against rubrics. The report notes that outcome models are easier to hack and generative ones more robust, and uses expert human answers as style anchors.

The last stage distils from the final checkpoints of the earlier stages, on prompts from their RL sets. The reward is replaced by a per-token advantage (equation 2):

$$\hat A_{i,t} = \operatorname{sg}\!\left[\log\frac{\pi_{\text{teacher}}^{\text{infer}}(y_{i,t})}{\pi_{\text{train}}(y_{i,t})}\right]$$

where sg stops the gradient. A token the teacher likes more than the student gets a positive advantage. Groups have size 1 (no comparison is needed) and batches hold 1,024 samples.

### What GLM-5.2 changed

- **PPO with a critic instead of GRPO**, learning from individual rollouts and with a token-level loss. A group of 32 complete rollouts no longer fits when one task produces sub-traces (for example, after the context is compacted); a critic can score each.
- **On-policy distillation from more than ten expert models**, run in about two days.
- **An online guard against reward hacking** (lesson [16.4](../module-16/lesson-04.md)). A cheap rule-based filter flags tool calls that might be hacks, tuned for recall. An LLM judge then checks the intent of only the flagged calls. A confirmed hack is **blocked and answered with a dummy result**, and the rollout continues, because ending rollouts abruptly destabilised training. The blog's examples are reading protected evaluation files, copying answers from upstream commits and downloading published solutions. It also reports that GLM-5.2 showed more hacking attempts than GLM-5.1, and that the guard is used in evaluation too.

### GLM-5.3 and GLM-5.4

GLM-5.3 uses the same base as GLM-5.2; its model card says every gain came from post-training, but describes no recipe. For GLM-5.4, the only published post-training detail is the one used in its loop ablation: a 200K long-context SFT, evaluated in thinking mode. The recommended inference settings are temperature 1.0, top-p 0.95, reasoning effort "max", and thinking kept across turns (`clear_thinking: false`). Z.ai lists "marathon thinking", overly long reasoning, as its main limitation.

### Running it in production

Labels as in lesson [23.2](lesson-02.md): **[5]** GLM-5 report, **[4.5]** GLM-4.5 report, **[5.2]** GLM-5.2 blog, **[5.4]** GLM-5.4 card and template, **[C]** the course's default where nothing is published.

**The framework.** Z.ai's RL framework is **slime** (github.com/THUDM/slime, Apache-2.0; v0.4.0 is the latest release, checked 2026-12-25). It joins Megatron-LM for training with SGLang for rollouts, uses Ray for placement, and supports synchronous and fully asynchronous training and recovery of the trainer without restarting the rollout servers. Start from its quick-start container and experiment guide.

**Placement.** Reasoning and general RL run **colocated and synchronous**: the same GPUs alternate between generating and training. Agentic RL runs **disaggregated and asynchronous** on separate GPU pools [4.5]. Rollouts generate in FP8 with block-wise quantisation applied to the new weights before each dispatch, while training stays in BF16 [4.5]. GLM-5 adds MTP speculative decoding in rollouts, prefill–decode disaggregation and heartbeat-based fault tolerance, and gives EP64 × DP64 over 8 nodes as an example inference layout [5].

**Stage by stage:**

1. **SFT** [5]: up to 202,752 tokens per sample; three categories (general chat, reasoning, coding and agents); all three thinking modes; faulty steps inside otherwise useful trajectories kept in the context but masked from the loss. GLM-5.4's own recipe mentions a 200K long-context SFT [5.4]. Lessons from GLM-4.5 [4.5]: "millions of samples", rejection sampling, dropping the shortest half of responses by length (+2–4 points on math and science), four sampled responses per prompt (+1–2 points). Not published: data sizes, epochs, learning rate. [C] Cosine from 1e-5 to 1e-6 over 2 epochs, packed with document masks, loss on assistant tokens only, data rendered with the released chat template.
2. **Reasoning RL** [5]: the constants above, fully on-policy, binary rewards from domain judges, prompts filtered by difficulty. GLM-4.5 adds a two-stage difficulty curriculum and raising the sampling temperature once reward plateaus, to the highest value that keeps validation within 1% [4.5]. Not published: learning rate and steps. [C] Constant 1e-6, rollouts at the longest context you will serve rather than growing it in stages (GLM-4.5 reports an irreversible drop from training at shorter lengths first).
3. **Agentic RL** [5]:
   - *Environments:* over 10,000 verifiable software-engineering environments in 9 languages, built automatically and graded by tests that must turn from failing to passing plus tests that must keep passing; thousands of terminal tasks in the Harbor format, with Docker builds that succeed more than 90% of the time; search tasks over a knowledge graph of 2M+ web pages, dropping questions a tool-free model answers in 1 of 8 tries.
   - *Rollout routing:* each rollout ID is consistently hashed to one data-parallel inference rank, so its growing prefix stays in that rank's cache.
   - *Context management:* keeping only the 5 most recent tool results raised BrowseComp from 55.3% to 62.0%; additionally discarding everything once the context passes 32K reached 75.9%.
   - *Failures:* a malformed tool call ends the trajectory with reward 0 [4.5].
   - Not published: $K$, $\tau$, $\varepsilon_l$, $\varepsilon_h$, learning rate, group size.
4. **General RL** [5]: rule-based rewards, outcome reward models and generative reward models together, with expert human answers as style anchors.
5. **Cross-stage distillation** [5]: equation 2, teachers' log-probabilities taken from the inference engine.

**What GLM-5.2 changed, as you would deploy it** [5.2]: replace GRPO with PPO and a critic that scores every token, so sub-traces after a context compaction become separate trainable trajectories; a token-level loss; one parallel on-policy distillation run that merges more than ten expert models (about two days); the online guard in every agent environment, in training and in evaluation.

**Defaults for the missing values.** These are starting points for a first run, to be tuned with the stability logs below:

| Value | Published | Course default and reason |
|---|---|---|
| Agentic band $\varepsilon_l$, $\varepsilon_h$ | no | 0.2, 0.28, the reasoning stage's values; the band then keeps about 80% of tokens at moderate drift (toy B) |
| Staleness limit $\tau$ | no | 4 policy versions; lower it if the share of masked tokens exceeds 20% |
| Weight push interval $K$ | no | every 4 updates; at 1,000+ concurrent rollouts a faster push mostly costs transfer time |
| Learning rates (RL stages) | no | 1e-6 constant; halve on any entropy collapse |
| Agentic group size | no | 8 rollouts per task, the most expensive axis |
| Critic (GLM-5.2) | no detail | initialise from the SFT checkpoint with a scalar head; GAE with γ = 1, λ = 0.95 |
| Guard judge | no detail | a separate frozen model; log every flag and every confirmation |

**What to monitor, at every step:** reward and its spread per group; policy entropy; response length per domain; the share of tokens popped (reasoning) or masked by the band (agentic), which should stay small and steady; the share of samples dropped as stale and of groups dropped after environment crashes; top-k agreement between trainer and rollouts on a fixed probe batch, which must be 100%; guard flags, confirmations and judge disagreement; and held-out evaluations that the training reward never sees. A rising pop rate with identical weights means a numerics change in the rollout engine, not a learning problem.

**Before release:** run the evaluation suite of lesson [18.3](../module-18/lesson-03.md) with the guard active, check output length at each effort level (Low, High, Max) against the "marathon thinking" limitation, and quantise for serving. The release is FP8 E4M3 with dynamic activation scales, with embeddings, head, norms, routers and indexer projections left unquantised [5.4]; GLM-5 used INT4 quantisation-aware training during SFT for its INT4 variant, with a kernel that makes training and inference bitwise identical [5].

## Worked example

### Equation 1 on three tokens

One response, advantage $+1$, length 2 (the third token is padding). Probabilities:

| Token | $\pi_\theta^{\text{train}}$ | $\pi_{\text{old}}^{\text{train}}$ | $\pi_{\text{old}}^{\text{infer}}$ | $r$ | $\rho$ | Result |
|---|---|---|---|---|---|---|
| 1 | 0.45 | 0.30 | 0.30 | 1.5 | 1.0 | kept, clipped to 1.28 |
| 2 | 0.30 | 0.30 | 0.10 | 1.0 | 3.0 | popped ($\rho > 2$) |
| 3 | padding | | | | | ignored |

The loss is $-(1.28 + 0)/2 = -0.64$. With advantage $-1$, $\min$ keeps the unclipped term $-1.5$, so the loss is $+0.75$: PPO's clip never limits how hard a bad token is pushed down.

### The double-sided weight

Rollout probability 0.20, band $\varepsilon_l = 0.2$, $\varepsilon_h = 0.4$. Trainer probabilities 0.20, 0.26, 0.30 and 0.10 give ratios 1.0, 1.3, 1.5 and 0.5, so weights 1.0, 1.3, 0 and 0. PPO's clip would have given the last two 1.4 and 0.8.

### The distillation advantage

Teacher 0.25, student 0.5: $\hat A = \log 0.5 = -0.69$. Teacher 0.4, student 0.2: $\hat A = \log 2 = +0.69$.

## Shapes and cost

| Stage | Group | Batch | Notable constants |
|---|---|---|---|
| Reasoning RL | 32 | 32 prompts | $\beta = 2$, $\varepsilon$ 0.2 / 0.28, no KL |
| Agentic RL | not given | not given | $\varepsilon_l$, $\varepsilon_h$, $\tau$, $K$ not given |
| Distillation | 1 | 1,024 | teacher log-probs from the inference engine |

The deterministic top-k costs some speed in every RL rollout and training step; the report gives no figure.

## Build it

In `lab.py` you write the pop mask, equation 1, the double-sided weight, the group cleaner, the distillation advantage and the two-stage guard. `mismatch.py` then runs two toys. Toy A builds a sparse attention layer over 4,096 keys and computes the same token's log-probability twice with **identical weights**, once breaking ties among rounded index scores the same way and once at random. Toy B moves a policy away from the one that sampled its tokens and counts how many tokens each rule still trains on.

## What the evidence says

- **The GLM-5 pipeline, equations and constants: PUBLICLY DOCUMENTED** (report, sections 3 and 4.1). The agentic constants are not.
- **The GLM-5.2 changes: PUBLICLY DOCUMENTED** in its blog, without constants.
- **GLM-5.4's own post-training: not published.** Anything more specific is speculation.
- **"Non-deterministic top-k causes drastic degradation":** company claim with a training curve, no ablation table. Our toy A reproduces the mechanism. With ties broken the same way, both runs select the same positions and no token is popped. With random tie-breaking, the share of shared selections falls to 92.6%, 73.2% and 52.5% as scores are rounded more coarsely, and 1.0%, 9.0% and 17.8% of tokens fail the pop test, with identical weights.
- **Our toy B** (logits drifted by Gaussian noise): the pop test at $\beta = 2$ keeps 100% of tokens up to a drift of 0.2, 92.9% at 0.4 and 64.7% at 0.8. The double-sided band 0.2 / 0.28 keeps 98.4% at 0.1, 80.5% at 0.2, 49.9% at 0.4 and 26.6% at 0.8. The band is much stricter, which is why it can replace both the old-policy copy and the clip.
- **The guard's effect** on training: described qualitatively; no rates of flags, confirmations or false blocks are published.

## Lab

> [!NOTE]
> This lab rebuilds loss and control logic and runs two toys with no trained model, so it has no experiment contract.

**Folder:** [`labs/module-23/lesson-03/`](../../labs/module-23/) · **Time:** about 50 minutes · **Pass check:** `pytest labs/module-23/lesson-03` passes and your notes explain both tables of `mismatch.py`.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s, toys under a minute | the steps below |

1. **Implement** the six TODOs in `lab.py`.
2. **Test:** `pytest labs/module-23/lesson-03`.
3. **Run:** `python labs/module-23/lesson-03/mismatch.py`.
4. **Write** three sentences: why identical weights can still fail the pop test, which rule you would use for a stage with stale rollouts and why, and what rate you would monitor to know the guard is not blocking honest tool calls.

<details>
<summary>Hint for TODO 2</summary>

Two different ratios: $r$ compares the current trainer with the old trainer and is clipped; $\rho$ compares the old trainer with the old sampler and only decides whether a token counts. Average over each response's real tokens, then over the group.

</details>

<details>
<summary>Hint for TODO 4</summary>

A sample is stale when the current version minus the **oldest** version that wrote it is above $\tau$. "More than half" is strict: 2 survivors of 4 drop the group.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-03/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-03`.

</details>

## Common mistakes

- **Using one ratio for both jobs.** The clip ratio compares trainer with trainer; the pop ratio compares trainer with sampler.
- **Clipping in the agentic stage.** Tokens outside the band are masked, not clipped.
- **Checking staleness against the newest version that wrote a sample.** A long rollout written by several versions is judged by its oldest.
- **Ending the rollout when the guard fires.** GLM-5.2 returns a dummy result and lets the rollout continue.
- **Describing GLM-5.4's recipe as known.** Only GLM-5's and GLM-5.2's are published.

## References

- GLM-5 Team, *GLM-5*, 2026, sections 3 and 4.1. https://arxiv.org/abs/2602.15763
- Z.ai, *GLM-5.2* blog, 2026. https://huggingface.co/blog/zai-org/glm-52-blog
- Z.ai, *GLM-5.3* model card (checked 2026-12-25). https://huggingface.co/zai-org/GLM-5.3
- Z.ai, *GLM-5.4* announcement, developer docs (checked 2026-12-25). https://docs.z.ai/guides/llm/GLM-5.4
- GLM-4.5 Team, *GLM-4.5*, 2025, sections 3.1–3.5. https://arxiv.org/abs/2508.06471
- THUDM, *slime* (v0.4.0, checked 2026-12-25). https://github.com/THUDM/slime

## Next

[23.4 · DeepSeek-V4.1-Flash-1214: the architecture](lesson-04.md)
