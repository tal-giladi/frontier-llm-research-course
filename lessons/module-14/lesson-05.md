---
id: "14.5"
module: 14
minutes: 35
practice_minutes: 50
prerequisites: ["12.3", "14.1", "14.3"]
objectives:
  - Split an off-policy policy-gradient update into drift and signal, by hand and in code, and say which part depends on the rewards.
  - Explain why group-centred advantages leave drift at each prefix, and why exact importance sampling leaves none.
  - Implement score centering with the sampler's full distribution and with only its top-k log-probabilities, with the right quantities detached.
  - Choose between removing the mismatch, truncated importance sampling, score centering and their combination for a given sampler, and name what the published evidence does not cover.
volatility: implementation
sources:
  - title: "Marek and Ryabinin, Score Centering Stabilizes Off-policy Reinforcement Learning (sections 3-4, appendix A)"
    url: https://arxiv.org/abs/2609.20807
  - title: "TRL v1.17.0 release notes (score centering becomes the AsyncGRPO default)"
    url: https://github.com/huggingface/trl/releases/tag/v1.17.0
  - title: "TRL PR #7760 (score centering implementation and cost measurements)"
    url: https://github.com/huggingface/trl/pull/7760
  - title: "TRL PR #8373 (tail-ratio and sampler-validation fixes, in v1.19.0)"
    url: https://github.com/huggingface/trl/pull/8373
  - title: "TRL PR #8414 (processed log-probabilities required with top-k/top-p, in v1.19.0)"
    url: https://github.com/huggingface/trl/pull/8414
  - title: "Lambert, RLHF Book, policy-gradient chapter (score-centering section)"
    url: https://rlhfbook.com/c/06-policy-gradients
last_verified: "2026-12-07"
---

# 14.5 · Score centering: removing the pull toward the sampler

When the rollout engine and the trainer disagree about token probabilities, the policy gradient contains a push that has nothing to do with the reward: it drags the trainer toward the engine. This lesson isolates that push, shows why GRPO's group-centred advantages do not remove it, and builds the correction, **score centering**, which subtracts the average push at every token. TRL's asynchronous GRPO trainer has used it by default since October 2026. You derive it on three-token examples, implement the version that needs only the engine's top-k log-probabilities, and measure both what it fixes and where it falls short. Everything runs on a CPU in seconds.

> [!TIP]
> **Refresher.** This lesson assumes the trainer/sampler mismatch and truncated importance sampling (lessons 12.3 and 14.3). The parent course builds both from the beginning on one answer, step by step:
> [Training–inference mismatch (LLM Research Engineer 16.4)](https://tal-giladi.github.io/llm-research-engineer-course/#/lessons/module-16/lesson-04).

## Why this matters at a frontier lab

Generation dominates the cost of reasoning RL, so there is constant pressure to make the sampler cheaper: FP8 or INT4 weights, a quantised KV cache, staler rollouts. Each of these widens the gap between sampler and trainer, and at some point the run stops learning. Lesson 14.3 gave two answers: shrink the gap, or reweight with truncated importance sampling (TIS). Truncation leaves part of the gap uncorrected, and the paper behind this lesson argues that what remains is mostly one bias, which repeats at every step and adds up. If you can name that bias and measure it, you can decide whether a cheaper sampler is usable, and you can read a framework default that changed under you: an AsyncGRPO run upgraded to TRL v1.17.0 trains with a different objective unless you turn this off.

## The idea

### A push that ignores the reward

Give every sampled answer the same reward, $+1$. No answer is better than another, so the true gradient is zero and the policy should stay where it is.

Now look at one update. The plain policy-gradient rule makes each sampled token more likely. When the trainer samples its own tokens, these pushes cancel on average: a token drawn often is also one whose push is small. But suppose the engine draws “7” more often than the trainer would. The trainer receives more pushes toward “7” than it needs for the cancellation, and “7” becomes more likely. Repeat for a few hundred steps and the trainer has become a copy of the engine. That is distillation, and nobody asked for it.

### Why group-centred advantages do not save you

In GRPO a group with identical rewards has zero advantages, so that exact example cannot happen. The same problem comes back *inside* an answer. Suppose the first token decides whether the answer is correct. After a good first token, every later token inherits a positive advantage, including a choice of punctuation that has no effect on the reward. At that position the situation is the one above: the same positive number whatever is sampled, and a sampler with different habits. The trainer is pushed toward the engine's punctuation.

The group average is zero. The average *at each prefix* is not.

### The split, in symbols

Fix one prefix, meaning the prompt and the tokens generated so far.

| Symbol | Meaning |
|---|---|
| $p_v$ | trainer's probability of next token $v$ |
| $q_v$ | sampler's probability of next token $v$, as actually sampled |
| $y$ | the token the sampler drew |
| $R$ | the reward or advantage the update uses |
| $s_v = \nabla_\theta \log p_v$ | the **score**: the direction that makes $v$ more likely |
| $\bar s = \sum_v q_v s_v$ | the **expected score**: the average push, over what the sampler draws |

The uncorrected update is $R\,s_y$. Its average over the sampler's draws splits with the identity $\mathbb{E}[AB] = \mathbb{E}[A]\,\mathbb{E}[B] + \mathrm{Cov}(A, B)$:

$$
\mathbb{E}_q[R\, s_y] = \underbrace{\mathbb{E}_q[R]\;\bar s}_{\text{drift}} \;+\; \underbrace{\mathrm{Cov}_q(R,\, s_y)}_{\text{signal}} .
$$

- **Signal** compares tokens by their rewards. It is zero when all rewards are equal.
- **Drift** sees the rewards only through their average. With equal rewards it is the whole update.

When the trainer samples for itself, $q = p$ and $\bar s = \sum_v p_v \nabla \log p_v = \nabla \sum_v p_v = \nabla 1 = 0$. Drift exists only off-policy.

### The correction

Subtract the average push from every sampled push. The **centred score** is $\tilde s_y = s_y - \bar s$. Its average under the sampler is zero by construction, so

$$
\mathbb{E}_q[R\,\tilde s_y] = \mathrm{Cov}_q(R, s_y):
$$

drift is gone and signal is untouched. In code, maximise the scalar

$$
R\Big(\log p_y - \sum_v \mathrm{sg}[q_v]\, \log p_v\Big),
$$

where $\mathrm{sg}$ is stop-gradient: $q_v$ is a recorded number. The gradient is exactly $R\,\tilde s_y$. On-policy it equals the plain gradient for every single sample, so switching it on costs nothing when there is no mismatch.

### Combining it with importance weights

Weight first, then centre. With $w_v = f(p_v/q_v)$, for example $f(r) = \min(r, C)$ for TIS, the per-token update is

$$
R\Big(w_y s_y - \sum_v q_v w_v s_v\Big).
$$

With *exact* importance sampling, $f(r) = r$, the subtracted sum is $\sum_v p_v s_v = 0$: exact weights leave no drift, and centering does nothing. Centering is useful when the weights are truncated, masked or absent.

### Only the top k tokens are logged

The sum over $v$ runs over the whole vocabulary, and no engine will send 150,000 log-probabilities per generated token. So the engine logs its $k$ most likely tokens, the **head** $H$, and the rest, the **tail**, is modelled. The total mass of the tail is known: it is $1 - \sum_{v \in H} q_v$. For its shape we borrow the trainer's:

$$
\hat q_v = \begin{cases} q_v & v \in H \\ \lambda\, p_v & v \notin H \end{cases}, \qquad \lambda = \frac{1 - \sum_{v\in H} q_v}{1 - \sum_{v\in H} p_v}.
$$

Because $\sum_v p_v s_v = 0$ over the full vocabulary, the tail's contribution can be rewritten as a sum over the head:

$$
\sum_v \hat q_v s_v = \sum_{v\in H} (q_v - \lambda\, p_v)\, s_v .
$$

Nothing outside the head is needed any more. With importance weights the coefficient becomes $q_v w_v - \alpha p_v$ with $\alpha = \lambda f(1/\lambda)$. This is an approximation, since the sampler's real tail need not have the trainer's shape. The number to watch is the **head mass** $\sum_{v\in H} q_v$: the smaller it is, the more rests on the assumption.

*Top-k* here is about what is **recorded**. The engine may still sample any token, including one outside the head, so the sampled token's own log-probability is logged separately.

## Worked example

For softmax logits the score is $s_v = e_v - p$ ($e_v$ is one at position $v$ and zero elsewhere), so every gradient below is a short vector and $\bar s = q - p$.

### Drift and signal

$p = (0.5, 0.3, 0.2)$, $q = (0.6, 0.2, 0.2)$, $R = (1, 0, 0)$: only token 0 is rewarded.

1. Expected score: $\bar s = q - p = (0.1, -0.1, 0)$. Average reward: $\mathbb{E}_q[R] = 0.6$.
2. Drift: $0.6\,\bar s = (0.06, -0.06, 0)$.
3. Signal, entry by entry $q_v(R_v - 0.6)$: $(0.6\cdot 0.4,\; 0.2\cdot(-0.6),\; 0.2\cdot(-0.6)) = (0.24, -0.12, -0.12)$.
4. Check: drift plus signal is $(0.30, -0.18, -0.12)$. Directly, only token 0 has a reward, so the uncorrected update is $0.6\, s_0 = 0.6\,(0.5, -0.3, -0.2) = (0.30, -0.18, -0.12)$. ✓

Tokens 1 and 2 have the same reward, and the signal treats them the same. Drift pushes token 1 down harder, only because the sampler draws it less often than the trainer would.

### Constant reward

Same $p$ and $q$, $R = 1$ for every token. The centred scores are $\tilde s_0 = (0.4, -0.2, -0.2)$, $\tilde s_1 = (-0.6, 0.8, -0.2)$ and $\tilde s_2 = (-0.6, -0.2, 0.8)$. Averaged with the sampler's frequencies, $0.6\,\tilde s_0 + 0.2\,\tilde s_1 + 0.2\,\tilde s_2 = (0, 0, 0)$. Without centering the average is $\bar s = (0.1, -0.1, 0)$: one step toward $q$.

### Inside an answer

Two tokens. The first decides the reward: advantage $+1$ after a good one, $-1$ after a bad one, each half of the time, so the group mean is 0. The second token changes nothing, so its true gradient is 0. After a good first token, let the trainer have $p = (0.5, 0.5)$ and the sampler $q = (0.8, 0.2)$ for the second. The uncorrected update there is $+1\cdot(q - p) = (0.3, -0.3)$, all of it drift. Centred, it is $(0, 0)$.

### Top-k

$p = (0.5, 0.3, 0.15, 0.05)$, $q = (0.6, 0.25, 0.1, 0.05)$, and the engine logged $H = \{0, 1\}$.

1. Tail masses: $1 - 0.85 = 0.15$ for the sampler and $1 - 0.8 = 0.2$ for the trainer, so $\lambda = 0.75$.
2. Head coefficients $q_v - \lambda p_v$: $0.6 - 0.375 = 0.225$ and $0.25 - 0.225 = 0.025$.
3. Estimate: $0.225\,s_0 + 0.025\,s_1 = (0.1, -0.05, -0.0375, -0.0125)$.
4. Truth: $\bar s = q - p = (0.1, -0.05, -0.05, 0)$.

The head entries are exact. The tail entries have the right sum ($-0.05$) and the wrong split.

## Shapes and cost

| Tensor | Shape | dtype | Where | Note |
|---|---|---|---|---|
| `train_logp` | $(B, T, V)$ | fp32 | trainer GPU | the only input that carries gradient |
| `head_ids` | $(B, T, k)$ | int32 | engine, then trainer | logged at rollout |
| `head_sampler_logp` | $(B, T, k)$ | fp32 | engine, then trainer | after temperature and truncation |
| `sampled_sampler_logp` | $(B, T)$ | fp32 | engine, then trainer | needed even when the token is outside the head |
| `advantages` | $(B,)$ | fp32 | trainer GPU | detached |
| coefficients $q_v w_v - \alpha p_v$ | $(B, T, k)$ | fp32 | trainer GPU | detached |

**Compute.** No extra forward pass: the head log-probabilities are a `gather` on a tensor the trainer already has. The paper reports an overhead within 1% of baseline training time on 0.6B and 30B models.

**Rollout storage.** Each generated token carries $k$ ids and $k$ log-probabilities, 8 bytes per head entry. For $B = 512$ and $T = 8{,}192$ (4.19M tokens), $k = 128$ is about 4.3 GB per batch and $k = 8$ about 268 MB, against 16.8 MB for the sampled token's log-probability alone.

**Generation.** Returning more log-probabilities slows the engine down. TRL's release notes say 15–20% of generation throughput; later comments on the pull request report between 2% and 59%, depending on the vLLM version and the number of servers. Measure it on your stack.

## Build it

`labs/common/frontierlab/rlscale/score_centering.py`:

- `score_centered_objective`: the exact version, with the sampler's full distribution. `top_k_score_centered_objective`: the version you would ship.
- `tis_weight(cap)` and `masked_is_weight(low, high)`: the weight functions $f$. The second drops tokens whose ratio is outside the bounds (TRL's defaults are 0.5 and 5.0).
- `tail_coefficient(p_tail, q_tail, f)`: $\alpha = \lambda f(1/\lambda)$, on its own because it is easy to get wrong (below).
- `drift_signal_decomposition`, `tail_model_error`, and an exactly enumerable bandit (`bandit_gradient`, `centered_bandit_gradient`, `train_bandit`) for the experiments.

The core of the top-k objective:

```python
train_head = train_logp.gather(-1, head_ids)                 # trainer's log-probs at the engine's head tokens
q_head = head_sampler_logp.detach().exp()
p_head = train_head.detach().exp()
alpha = tail_coefficient(1 - p_head.sum(-1, keepdim=True), 1 - q_head.sum(-1, keepdim=True), f)
w_head = f((train_head.detach() - head_sampler_logp.detach()).exp())
coef = (q_head * w_head - alpha * p_head).detach()           # how much to subtract, a constant
correction = (coef * train_head).sum(-1)
objective = R * (w_y.detach() * sampled - correction)        # sampled = log p_y, w_y = its weight
```

Gradient flows only through `train_head` and `sampled`.

**A bug worth knowing.** With masked weights, the tail is kept or dropped by its own ratio $1/\lambda$. The first version of this code, like TRL's before v1.19.0, floored both tail masses at $10^{-6}$ to avoid dividing by zero. Take tail masses $p = 2\times10^{-6}$ and $q = 2\times10^{-8}$: the ratio is 100, outside $[0.5, 5]$, so the tail must be dropped. With the floor it becomes $2\times10^{-6}/10^{-6} = 2$, and the tail is kept. `tail_coefficient` computes the ratio from the raw masses and floors only the remaining division.

**This is for the policy-gradient form.** The derivation starts from the gradient $R\,\nabla\log p_y$. GRPO's clipped surrogate has a different gradient once the clip is active, so the correction cannot simply be added to it.

Correctness checks (`labs/common/tests/test_rlscale_score_centering.py`, 15 tests, all passing): every hand example above, obtained by enumerating all tokens and averaging autograd gradients; on-policy gradients identical to the plain ones; exact importance weights making the centering vanish; a head covering the whole vocabulary reproducing the exact version; and the tail-ratio case.

## What the evidence says

- **The drift/signal split — ESTABLISHED (mathematics).** It is the covariance identity; the tests check it by enumeration.
- **Marek and Ryabinin — PROMISING, authors' results, one preprint** (September 2026). They use REINFORCE with group-centred rewards and $k = 128$, and find that $k = 32$ matches full centering in their settings. On Qwen3-30B-A3B-Base with an INT8 sampler and an INT4 KV cache they report training accuracy of 30% for centering, 12% for TIS and under 5% for the other methods. With mild FP8 quantisation, uncorrected policy gradient was already stable at 58%, so the correction is not always needed. Under staleness (engine synced every 64 steps), centering combined with importance sampling beat centering alone. The authors say that the headline runs use deliberately severe mismatch on short sequences, as a proxy for long training under milder mismatch.
- **TRL — PUBLICLY DOCUMENTED default, maintainers' claim on quality.** Score centering with masked importance sampling has been the AsyncGRPO default since v1.17.0 (2026-10-29; `score_centering=True`, ratio bounds 0.5 and 5.0, top 8 tokens) and still is in v1.19.0 (2026-11-25). The release notes report an FP8 sampler matching a bf16 one at 0.72, without error bars. $k = 8$ is smaller than any head the paper tests.
- **Two fixes shipped in v1.19.0**, both about using the wrong probabilities: the tail-ratio floor above, and a start-up check that the vLLM server runs with `--logprobs-mode processed_logprobs` when temperature is not 1 or top-k/top-p is on. Raw log-probabilities describe a distribution nobody sampled from; in the reproduced top-k run every token was masked and the gradient was zero.
- **Logging the head mass each step — REASONABLE INDUSTRY PRACTICE.** When it falls, the tail model is doing more of the work.
- **INFERENCE:** that centering is enough on long agentic rollouts under mild mismatch. No published experiment tests that regime directly, and the RLHF Book, which recommends centering alongside TIS, derives from the same paper and is not independent evidence.

### Which correction when

| Situation | Reasonable first choice | Why |
|---|---|---|
| Engine and trainer can be made to agree | Remove the mismatch (14.3) | no estimator needed |
| Small numerical mismatch | Measure first; no correction or TIS may be enough | the 58% FP8 result |
| Heavily quantised sampler | Centering, optionally with TIS or masking | removes drift without large weights |
| Stale rollouts | Centering combined with importance weights | signal measured under an old sampler is a poorer guide |
| Top-k or top-p sampling | Score under the same truncation first (12.3) | $q$ must be the distribution actually sampled |

## Lab

**Folder:** [`labs/module-14/lesson-05/`](../../labs/module-14/) · **Time:** about 50 minutes · **Pass check:** `pytest labs/module-14/lesson-05` passes; `centering_lab.py` runs; your notes answer the four questions in step 3 with numbers from its output.

One CPU is enough (0 GPU-hours, no downloads). The published effect needs an RL run with a heavily quantised sampler on a GPU; the mechanism is the same here and can be computed without sampling noise.

### Steps

1. **Implement** TODOs 1–5 in `lab.py`: the drift/signal split, exact centering, top-k centering, the expected centred update on a bandit, and the error of the tail model. Run `pytest labs/module-14/lesson-05`.
2. **Run** `python labs/module-14/lesson-05/centering_lab.py`. Part A trains on a constant reward. Part B trains on a four-action bandit whose optimum is known: one action pays 1, the rest 0, with a KL penalty toward a uniform reference, and a sampler that under-draws the paying action. Part C grows the mismatch and compares each update with the true gradient. Part D measures the tail model against $k$.
3. **Read it.** (a) In part A, what did the uncorrected run learn? (b) In part B, why does centering reach the optimum although its update is not the true gradient? (c) Parts B and C seem to disagree about centering. What does each one measure, and which would worry you for a very stale sampler? (d) In part D, which $k$ gives a head mass above 0.9 for the flat and for the peaked distributions, and why does that make small heads workable for language models?

Measured in this build (free CPU: Windows 11, 16-thread laptop, torch 2.14.1+cpu, 2026-12-07; tests 13 s, script 15 s):

```text
A. constant reward +1, fixed sampler, 500 exact steps
   sampler           q  = [0.072 0.534 0.197 0.197]
   no correction     pi = [0.072 0.534 0.197 0.197]  KL(pi||sampler) = 0.000
   score centering   pi = [0.250 0.250 0.250 0.250]  KL(pi||sampler) = 0.240
B. KL-regularised bandit, 2000 exact steps
   optimum           pi = [0.711 0.096 0.096 0.096]
   no correction     pi = [0.486 0.209 0.153 0.153]  KL(pi||optimum) = 0.118
   TIS cap 1         pi = [0.541 0.153 0.153 0.153]  KL(pi||optimum) = 0.065
   centering         pi = [0.711 0.096 0.096 0.096]  KL(pi||optimum) = 0.000
   centering + TIS 1 pi = [0.711 0.096 0.096 0.096]  KL(pi||optimum) = 0.000
C. cosine with the true gradient at one point
   bias  no correction  TIS cap 2  centering  centering + TIS 2
   x1            0.861      0.981      0.869              0.979
   x3            0.620      0.636      0.470              0.292
   x5            0.614      0.614      0.378              0.121
D. top-k tail model, V = 1000, sampler = trainer logits + 0.3 * noise; error = sum_v |q_hat - q|
      k   flat: error  head mass   peaked (logits x5): error  head mass
      1         0.232      0.019                       0.0964     0.5354
      2         0.228      0.032                       0.0679     0.6933
      8         0.215      0.085                       0.0226     0.9023
     32         0.185      0.209                       0.0040     0.9828
    128         0.125      0.463                       0.0003     0.9988
   1000         0.000      1.000                       0.0000     1.0000
```

<details>
<summary>Hint for TODO 3</summary>

Compute `p_head` from `train_head.detach()`. Then $\lambda$ and the coefficient $q_v - \lambda p_v$ are constants, and the only gradient comes from the `train_head` they multiply.

</details>

<details>
<summary>Hint for TODO 4</summary>

With `coef = m * (R - (mu * R).sum())`, the sum over actions $\sum_a \text{coef}_a (e_a - \pi)$ is `coef - pi * coef.sum()`.

</details>

<details>
<summary>Answers to step 3</summary>

(a) The sampler's distribution, to three decimals. It learned nothing about the task, because there was nothing to learn.

(b) The centred update for action $a$ is $q_a(R_a - \mathbb{E}_q[R])$. It is zero exactly when all $R_a$, including the KL term, are equal, and that is also the condition for the optimum. The path differs from the true gradient's; the resting point does not.

(c) Part B measures where training ends on one easy problem. Part C measures the direction of a single step. Centering keeps $\mathrm{Cov}_q(R, s_y)$, measured under the *sampler*, so an action the sampler rarely draws gets little signal. At bias ×5 the paying action is almost never drawn and the cosine falls to 0.378. A very stale sampler can be in that situation. This is one point on a toy, so read it as a warning about the mechanism and not as a ranking: in the paper's staleness runs the combination with importance sampling did best, and here it did worst.

(d) Flat: even $k = 128$ covers only 0.46, so the head has to be most of the vocabulary. Peaked: $k = 8$ already covers 0.90. A trained language model is usually confident about the next token, so it looks like the peaked case, and the head mass tells you at which positions it does not.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-14/lesson-05/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-14/lesson-05`.

</details>

### Exercise: drift by hand

$p = (0.4, 0.4, 0.2)$, $q = (0.5, 0.3, 0.2)$, $R = (2, 0, 0)$, softmax logits. Compute **(a)** $\bar s$, **(b)** the drift, **(c)** the signal, **(d)** the centred update when the sampler draws $y = 0$.

<details>
<summary>Hint</summary>

$\bar s = q - p$, and the signal entry for token $v$ is $q_v(R_v - \mathbb{E}_q[R])$ with $\mathbb{E}_q[R] = 0.5\cdot 2 = 1$. For (d), $s_0 = e_0 - p = (0.6, -0.4, -0.2)$.

</details>

<details>
<summary>Solution</summary>

(a) $\bar s = (0.1, -0.1, 0)$. (b) Drift $= 1\cdot\bar s = (0.1, -0.1, 0)$. (c) Signal $= (0.5\cdot 1,\; 0.3\cdot(-1),\; 0.2\cdot(-1)) = (0.5, -0.3, -0.2)$. (d) $\tilde s_0 = s_0 - \bar s = (0.5, -0.3, -0.2)$, and $R\,\tilde s_0 = (1, -0.6, -0.4)$.

</details>

### Debugging exercise

Training diverges after a colleague adds centering:

```python
coef = q_head - lam * train_head.exp()
correction = (coef * train_head).sum(-1)
loss = -(adv * (sampled_logp - correction)).mean()
```

What is wrong, and which test would have caught it?

<details>
<summary>Answer</summary>

`coef` still depends on the trainer through `train_head.exp()`, and possibly through `lam`. Backpropagation then differentiates the coefficient too and adds a term that is not in the estimator. Compute `p_head` and `lam` from detached values, or detach `coef`. Comparing *gradients*, not loss values, against a trusted implementation catches it: the loss value is the same with and without the detach. `test_top_k_objective_gradient` in the lab does this.

</details>

## Common mistakes

- **Using the trainer's probabilities as $q$.** Then $\bar s = 0$ and centering does nothing, silently.
- **Logging head probabilities before temperature or truncation.** $q$ must be the distribution actually sampled; in vLLM that means processed log-probabilities.
- **Assuming the group-relative advantage already handles this.** It fixes the mean over the group, not the mean at each prefix.
- **Adding the correction to a clipped surrogate.** The derivation is for the policy-gradient form.
- **Flooring the tail masses before computing their ratio.** A ratio that should be rejected can be rounded into bounds.
- **Treating top-k centering as exact.** Watch the head mass.

## References

- M. Marek, M. Ryabinin, *Score Centering Stabilizes Off-policy Reinforcement Learning*, 2026: read sections 3–4 and appendix A (the estimator, top-k, combination with importance sampling); skim the method-by-method figures. https://arxiv.org/abs/2609.20807
- TRL v1.17.0 release notes, and PR #7760 for what a production default looks like and how much the cost estimates moved during review. https://github.com/huggingface/trl/releases/tag/v1.17.0 · https://github.com/huggingface/trl/pull/7760
- TRL PRs #8373 and #8414: two short, instructive bug fixes. https://github.com/huggingface/trl/pull/8373 · https://github.com/huggingface/trl/pull/8414
- N. Lambert, *RLHF Book*, policy-gradient chapter: a short second presentation. https://rlhfbook.com/c/06-policy-gradients
- C. Wolfe, *Score Centering*: a long survey of the mismatch methods around it (CISPO, IcePop, TOPR, DPPO). https://cameronrwolfe.substack.com/p/score-centering
- Shared code: `labs/common/frontierlab/rlscale/score_centering.py`.

## Next

The [Module 14 project](../../projects/module-14-reasoning-rl.md) puts the module together: a reasoning-RL run on the base model with a stability report, Eval v2 retention and a pass@k analysis. Module 15 then asks how the same compute is better spent at inference.
