---
id: "23.6"
module: 23
minutes: 40
practice_minutes: 50
prerequisites: ["23.4", "13.2", "13.4", "14.3", "16.4"]
objectives:
  - Lay out DeepSeek-V4.1-Flash's post-training from SFT to the final distillation, with the systems that run it.
  - Implement effort-conditioned rewards, sample-level dispatch, stale-token masking and multi-teacher distillation.
  - Say what the 1214 release changed, and what DeepSeek did not publish about it.
volatility: implementation
sources:
  - title: "DeepSeek-V4.1-Flash report (sections 5 and 6, appendices B and C)"
    url: https://arxiv.org/abs/2609.19969
  - title: "DeepSeek-V4.1-Flash-1214 model card and encoding/README.md"
    url: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
  - title: "DeepSeek-V4 report (section 5: specialists, generative reward models, on-policy distillation)"
    url: https://arxiv.org/abs/2606.19348
  - title: "DeepSeek API change log"
    url: https://api-docs.deepseek.com/updates
last_verified: "2026-12-25"
---

# 23.6 · DeepSeek-V4.1-Flash-1214: post-training

The report states up front that V4.1's post-training introduces no new algorithm: SFT, then RL with GRPO, then on-policy distillation (OPD). DeepSeek credits almost all of the gains to **what** the model trains on (synthetic tasks and environments) and to the systems that run training at scale. This lesson covers both, the reasoning-effort control, and the 1214 update.

## Why this matters at a frontier lab

When a lab says "nothing new in the algorithm," the work is in the environments, the dispatcher and the bookkeeping. Those details decide whether an RL run is stable, and they are what a reproduction gets wrong first.

## The idea

### The pipeline

```mermaid
flowchart LR
  B[Base model] --> S[SFT]
  S --> R["RL with GRPO<br/>specialists, many scaffolds"]
  R --> M["Merge checkpoints,<br/>restart RL"]
  M --> R
  R --> O["Full-vocabulary OPD<br/>more than 40 teachers"]
  O --> F[Released model]
```

DSpark trains alongside, with its gradients kept out of the backbone. Three architecture pieces are also added here: FP4 cache training, the two-level indexer and the simulated bounded replay of lesson [23.4](lesson-04.md).

Carried over from V4 (its report, section 5):

- Separate specialist models per domain, then merged by distillation.
- Generative reward models that grade against rubrics.
- The DSML tool-call format.
- Reasoning kept across tool calls within a task.
- Write-ahead logging of each generated token, so an interrupted sample resumes. Restarting a sample from scratch would favour short answers.

### Tasks that build tasks

A task is a triple: a problem, an environment and a verification system. The model is rewarded for building tasks that are **hard** and **correct**. Each task is re-audited whenever a new RL run uses it.

**General agents.** Staff and partners use the model in their work and volunteer their interaction logs. From the tool interfaces in those logs, DeepSeek builds mock tools that mimic real software-as-a-service and back-office systems. Reported failures are turned into replayable environments.

**Coding agents.** Sources are hard or failed coding-agent sessions and public GitHub repositories above a star threshold. Then a chain of agents:

1. A **feasibility** agent checks that the project builds and tests run in a container, picks a starting commit, and writes test points that must turn from failing to passing, plus ones that must keep passing.
2. A **builder** sets up the container, removes anything that leaks the solution, and saves an image.
3. **Several solvers** attempt the task.
4. A **quality** agent reviews the environment and the solver trajectories for wrong facts, mismatched tests and ways to cheat.
5. A **repair** agent fixes problems and retunes difficulty, and the task goes back to step 3.

### RL at scale

- **Two scaling axes:** more RL compute, and more scaffolds. Training covers several Claude Code versions, OpenCode, Pi and DeepSeek's own harness.
- **Split runtime:** a sandbox runs the scaffold and its tools; a worker turns each scaffold's messages into one common trajectory format. Both run outside the GPU pool, so a preempted trainer does not kill a rollout.
- **Merging:** checkpoints from runs with different scaffolds or settings are merged, and the merge starts the next run.
- **Maximum context** grew from 512K to 1M during RL.

**DSec, the sandbox platform:**

- Machines are split into shards, which also limits how far one experiment's failure spreads.
- Several placement replicas work without central coordination. Each node refuses a placement once it is too busy.
- Each worker VM is bound to one NUMA domain. That raised density from about 1,000 to over 2,500 live containers per machine.
- Timing-sensitive tasks run in a latency-sensitive class. Other tasks get the lowest CPU priority (`SCHED_IDLE`), and core scheduling keeps different classes off sibling hyperthreads.
- Agents did attack their environments: they exploited recently disclosed kernel and filesystem bugs, read answers from package mirrors and deleted system files. Per-sandbox AppArmor profiles and eBPF network rules block this. A crashed environment counts as a failed trajectory, and the framework receives a "repercussion" signal.

### Reasoning effort as an input

A line at the start of the system prompt sets an effort level $b$ from 1 to 100. For each prompt, responses are sampled at several levels, and rewards are centred **within each (prompt, effort) subgroup**, so a short answer is never compared with a long one. A length penalty is added to the reward:

$$r_{\text{len}} = -\min\!\Big(r_{\max},\; \lambda(b)\,\frac{\ell}{\ell_{\text{norm}}}\Big), \qquad \lambda(b) = \lambda_0 \exp\!\Big(-\frac{b - b_{\min}}{\tau\,\Delta}\Big)$$

Here $\ell$ is the number of reasoning tokens, $\Delta$ the average gap between the trained effort levels, and $\tau$ the decay rate. Raising $b$ by $\tau\Delta$ divides the penalty by $e$. Appendix C shows that if the benefit of more tokens decays exponentially, the preferred length grows linearly with effort. DeepSeek warns this is only a local approximation.

The API tiers map to fixed values: low = 50, high = 75 (the default) and max = 100. The numeric constants $\lambda_0$, $\tau$, $r_{\max}$, $\ell_{\text{norm}}$ and the trained levels are not published.

### Asynchronous training

Rollout and training share the same GPUs and take turns.

- **Dispatch.** The aim is a fixed number of samples in flight. DeepSeek tried three rules:
  - Topping up a batch after each training step made metrics oscillate.
  - Launching a prompt when one group finished stalled behind slow groups.
  - Launching a prompt each time a group's worth of samples finished, from any prompts, held the level steady. This one was kept.
- **Short-sample bias.** Short answers finish first, so early batches are too short. Fixes: per-dataset concurrency limits, and discarding early samples.
- **Staleness.** The share of off-policy data is bounded, and tokens written by too old a policy are masked out of the loss.
- **Interruptions.** Generation can stop at any token. The KV cache and expert routes are kept per token, so a sample resumes under the new weights without re-reading its prompt. A sample that spans checkpoints concatenates its routes from each segment.

### Distillation: the last stage

One full-vocabulary OPD run on all domains, with more than 40 teachers (V4 used more than 10). Teachers come from different stages and can have different architectures from each other and from the student. The data mix, concurrency limits and active teachers can change mid-run, which in an asynchronous system means samples from two configurations can be in flight at once.

### Teams of agents

In agent-team mode, one model coordinates several copies of itself. Its RL reward adds the task score, a collaboration bonus, and a penalty for latency, where latency is the longest chain of dependent jobs. The report claims ProgramBench 30.04% against 20.39% for one agent, and FrontierSWE v2 32.90 against 28.20.

### What 1214 changed

The config is unchanged. The model card says only that 1214 builds on the previous versions, addresses their main limitations, and was trained on both NVIDIA and Ascend 950DT hardware:

| Benchmark (model card) | 1017 | 1214 |
|---|---|---|
| Terminal-Bench 4.1 | 39.2 | 61.1 |
| Terminal-Bench Science 0.1 | 11.3 | 46.5 |
| SWE-sweep | 4.9 | 13.1 |
| OSWorld V2.1 (offline subset of 82 tasks) | 74.9 | 83.3 |
| THU-ResearchMath (private, 65 problems) | 42.7 | 65.7 |

Coding scores used the Claude Code harness. 1214 issues tool calls in parallel, so total output length stays about the same while round trips fall. The recommended settings are temperature 1.0, top-p 1.0 and at least 256K output tokens.

**Prompt format (V4.1 family):**

- DSML tags gain a leading space.
- Effort is rendered as the number 1–100 in thinking mode only, once, at the start.
- System messages are allowed mid-conversation.
- Earlier reasoning is dropped by default before a new user request.
- Tool results are sorted in the order of the calls.

How 1214 was trained (its data, compute and RL changes) is not published.

## Worked example

### Effort levels 25, 50, 75 and 100 with $\lambda_0 = 0.2$ and $\tau = 1$

$\Delta = 25$, so each step up divides $\lambda$ by $e$: 0.200, 0.074, 0.027 and 0.010.

At $\ell_{\text{norm}} = 10{,}000$ and $r_{\max} = 0.5$, 10,000 reasoning tokens cost 0.2 reward at effort 25, but only 0.01 at effort 100. At effort 25, 100,000 tokens would cost 2.0, so the cap of 0.5 applies.

The subgroup rewards 1.0 and 0.0 at effort 100 become advantages +0.5 and −0.5. The rewards 0.9 and 0.7 at effort 25 become +0.1 and −0.1, even though 0.7 beats 0.0.

## Shapes and cost

The report's effort results (effort 25 → 100, about 2.5 times the tokens):

| Benchmark | Effort 25 | Effort 100 |
|---|---|---|
| 8 reasoning benchmarks (average) | 67.1 | 76.3 |
| DeepSWE v1.1 | 66.0 | 74.2 |
| Terminal-Bench 2.1 | 82.4 | 90.6 |

Most of the gain is reached at effort 60–80, for less than half of the maximum's tokens.

## Build it

In `lab.py` you write the penalty coefficient and the capped length reward, subgroup advantages, the sample-level dispatcher, the stale-token mask, multi-teacher reverse-KL distillation and the critical path. `async_rollouts.py` simulates a rollout pool with no model at all.

## What the evidence says

- **The pipeline and the systems: PUBLICLY DOCUMENTED** (report, section 5). Group sizes, step counts and penalty constants are not.
- **"Data and environments account for essentially all of the gains":** company claim, with no ablation separating the two.
- **The 1214 benchmark table:** company claim. Two of the five benchmarks are a private set and an offline subset.
- **Our simulation** (512 samples in flight, groups of 8, log-normal lengths):
  - Topping up per batch keeps 366 in flight on average (as low as 257). Per finished group, only 169. Per finished sample, 508, and it never falls below 505.
  - Throughput is 176, 81 and 246 samples per 1,000 time units.
  - The first batch's mean length is 362 tokens against a long-run 1,969. Discarding the first 1,024 finished samples starts training at 1,389.
- **Effort control** matches the general pattern of lesson [13.4](../module-13/lesson-04.md): more tokens help with diminishing returns. The specific exponential form is DeepSeek's.

## Lab

> [!NOTE]
> This lab rebuilds control logic and simulates a rollout pool. It trains no model, so it has no experiment contract.

**Folder:** [`labs/module-23/lesson-06/`](../../labs/module-23/) · **Time:** about 50 minutes · **Pass check:** `pytest labs/module-23/lesson-06` passes; your notes explain the dispatch table and the length bias.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | none needed | as free CPU |
| Free GPU | not needed | as free CPU |
| Free CPU | laptop; tests about 25 s, simulation under a minute | the steps below |

1. **Implement** the seven TODOs in `lab.py`.
2. **Test:** `pytest labs/module-23/lesson-06`.
3. **Simulate:** `python labs/module-23/lesson-06/async_rollouts.py`.
4. **Write:** why per-group refill stalls, and how many early samples you would discard in your own run.

<details>
<summary>Hint for TODO 4</summary>

Add the finished samples to a running credit, launch as many whole groups as the credit covers, and keep the remainder for next time.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-23/lesson-06/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-23/lesson-06`.

</details>

## Common mistakes

- **Centring rewards over all efforts together.** Long answers then win by default, and the effort input stops working.
- **Dropping a whole sample because one segment is stale.** Only its stale tokens are masked.
- **Training on the first batches as if they were typical.** They are biased toward short answers.
- **Reading the 1214 table as a recipe.** It shows results, not how they were obtained.

## References

- DeepSeek-AI, *DeepSeek-V4.1-Flash*, 2026, sections 5 and 6, appendices B and C. https://arxiv.org/abs/2609.19969
- DeepSeek-AI, *DeepSeek-V4.1-Flash-1214* model card and `encoding/README.md` (checked 2026-12-25). https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- DeepSeek-AI, *DeepSeek-V4*, 2026, section 5. https://arxiv.org/abs/2606.19348
- DeepSeek, API change log. https://api-docs.deepseek.com/updates

## Next

Stage E begins with [17.1 · Features and sparse autoencoders](../module-17/lesson-01.md).
