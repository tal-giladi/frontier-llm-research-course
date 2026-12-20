---
id: "09.6"
module: 9
minutes: 35
practice_minutes: 45
prerequisites: ["09.1", "02.3", "01.4"]
objectives:
  - Write the DiLoCo outer step (outer gradient, Nesterov outer optimizer) and prove that with one inner step, plain SGD and an outer learning rate of 1 it is exactly synchronous data parallelism.
  - Compute the bytes each worker sends, the peak bytes per synchronisation and the compute utilisation of data parallelism, DiLoCo and streaming DiLoCo on a stated wide-area link.
  - Run DiLoCo against a data-parallel baseline at equal tokens with an experiment contract, and say what a tuned baseline and a downstream evaluation would have to show before the result transfers.
  - Separate what the DiLoCo literature has shown (reproduced at up to 10B parameters, scaling-law study to 10B) from company claims about frontier-scale and asynchronous use.
volatility: concept
sources:
  - title: "Douillard et al. — DiLoCo: Distributed Low-Communication Training of Language Models (Algorithm 1, Table 2, H and outer-optimizer ablations)"
    url: https://arxiv.org/abs/2311.08105
  - title: "Douillard et al. — Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch"
    url: https://arxiv.org/abs/2501.18512
  - title: "Charles et al. — Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo (Table 4)"
    url: https://arxiv.org/abs/2503.09799
  - title: "Jaghouar, Ong, Hagemann — OpenDiLoCo: An Open-Source Framework for Globally Distributed Low-Communication Training"
    url: https://arxiv.org/abs/2407.07852
  - title: "Prime Intellect — INTELLECT-1 Technical Report"
    url: https://arxiv.org/abs/2412.01152
  - title: "Douillard et al. — Decoupled DiLoCo for Resilient Distributed Pre-training"
    url: https://arxiv.org/abs/2604.21428
  - title: "Google DeepMind blog — Decoupled DiLoCo (2026-04-23)"
    url: https://deepmind.google/blog/decoupled-diloco/
  - title: "Acker et al. — What happens when nanochat meets DiLoCo?"
    url: https://arxiv.org/abs/2511.13761
  - title: "pytorch/torchft — README (LocalSGD and DiLoCo, marked experimental)"
    url: https://github.com/pytorch/torchft
  - title: "McMahan et al. — Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg)"
    url: https://arxiv.org/abs/1602.05629
  - title: "Stich — Local SGD Converges Fast and Communicates Little"
    url: https://arxiv.org/abs/1805.09767
last_verified: "2026-12-20"
---

# 09.6 · Low-communication training across sites: DiLoCo

Extension: every layout in 09.1–09.4 assumes that all data-parallel replicas exchange gradients every step, which is only affordable inside one datacentre's network. This lesson asks what changes when the replicas sit in different buildings or regions joined by links a hundred times slower: it derives DiLoCo's outer step (average the workers' parameter changes every H steps and apply them with Nesterov momentum), shows that one inner step turns it back into data parallelism, counts the bytes it saves, adds the streaming variant that spreads synchronisation over fragments, and compares it with data parallelism at equal tokens on a CPU with an experiment contract.

## Why this matters at a frontier lab

A single site runs out of power and floor space before the largest runs run out of ambition, and Gemini 2.5 was already trained across several data centres (09.4). Synchronous data parallelism across sites means a full gradient all-reduce over the wide-area link at every step. For a 1B-parameter model that is about 2 GB per step per site, and the worked example below shows that on a 10 Gbit/s link it leaves the accelerators idle most of the time. The question is no longer "which layout", but "how rarely can replicas talk, and what does it cost in quality?" Low-communication training answers with a trade: each site trains on its own for H steps and the sites agree only on the *net change*. Google DeepMind's DiLoCo papers, Prime Intellect's open reproductions and INTELLECT-1 (a 10B model trained on three continents) are the public evidence; frontier labs' use beyond that is mostly company claims. A research engineer has to be able to read a "500× less communication at equal quality" claim and ask equal *what*, against which baseline, measured how.

## The idea

### DiLoCo: an optimizer over optimizers

Symbols: $K$ workers (each a site or a group of accelerators that runs ordinary data parallelism inside), $\theta$ the global parameters, $\theta_k$ worker $k$'s copy, $H$ the number of inner steps between synchronisations, $\eta$ the outer learning rate, $\mu$ the outer momentum, $b$ the outer momentum buffer. One **outer step** (DiLoCo Algorithm 1):

1. Every worker starts from the global parameters: $\theta_k \leftarrow \theta$.
2. Each worker runs $H$ steps of its **inner optimizer** (AdamW, with its own state that it keeps between rounds) on its own data shard.
3. The **outer gradient** is the average parameter change, written like a gradient:

$$\Delta = \theta - \frac{1}{K}\sum_{k=1}^{K} \theta_k .$$

4. The **outer optimizer** applies it. DiLoCo uses Nesterov momentum; in the form `torch.optim.SGD(nesterov=True)` computes,

$$b \leftarrow \mu b + \Delta, \qquad \theta \leftarrow \theta - \eta\,(\Delta + \mu b).$$

Communication happens only in step 3: one all-reduce of $\Delta$ every $H$ inner steps, instead of one all-reduce of the gradient every step.

**Why an outer optimizer and not plain averaging.** With $\eta = 1$ and $\mu = 0$ the update is $\theta \leftarrow \frac{1}{K}\sum_k \theta_k$: parameter averaging, which is federated averaging (FedAvg, McMahan et al.) and local SGD (Stich). DiLoCo's ablation found plain averaging and an Adam outer optimizer both worse than Nesterov, and its robust setting was $\eta = 0.7$, $\mu = 0.9$ (section 3, figure 6). Momentum over rounds keeps moving in a direction that several rounds agree on; the worked example shows it nearly doubles the second step.

**The sanity check that ties it to 09.1.** Take $H = 1$, inner SGD with learning rate $\alpha$, outer $\eta = 1$, $\mu = 0$. Each worker computes $\theta_k = \theta - \alpha g_k$, so $\Delta = \alpha \bar g$ and $\theta \leftarrow \theta - \alpha \bar g$: exactly a data-parallel SGD step with the averaged gradient. DiLoCo is a generalisation of data parallelism, and a correct implementation must reproduce it in that corner. The course test checks it to $10^{-12}$ in float64.

### Streaming DiLoCo: spread the traffic

Plain DiLoCo still sends the *whole* model at once every $H$ steps, a burst the link must absorb. Streaming DiLoCo (Douillard et al., 2025) makes three changes:

- **Fragments.** Split the parameters into $P$ fragments (groups of transformer blocks; 3 layers per fragment in the paper's main setup). Fragment $p$ is synchronised after steps $(p+1)H/P$, then every $H$ steps. Each fragment is still synchronised every $H$ steps; the peak per synchronisation falls by $P$; the total bytes do not change.
- **Overlap.** Workers keep training while a fragment's all-reduce is in flight and merge the result $\tau$ inner steps later (the paper uses $\tau = 1$ and reports under 0.2% degradation up to $\tau = 10$).
- **Low-precision outer gradients.** $\Delta$ is sent in a 4-bit E3M0 format (sign and 3 exponent bits) and accumulated in FP32 (lesson 08.1's formats; the outer gradient tolerates it because it is averaged over $K$ workers and $H$ steps of drift).

### Beyond synchronous rounds

Rounds are still a barrier: one slow or failed site stalls everyone at the synchronisation. **Decoupled DiLoCo** (Google DeepMind, April 2026) lets independent learners send parameter fragments asynchronously to a central synchroniser that merges them with a minimum quorum, an adaptive waiting window and token-weighted merging, so a failed site does not stop the run. This connects back to 09.4: elasticity at the level of whole sites. The numbers so far are the company's (see the evidence section).

## Worked example

**One outer step by hand.** One parameter, $\theta = 1.0$, $K = 2$ workers that end their $H$ inner steps at $\theta_1 = 0.6$ and $\theta_2 = 0.8$. Outer gradient $\Delta = 1.0 - 0.7 = 0.3$. With $\eta = 0.7$, $\mu = 0.9$, $b = 0$: $b = 0.3$, update $= 0.3 + 0.9 \cdot 0.3 = 0.57$, $\theta = 1.0 - 0.7 \cdot 0.57 = 0.601$. Plain averaging would give 0.7. Suppose the next round's workers again end, on average, 0.3 below where they started: $\Delta = 0.3$, $b = 0.9 \cdot 0.3 + 0.3 = 0.57$, update $= 0.3 + 0.9 \cdot 0.57 = 0.813$, a step of $0.7 \cdot 0.813 = 0.569$ against averaging's 0.3. Where rounds disagree, the buffer cancels instead.

**Two sites, one link.** A 1B-parameter model ($N = 10^9$), $K = 2$ sites joined by a 10 Gbit/s link (1.25 GB/s), and an ASSUMED 1.0 s of compute per inner step. A ring all-reduce makes each worker send $2\frac{K-1}{K} N b$ bytes for $b$ bytes per element; with $K = 2$ that is $N b$.

| Scheme | Sent per sync per site | Syncs per 100 steps | Bytes per 100 steps | Link time per 100 steps | Compute utilisation (PROJECTED) |
|---|---|---|---|---|---|
| Data parallel, BF16 gradients | 2 GB | 100 | 200 GB | 160 s | $100/(100+160) = 38\%$ with no overlap; at most $100/160 = 62.5\%$ with perfect overlap |
| DiLoCo $H = 100$, FP32 $\Delta$ | 4 GB | 1 | 4 GB (50× less) | 3.2 s | $100/103.2 = 96.9\%$ with no overlap |
| Streaming, $P = 8$, 4-bit $\Delta$, overlapped | 62.5 MB | 8 | 0.5 GB (400× less) | 0.4 s, in 0.05 s pieces | about 100% (each piece hides under 12.5 s of compute) |

The 400× factor is the same order as the two published ones: Streaming DiLoCo's table for a 1B model on 250B tokens lists 4,418 TB exchanged by data parallelism against 11.05 TB (a 400× ratio), and INTELLECT-1 reports about 400× less bandwidth than data parallelism. Latency, stragglers and the inner data parallelism inside each site are left out; the formula is $t = 2\frac{K-1}{K}\,N\,b / \text{bandwidth}$.

## Shapes and cost

| Tensor (per worker) | Shape | dtype | Device | Note |
|---|---|---|---|---|
| model parameters $\theta_k$ | as the model | BF16/FP32 as in 08.x | accelerator | trained by the inner optimizer |
| inner AdamW moments | as the model | FP32 | accelerator | kept across rounds, never communicated |
| global copy $\theta$ | as the model | FP32 | host memory or accelerator, sharded like the FSDP shard | needed to form $\Delta$ |
| outer momentum $b$ | as the model | FP32 | same as $\theta$ | Nesterov buffer |
| outer gradient $\Delta$ | as the model, or one fragment | FP32 to compute; FP4/INT8/BF16 on the wire | communicated | one all-reduce per sync |

**Memory.** The global copy and the outer buffer add 8 bytes per parameter (8 GB for 1B parameters) on top of roughly 16 bytes per parameter of mixed-precision AdamW training state. Each rank needs only its own FSDP shard of them, and they are touched once per round, so keeping them in host memory is the obvious option (PUBLICLY DOCUMENTED for INTELLECT-1, section 2.1: the pseudo-gradient computation is offloaded to the CPU, which stores the parameters, outer optimizer state and pseudo-gradients).

**Compute.** The outer step is elementwise, $O(N)$ once every $H$ steps: negligible next to $H$ forward and backward passes. **Batch size.** $K$ workers with batch $B$ each see $K B$ sequences per inner step, like data parallelism with batch $K B$, but each worker's *update* uses only $B$. The scaling-law study found DiLoCo's optimal global batch larger than data parallelism's, and more stable as batch grows.

## Build it

`frontierlab/dist/lowcomm.py` simulates $K$ workers in one process: the workers run one after another, which is exact for the algorithm (an all-reduce of a mean is a mean), counts communication instead of timing it, and runs on a laptop. `run(method=...)` trains the course model (`frontierlab.model.LM`) with `"single"` (one worker, batch $B$), `"dp"` ($K$ equal micro-batches with averaged gradients, the same as batch $KB$) or `"diloco"` (inner AdamW per worker, outer Nesterov, `fragments=P` for the streaming schedule without overlap or quantisation). Every arm uses the same inner learning-rate schedule and the same per-worker data streams, so DP and DiLoCo see identical tokens.

The default data is a random sparse Markov chain (64 tokens, 4 possible successors each) instead of Data-v0, for two reasons: it needs no download, and its loss floor is known exactly (its entropy rate, 0.998 nats), so "how far from the floor" is a meaningful number at 100K parameters. `--data-root` switches to Data-v0.

`labs/common/tests/test_dist_lowcomm.py` checks: the outer gradient on a hand example; the Nesterov step against `torch.optim.SGD(nesterov=True)` over six steps; DiLoCo with $H = 1$, inner SGD, $\eta = 1$, $\mu = 0$ equals data-parallel SGD to $10^{-12}$; one worker with $\eta = 1$, $\mu = 0$ equals single-worker training; the fragment schedule synchronises every fragment every $H$ steps; the communication counts (data parallelism sends $H$ times more than DiLoCo, streaming the same total with $1/P$ of the peak); and the Markov chain's computed floor matches the sampled loss of the true chain.

## What the evidence says

- **ESTABLISHED (mechanism, up to about 10B parameters).** Infrequent synchronisation with an outer optimizer. DiLoCo (150M model, 8 workers, $H = 500$, Table 2): perplexity 15.02 against 15.30 for data parallelism with an 8× batch and 16.23 for the single-worker baseline, while communicating 500 times less; 14.72 for 8× more sequential updates, the compute-unconstrained upper bound. Its $H$ ablation: at $H = 1000$ perplexity is only 2.9% worse than at $H = 50$ with 20× less communication. Starting DiLoCo from random initialisation instead of a pretrained checkpoint cost about 0.1 perplexity. Independently reproduced: OpenDiLoCo (Prime Intellect) ran it on two continents and three countries at 90–95% compute utilisation and at 1B parameters; INTELLECT-1 trained a 10B model on 1T tokens with up to 14 concurrent nodes on three continents, 30 compute providers joining and leaving, 83–96% compute utilisation and about 400× less bandwidth than data parallelism (the authors' measurements). That 400× is $H = 100$ inner steps times 4× from sending the outer gradients in int8 instead of FP32 (sections 2.2 and 3.1). torchft (PyTorch) ships `LocalSGD` and `DiLoCo`, which its README marks "currently experimental" (checked 2026-12-20).
- **PUBLICLY DOCUMENTED, with a caveat on baselines.** The scaling-law study (Charles et al., 35M–2.4B swept, 4B and 10B with predicted hyperparameters, $H = 30$) compared against a *tuned* data-parallel baseline: DiLoCo with one replica was slightly better at every size, while $K = 4$ was 2.0% worse at 35M and 0.3% worse at 2.4B, and $K = 8$ 3.9% and 1.1% worse (Table 4). The gap shrinks with model size, and $K = 2$ beat data parallelism at 4B and 10B. The best outer learning rate depended on $K$, not on model size. So "DiLoCo beats data parallelism" is not a general result: it depends on $K$, model size and how well the baseline is tuned.
- **PROMISING.** Streaming DiLoCo (one lab): at 1B parameters and 250B tokens it matched data parallelism's evaluation loss (2.45) while exchanging 11.05 TB instead of 4,418 TB; its compute-utilisation curves for 10B and 100B models are simulations, not runs. The downstream question: one independent study (Acker et al., nanochat) found DiLoCo pretraining competitive on loss but worse on MMLU, GSM8K and HumanEval after mid-training and SFT, and switching to data parallelism for those stages did not recover it. Single paper, small scale, but it is the reason a low-communication run must be judged on downstream evaluations, not on the pretraining loss curve alone.
- **Company claim.** Decoupled DiLoCo (Google DeepMind, blog and paper, 2026-04-23): a 12B model trained across four U.S. regions over 2–5 Gbit/s links, "more than 20 times faster" than conventional synchronisation; in simulation 0.84 Gbit/s needed against 198 Gbit/s for data parallelism across 8 data centres, and 88% against 27% goodput under high failure rates; 64.1% against 64.4% average benchmark accuracy for Gemma 4 models trained this way against data parallelism. None of it is independently reproduced.
- **INFERENCE.** Frontier labs that train across several sites (Gemini 2.5, section 2.3) document *synchronous* data parallelism across data centres; whether production frontier runs use DiLoCo-style rounds is not publicly documented.

## Lab

### Experiment contract

- **Question:** At equal tokens and equal inner steps, does DiLoCo with $K = 4$ reach the held-out loss of synchronous data parallelism on the course model, and at how much less communication? Decision informed: whether the module project's plan may put a low-bandwidth link between data-parallel groups.
- **Hypothesis and status:** DiLoCo with $H = 25$ is within the tolerance below of data parallelism with 25× less communication (published at 60M–10B; PROMISING at this toy scale). $H = 100$ is worse than $H = 25$.
- **Baseline:** data parallelism with $K = 4$ workers at batch 8 each (batch 32), and a single worker at batch 8 for scale.
- **Changed variable:** the synchronisation scheme ($H$, fragments). **Controlled:** model (102,784 parameters), data streams per worker, inner AdamW and its schedule (peak $3 \times 10^{-3}$, warm-up 20, cosine to 10%), 500 inner steps, outer $\eta = 0.7$, $\mu = 0.9$, evaluation batches.
- **Comparison axis:** equal tokens (every multi-worker arm processes $4 \times 8 \times 32$ tokens per inner step) and equal inner steps. Not wall-clock: the workers run sequentially here.
- **Budget:** about 4–5 minutes on a 4-core CPU for 3 seeds × 5 arms; one baseline learning-rate retune (step 4).
- **Metrics and decision rule:** final held-out loss of the global model (32 batches of 8 × 32 tokens per seed), as the paired difference to data parallelism over 3 seeds (mean ± standard error); bytes sent per worker and peak bytes per sync, computed. Pre-stated rule: an arm *matches* data parallelism if its mean difference plus two standard errors is below half of data parallelism's gain over the single worker.
- **Correctness checks:** `pytest labs/common/tests/test_dist_lowcomm.py` passes (the $H = 1$ equivalence above all) and `pytest labs/module-09/lesson-06` passes for your `lab.py` before any number counts.
- **Fallback evidence:** DiLoCo Table 2 and the scaling-law Table 4, labelled.
- **Limits:** 100K parameters on synthetic Markov data; 4 simulated workers on one CPU (no network, no stragglers); the baseline learning rate is retuned once, not swept jointly with the outer optimizer; no downstream evaluation exists at this scale.

**Folder:** [`labs/module-09/lesson-06/`](../../labs/module-09/) · **Time:** about 45 minutes · **Pass check:** `pytest labs/module-09/lesson-06` passes; your table reports paired differences with standard errors and applies the pre-stated rule; your write-up says what step 4 changed.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1 GPU, about 1 GPU-hour (PROJECTED: 5 arms × 3 seeds × 2,000 steps × 4 workers) | `diloco_vs_dp.py --device cuda --data-root labs/common/data/v0 --vocab 8192 --hidden 384 --layers 6 --seq 256 --batch 16 --steps 2000 --H 50 200 --threads 4` on Data-v0. Not run in this build; part of the Module 9 pilot. A real multi-node run (torchft's `DiLoCo` across two nodes with throttled bandwidth) is beyond the course's compute and was not tested |
| Free GPU (Colab or Kaggle) | 1 T4 | the main-path command with `--hidden 256 --layers 4 --steps 1000`; untested |
| Free CPU | laptop; measured 4 min 13 s for the default run on 4 cores | the steps below |

1. **Implement** `outer_gradient`, `nesterov_step`, `fragment_schedule` and `comm_per_worker` in `lab.py`; `pytest labs/module-09/lesson-06` (the last test trains with your functions and compares with the reference).
2. **Prove the corner case.** `pytest labs/common/tests/test_dist_lowcomm.py -k h1`. Then explain in two sentences why the test fails if you set the outer momentum to 0.9.
3. **Run the comparison.**

   ```bash
   python labs/module-09/lesson-06/diloco_vs_dp.py
   ```

   Apply the decision rule to `diloco-H25`, `diloco-H100` and the streaming arm.
4. **Tune the baseline before you believe it.** Data parallelism here has a 4× larger batch than each DiLoCo worker but the same learning rate. Rerun it with a larger one, `--only dp diloco-H25 --lr 6e-3` and `--lr 1.2e-2`, and recompute the comparison against the *best* data-parallel arm. Say whether the conclusion survives, and how it relates to the scaling-law study's tuned baseline.
5. **Communication.** From your table, give the ratio of bytes sent by data parallelism to DiLoCo-H25, and the streaming arm's peak per sync. Then redo the worked example's table for a 7B model on a 25 Gbit/s link with 0.5 s per step.

<details>
<summary>Hint for TODO 3</summary>

Loop over steps 1..steps and, inside, over fragments; fragment p's first synchronisation is at offset (p + 1) * H // P, and it is due whenever the step is at least the offset and (step - offset) is a multiple of H.

</details>

<details>
<summary>What the build's run gave (compare after your write-up)</summary>

Measured 2026-12-20 on the build machine (Linux, 4-core Intel Xeon at 2.10 GHz, Python 3.13, torch 2.16.0+cpu, one torch thread per run). The default run took 4 min 13 s. Loss floor of the chain: 0.9983 nats.

| Arm | Held-out loss (mean ± sd over 3 seeds) | Syncs | MB sent per worker (FP32) | Peak MB per sync | Paired difference to dp (mean ± sem) |
|---|---|---|---|---|---|
| single | 1.0357 ± 0.0164 | 0 | 0 | 0 | +0.0163 ± 0.0001 |
| dp | 1.0195 ± 0.0166 | 500 | 308.35 | 0.617 | — |
| diloco-H25 | 1.0117 ± 0.0157 | 20 | 12.33 | 0.617 | −0.0078 ± 0.0005 |
| diloco-H100 | 1.0163 ± 0.0153 | 5 | 3.08 | 0.617 | −0.0031 ± 0.0008 |
| stream-H25-P5 | 1.0108 ± 0.0149 | 100 | 12.33 | 0.123 | −0.0087 ± 0.0012 |

The seed standard deviations are large because each seed has its own evaluation set; the paired differences remove that shared variance. Half of data parallelism's gain over one worker is 0.0082, and every DiLoCo arm's mean difference plus two standard errors is below it (H25: −0.0068; H100: −0.0015; streaming: −0.0063), so all three *match* by the pre-stated rule, at 25×, 100× and 25× less traffic (the streaming arm with a fifth of the peak). $H = 100$ is worse than $H = 25$, as hypothesised.

Step 4: data parallelism at peak learning rate $6 \times 10^{-3}$ reached 1.0175 and at $1.2 \times 10^{-2}$ 1.0173 (DiLoCo-H25 in the same runs: 1.0140 and 1.0135). Against the best data-parallel arm (1.0173), DiLoCo-H25 at its original learning rate (1.0117) is still lower, but by 0.0056 instead of 0.0078: more than a quarter of the apparent advantage was an under-tuned baseline. A write-up that reported the first table alone would have overstated the result.

What a write-up should say. At this toy scale, with $K = 4$ and equal tokens, DiLoCo matched a once-retuned data-parallel baseline while sending 25 times fewer bytes, and $H$ trades quality for traffic as the DiLoCo ablation describes. That is consistent with DiLoCo's Table 2 and is *not* evidence about the scaling-law study's finding that $K = 4$ trails a fully tuned baseline by 0.3–2%: this lab tuned one learning rate and nothing else, used 100K parameters on synthetic data, and has no downstream evaluation, which is where the nanochat study saw the damage. The comparison is on tokens, not on time; the time saving comes only from the network, which this lab does not have.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-09/lesson-06/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-09/lesson-06`.

</details>

## Common mistakes

- **Getting the sign of the outer gradient wrong.** $\Delta = \theta - \bar\theta_k$ points back to where the round started; the outer optimizer subtracts it. Using $\bar\theta_k - \theta$ with a subtracting optimizer undoes the workers' progress.
- **Resetting the inner optimizer every round.** DiLoCo keeps each worker's AdamW state across rounds; resetting it restarts the moment estimates every $H$ steps.
- **Comparing against an untuned baseline.** Data parallelism with $K$ times the batch needs its own learning rate. The lab's step 4 removes more than a quarter of the apparent gain; the scaling-law study's tuned baseline reverses the sign for $K = 4$ at small sizes.
- **Counting syncs instead of bytes, or total bytes instead of peak.** Streaming DiLoCo sends the same total as DiLoCo; what it reduces is the peak the link must absorb at once.
- **Judging the run on the pretraining loss alone.** The one independent downstream study found losses competitive and post-trained capabilities worse.
- **Quoting "500× less communication" without its $H$.** It is DiLoCo's $H = 500$ against per-step all-reduce; the factor is $H$ (times any compression), not a property of the method.

## References

- A. Douillard et al., *DiLoCo: Distributed Low-Communication Training of Language Models*, Algorithm 1, Table 2, sections on outer optimizers and $H$. https://arxiv.org/abs/2311.08105
- A. Douillard et al., *Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch*. https://arxiv.org/abs/2501.18512
- Z. Charles et al., *Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo*, Table 4. https://arxiv.org/abs/2503.09799
- S. Jaghouar, J. M. Ong, J. Hagemann, *OpenDiLoCo: An Open-Source Framework for Globally Distributed Low-Communication Training*. https://arxiv.org/abs/2407.07852
- S. Jaghouar et al., *INTELLECT-1 Technical Report*. https://arxiv.org/abs/2412.01152
- A. Douillard et al., *Decoupled DiLoCo for Resilient Distributed Pre-training*. https://arxiv.org/abs/2604.21428 ; Google DeepMind blog, 2026-04-23. https://deepmind.google/blog/decoupled-diloco/
- A. Acker et al., *What happens when nanochat meets DiLoCo?* https://arxiv.org/abs/2511.13761
- pytorch/torchft, README (LocalSGD, DiLoCo; experimental). https://github.com/pytorch/torchft
- H. B. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*. https://arxiv.org/abs/1602.05629
- S. U. Stich, *Local SGD Converges Fast and Communicates Little*. https://arxiv.org/abs/1805.09767
- Shared code: `labs/common/frontierlab/dist/lowcomm.py`; tests `labs/common/tests/test_dist_lowcomm.py`.

## Next

The [Module 9 project](../../projects/module-09-infrastructure-plan.md): if your plan spans more than one site, state the link bandwidth and use this lesson's table to decide between synchronous data parallelism and DiLoCo-style rounds between sites.
