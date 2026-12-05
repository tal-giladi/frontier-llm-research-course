---
id: "07.6"
module: 7
minutes: 35
practice_minutes: 45
prerequisites: ["07.1", "07.2"]
objectives:
  - Show, by hand and in a unit test, why Newton–Schulz on FSDP row shards is not Muon's update, and compute what the gather-and-scatter workaround costs per optimizer step.
  - Compare the Shard, Owned and BlockShard placements by optimizer-step communication, per-rank memory and load balance.
  - Assign whole matrices to ranks with longest-processing-time first, state Graham's bound, and say when there are too few matrices for ownership to balance.
  - Explain why block-quantised FP8 all-gathers want block-aligned shards, and check the memory arithmetic of a published 1T-parameter Muon run.
volatility: implementation
sources:
  - title: "PyTorch blog — TorchTitan update: new SOTA models, performance at scale, TitanRL (FlexShard: Owned and BlockShard placements, distributed Muon, FP8 all-gathers), 2026-10-22"
    url: https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/
  - title: "PyTorch blog (EUROPA consortium) — Training a 1T-Parameter MoE on EU Public Infrastructure with PyTorch and TorchTitan, 2026-11-12"
    url: https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
  - title: "Yandex — AliceAI-Foundation-80B-A3B technical report (section 4.2.2: distributed Muon)"
    url: https://arxiv.org/abs/2611.34529
  - title: "meta-pytorch/flex_shard — FlexShard repository (placement table; experimental API)"
    url: https://github.com/meta-pytorch/flex_shard
last_verified: "2026-11-29"
---

# 07.6 · Sharding Muon: who owns which matrix

ZeRO and FSDP shard a model by cutting every tensor into $W$ even, flat pieces, one per data-parallel rank. That is harmless for AdamW, whose update is elementwise, but Muon orthogonalises a whole matrix at once, so a rank holding a slice of every matrix either computes the wrong update or has to gather each matrix before every optimizer step. This lesson shows the error by hand, counts what the gather costs, and builds the fix that TorchTitan, the EUROPA 1T run and Yandex's AliceAI all shipped independently: decide *which rank owns which whole matrix*, balance the owners with longest-processing-time first, and align shards to FP8 quantisation blocks. Everything runs on a CPU in seconds; the published numbers come from 256 to 1,536 GPUs.

> [!TIP]
> **Refresher.** This lesson assumes Muon and Newton–Schulz (lesson 07.1) and the ZeRO stages. If you want to revisit them from the beginning, the parent course covers them step by step:
> [Muon: orthogonalized momentum for weight matrices (LLM Research Engineer 03.5)](https://tal-giladi.github.io/llm-research-engineer-course/#/lessons/module-03/lesson-05) and
> [ZeRO & FSDP (LLM Research Engineer 09.2)](https://tal-giladi.github.io/llm-research-engineer-course/#/lessons/module-09/lesson-02).
> Lesson 09.1 of this course returns to ZeRO inside full parallelism layouts.

## Why this matters at a frontier lab

Muon now pretrains frontier-scale models (Kimi K2 and K3, DeepSeek-V4, the 951.9B EUROPA MoE; lesson 07.1). At that scale every model is sharded, and the sharding was designed for AdamW. If the placement fights the optimizer, the optimizer step becomes one of the slowest parts of every training step: TorchTitan reports an optimizer step up to 79% shorter once Muon's matrices are placed for it, and Yandex reports that ownership "approximately halves optimizer-step time" in its final run (both company claims, below). When you propose Muon for a sharded run, a reviewer will ask what the optimizer step costs on the real layout, and "the FLOPs are small" (07.1) is not the answer: the gather is.

## The idea

### AdamW does not care how you cut a matrix, Muon does

ZeRO splits every tensor into $W$ flat, equal pieces. AdamW's update is **elementwise**: the new $\theta_i$ depends only on $g_i$, $m_i$ and $v_i$, so a rank can update any slice of numbers without seeing the rest.

Muon's update is not elementwise. Newton–Schulz orthogonalises the momentum-blended update $U$ of a whole matrix, so every output entry depends on **every** entry of $U$. Under FSDP, rank $w$ holds only rows $w\cdot m/W \ldots (w{+}1)\cdot m/W$ of each matrix. If each rank orthogonalises its own rows, the result is wrong. If the ranks first gather the matrix, they pay communication AdamW never needed.

The fix is to change the placement: instead of a slice of every matrix, give each rank **a set of whole matrices**. That rank runs Newton–Schulz on its matrices locally, with no communication. It is still the ZeRO idea (each rank stores and updates only its part of the optimizer state), but the parts are cut along matrix boundaries rather than at even byte offsets.

### Shard-wise Newton–Schulz is not Newton–Schulz

Let $U \in \mathbb{R}^{m\times n}$ have reduced SVD $U = A\,\Sigma\,B^\top$ ($A$: $m\times r$ left singular vectors, $\Sigma$: $r\times r$ singular values, $B$: $n\times r$ right singular vectors, $r = \min(m,n)$). Exact Muon uses $O = A B^\top$; Newton–Schulz approximates it. Stack $U$ from two row blocks, one per rank, $U = \begin{bmatrix} U_0 \\ U_1 \end{bmatrix}$. Orthogonalising each block on its own gives

$$
\tilde O = \begin{bmatrix} \operatorname{orth}(U_0) \\ \operatorname{orth}(U_1) \end{bmatrix}, \qquad \operatorname{orth}(X) = A_X B_X^\top .
$$

Each block of $\tilde O$ has orthonormal rows on its own, but nothing makes a row of the first block orthogonal to a row of the second, so in general $\tilde O \tilde O^\top \ne I$ and $\tilde O \ne O$.

**What the workaround costs.** To get $O$ right under row shards, every rank sends its rows to one *owner* rank (a gather), the owner runs Newton–Schulz, and sends each rank its rows of $O$ back (a scatter). The owner already holds $1/W$ of the rows, so per matrix

$$
\text{elements moved per optimizer step} = 2\cdot\frac{W-1}{W}\cdot mn,
$$

which, summed over all Muon matrices, approaches $2P_{\text{Muon}}$ elements per step on top of FSDP's usual traffic. AdamW pays none of it.

### Three placements

FlexShard ([repository](https://github.com/meta-pytorch/flex_shard), integrated into TorchTitan) names the options. Its README calls the owned placement `BucketedOwned`; the TorchTitan post calls it `Owned`.

| Placement | What each rank stores | Muon's optimizer step | Good for |
|---|---|---|---|
| **Shard** (FSDP2's `Shard(0)`) | about $1/W$ of the rows of *every* matrix | gather → Newton–Schulz → scatter, $2\frac{W-1}{W}mn$ elements per matrix | elementwise optimizers (AdamW) |
| **Owned** | *whole* matrices, about $1/W$ of them | local, **zero** communication | Muon and other matrix optimizers |
| **BlockShard** | whole blocks of rows (for example 128-row tiles) | local per block | block-quantised (FP8) all-gathers |

Forward and backward still need the full weights on every rank. With Owned, the all-gather before a layer becomes, in effect, a broadcast from each matrix's owner, and the gradient is *reduced* to the owner instead of reduce-scattered. Those collectives exist under both placements and move about the same bytes. The saving is the extra gather and scatter inside the optimizer step, and with it the wait for the slowest matrix.

Owned has two costs of its own: memory is no longer exactly $1/W$ per rank (the owner of a $3072\times768$ MLP matrix stores more than the owner of a $768\times768$ projection), and the optimizer step finishes only when the busiest rank finishes. That second cost is a scheduling problem.

### Who owns which matrix: longest-processing-time first

Matrix $j$ costs $c_j = k\,(4r_j^2 s_j + 2r_j^3)$ FLOPs of Newton–Schulz ($k$ steps, $r_j = \min$, $s_j = \max$ of its shape; `frontierlab.optim.cost.ns_flops` from 07.1). We want an assignment of matrices to $W$ ranks with the smallest largest per-rank total, the **makespan**. Finding the best assignment is NP-hard, but a greedy rule is close:

**LPT (longest processing time first):** sort the matrices from most to least expensive, then give each to the rank whose total is currently smallest.

Graham (1969) proved that LPT's makespan is at most $\left(\tfrac43 - \tfrac1{3W}\right)$ times the optimum. Yandex's AliceAI report uses this rule for distributed Muon: "units are sorted from most to least expensive and assigned to the least-loaded compute groups" (section 4.2.2).

**Too few matrices.** Ownership needs many more matrices than ranks. A dense model has only seven Muon matrices per layer (Baseline-0: 84 in total). An MoE has one matrix per expert per projection; the 951.9B EUROPA model has 384 routed experts per layer. That is why "whole-expert ownership" works at 1T scale. The few dense matrices (attention projections) are still the most expensive single items: EUROPA gathered them to an owner and overlapped that traffic with each rank's expert Newton–Schulz.

### BlockShard: keep a quantisation block on one rank

FP8 training recipes quantise weights in blocks, each with one scale computed from the block's largest absolute value (Module 8). Gathering weights in FP8 instead of BF16 halves the all-gather bytes, but only if each rank can quantise its own shard, which requires that no block straddles two ranks. Aligning shard boundaries to blocks guarantees that, at the price of less even memory — the same balance-versus-alignment trade as Owned.

## Worked example

### The shear, by hand

Take $U = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ on $W = 2$ ranks, one row each.

- *Exact.* $U$ is a shear. Its orthogonal polar factor is a rotation with $\tan\varphi = 1/2$: $O = \frac{1}{\sqrt5}\begin{bmatrix} 2 & 1 \\ -1 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.894 & 0.447 \\ -0.447 & 0.894 \end{bmatrix}$. The rows have length 1 and dot product $(2\cdot(-1) + 1\cdot 2)/5 = 0$.
- *Shard-wise.* A $1\times n$ matrix has a single singular direction, so $\operatorname{orth}$ only normalises the row. Rank 0 gets $[1, 1]/\sqrt2 = [0.707, 0.707]$ and rank 1 gets $[0, 1]$. Their dot product is $0.707$: 45° apart, not 90°. The update has been distorted, not just rounded.

### LPT, by hand

Costs $[4, 7, 4, 5]$ in the order the model lists them, $W = 2$.

- *Round-robin* (matrix $i$ to rank $i \bmod 2$): rank 0 gets $4+4 = 8$, rank 1 gets $7+5 = 12$. Makespan 12, imbalance $\max/\text{mean} = 12/10 = 1.2$.
- *LPT:* sorted $7, 5, 4, 4$. 7 to rank 0, 5 to rank 1, the first 4 to the less-loaded rank 1 (9), the second 4 to rank 0 since $7 < 9$ (11). Makespan 11. No split of these four beats 11/9, so LPT is optimal here.

**When LPT is not optimal.** Costs $[3, 3, 2, 2, 2]$ on $W = 2$: LPT gives $3+2+2 = 7$ against $3+2 = 5$; the optimum is $3+3 = 6$ against $2+2+2 = 6$. The ratio $7/6$ is exactly Graham's bound for $W = 2$ ($\tfrac43 - \tfrac16$), so the bound cannot be improved.

### Block alignment, by hand

A weight with 512 rows, 128-row blocks (4 blocks), $W = 3$.

- *Even split* (FSDP): 171, 171 and 170 rows; boundaries at rows 171 and 342. Row 171 is inside block 1 (rows 128–255) and row 342 inside block 2 (rows 256–383), so **2 of the 4 blocks are cut**. Each cut block needs an extra collective to combine partial maxima before quantising, or the weights go out in BF16.
- *Block-aligned:* whole blocks dealt 2 + 1 + 1, giving 256, 128 and 128 rows. No block is cut, but rank 0 stores $256/170.7 = 1.5\times$ the average.

### The memory arithmetic of the 1T run (our arithmetic)

- *Optimizer state.* Muon keeps one fp32 buffer per parameter, AdamW two. With 99.5% of $P = 951.9$B on Muon, the state is $(0.995\cdot 4 + 0.005\cdot 8)\,P \approx 3.83$ TB, **≈ 10.0 GB per rank** over 384-way sharding. All-AdamW would need $8P/384 \approx$ **19.8 GB**. The post says removing the second state was "instrumental" in fitting 65,536-token sequences.
- *Activations.* With activation checkpointing (keep each layer's input, recompute the inside in backward), the stored layer inputs alone are $74 \times 65{,}536 \times 6{,}144 \times 2$ bytes $\approx 55.5$ GiB per GPU in bf16. That does not fit next to the weights in 96 GB of HBM, so they are copied to the Grace CPU's memory after the forward pass and brought back one layer before they are needed (+37% throughput, per the post).

## Shapes and cost

| Object | Shape | dtype | Where |
|---|---|---|---|
| a Muon matrix, its gradient and its momentum | $(m_j, n_j)$; whole on its owner under Owned, about $m_j/W$ rows on every rank under Shard | weights bf16 or fp32, momentum fp32 | owner GPU (or that GPU's host memory, with offload) |
| update fed to Newton–Schulz | $(m_j, n_j)$ | bf16 inside the iteration (07.1) | owner GPU |
| owner table | one integer per matrix, fixed before training | int | every rank (the same table) |
| FP8 weight tile and its scale | $128\times128$ tile, one scale per tile | fp8 values, fp32 scale | must sit on one rank |

Side by side:

| | FSDP row shard + gather/scatter | Owned (whole matrices) |
|---|---|---|
| Optimizer-step communication (Muon) | $\approx 2\frac{W-1}{W}$ of every matrix | 0 |
| Per-rank memory | exactly $\approx 1/W$ | depends on which matrices a rank owns |
| Load balance of the optimizer step | even, but everyone waits for every gather | needs a schedule (LPT); fails when there are fewer matrices than ranks |
| Correct for AdamW | yes | yes |
| Needs a new library or placement | no | yes (FlexShard, Megatron, custom code) |

**Keep plain row sharding** when the optimizer is elementwise (AdamW, SGD): ownership buys nothing. Keep it, too, when a dense model has far fewer matrices than ranks, so ownership would leave GPUs idle, and when per-rank memory must be exactly even because you are at the edge of HBM. For Muon on an MoE, ownership is the documented choice.

## Build it

`labs/common/frontierlab/optim/sharding.py` reuses `newton_schulz` from `muon.py` and `ns_flops` from `cost.py` unchanged. Like the rest of the CPU labs, it is a single-process simulation: ranks are list indices, and communication is counted, not performed.

- `even_bounds(n, W)`: FSDP's even row split.
- `shardwise_newton_schulz(G, W)`: the wrong way. `gather_scatter_newton_schulz(G, W)`: the correct, communicating way; returns the result and the elements moved.
- `round_robin_assign`, `lpt_assign`, `rank_loads`, `imbalance`, `newton_schulz_costs`: the scheduling.
- `owned_muon_orthogonalize(updates, owners, W)`: each rank orthogonalises only the matrices it owns.
- `optimizer_step_comm_elements(shapes, W, "shard" | "owned")`: the communication formula, and 0 under ownership.
- `block_aligned_bounds(rows, W, block)` and `blocks_split_by_shards(bounds, block)`: BlockShard.

Correctness checks (`labs/common/tests/test_optim_sharding.py`, 8 tests, all passing): the three hand examples exactly; LPT within Graham's bound of a brute-force optimum on 50 random cases; two **reduction tests** showing that gather-and-scatter and Owned give bit-for-bit the same tensors as single-process `newton_schulz` (in bf16 too). That is the point of the design: placement changes where the work runs, never the result.

## What the evidence says

- **The shard-wise error — ESTABLISHED (mathematics).** Shown above by hand and in the tests. Yandex's report states it directly: "Applying Newton–Schulz independently to FSDP shards is not equivalent to orthogonalizing the full matrix."
- **TorchTitan + FlexShard — PUBLICLY DOCUMENTED, company claim** ([PyTorch blog, 2026-10-22](https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/)): Muon parameters are sharded with `Owned` and `BlockShard`, "eliminating the need for All Gather collectives before performing the optimizer update"; the optimizer step is up to **79% shorter** than an FSDP-only implementation on DeepSeek-V3 at 256 H100s. Block-aligned FP8 all-gathers give up to **20% faster end-to-end steps** on Llama 3 405B at 256 H100s (about 50% less all-gather volume).
- **EUROPA 1T MoE — PUBLICLY DOCUMENTED, consortium claim** (Domyn, Fraunhofer IAIS/IIS; [PyTorch blog, 2026-11-12](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)): 951.9B total / 32.8B active parameters, 74 layers, 384 routed experts (top-8), 65,536-token sequences, 4 replicas of 384 GH200 GPUs with 384-way FSDP and 4-way expert parallelism inside each node (lesson 09.1 works through this layout). Muon handles every matrix except the router and embeddings, about 99.5% of the parameters; experts are sharded by whole expert, and the fixes were upstreamed to TorchTitan and PyTorch. Moving Newton–Schulz from the Grace CPU to the GPU, with the parameters still offloaded, cut the optimizer step from **41.7 s to 2.2 s** and raised throughput from 441 to 597 tokens/s per GPU.
- **A debugging lesson from the same run.** PyTorch's CUDA caching allocator keeps a **separate pool per CUDA stream**, and memory freed on one stream is reused only by that stream. FSDP runs its communication on side streams; at peak the side-stream pools held 27.3 GiB with only 6.4 GiB in use, so the compute stream could not find a 4 GiB block although 20+ GiB was free. Running the all-gather setup on the compute stream (FSDP2's `unshard_async_op`, being made public in PyTorch #202343) brought peak reserved memory from 88.1 to 74.6 GiB.
- **Yandex AliceAI-Foundation-80B-A3B — PUBLICLY DOCUMENTED, company claim** ([arXiv 2611.34529](https://arxiv.org/abs/2611.34529), section 4.2.2): an independent implementation under FSDP. MoE tensors are split along the expert axis, each matrix gets an owner GPU by LPT, and Newton–Schulz for one stage overlaps with gathering the next; this "approximately halves optimizer-step time in the final training run".
- **Whole-matrix ownership for matrix optimizers at scale — REASONABLE INDUSTRY PRACTICE.** Megatron Core's layer-wise distributed optimizer, TorchTitan/FlexShard and Yandex's implementation are three independent versions. Kimi K3's peer-to-peer fetch of owned matrices (lesson 07.1) is a fourth design aimed at the same gather. **INFERENCE:** that it becomes the default placement in general-purpose FSDP; FlexShard's own README still calls the library experimental.

## Lab

**Folder:** [`labs/module-07/lesson-06/`](../../labs/module-07/) · **Time:** about 45 minutes · **Pass check:** `pytest labs/module-07/lesson-06` passes; `owned_costs.py` runs; your notes answer the three questions in step 3 with numbers from its output.

Everything runs on one CPU in seconds (0 GPU-hours). The real effect needs a multi-node FSDP job with Muon; the published numbers come from 256 H100s (TorchTitan) and 1,536 GH200s (EUROPA).

### Steps

1. **Implement** `shardwise_newton_schulz`, `lpt_assign`, `rank_loads`, `optimizer_step_comm_elements`, `block_aligned_bounds` and `blocks_split_by_shards` in `lab.py` (TODOs 1–6); run `pytest labs/module-07/lesson-06`.
2. **Run** `python labs/module-07/lesson-06/owned_costs.py`. For the Muon matrices of `pilot-30m`, Baseline-0 and one 64-expert MoE layer, it prints the load imbalance (max/mean Newton–Schulz FLOPs per rank) under round-robin and LPT, and the elements Muon's optimizer step moves under Shard and Owned, for $W$ from 2 to 256; then it checks that Owned on the toy model is bit-identical to single-process Newton–Schulz.
3. **Read it.** (a) From which $W$ does LPT stop balancing Baseline-0, and what sets the floor? (b) Why does the MoE layer balance better than Baseline-0 at $W = 32$ but not at $W = 64$? (c) How close is "shard: elements moved" to $2\times$ the Muon elements, and from which $W$?

Measured in this build (free CPU: Windows 11, 16-thread laptop, torch 2.14.1+cpu, 2026-12-05; tests 14 s, script 16 s):

```text
pilot-30m: 70 Muon matrices, 31.5M elements, 379.2 GFLOP of Newton-Schulz per step
   W  round-robin    LPT  shard: elements moved  owned
   2        1.000  1.000                31.5 M      0
   8        1.196  1.005                55.1 M      0
  32        1.657  1.133                60.9 M      0
  64        3.172  1.586                61.9 M      0
 256        6.343  6.343                62.7 M      0

baseline0: 84 Muon matrices, 96.7M elements, 1713.3 GFLOP of Newton-Schulz per step
   W  round-robin    LPT  shard: elements moved  owned
   2        1.000  1.000                96.7 M      0
   8        1.259  1.008               169.3 M      0
  32        1.432  1.410               187.4 M      0
  64        2.820  1.410               190.4 M      0
 256        5.640  5.640               192.7 M      0

MoE layer (64 experts, C=1024, expert I=512): 196 Muon matrices, 104.9M elements, 1417.3 GFLOP of Newton-Schulz per step
   W  round-robin    LPT  shard: elements moved  owned
   2        1.000  1.000               104.9 M      0
   8        1.091  1.015               183.5 M      0
  32        1.636  1.061               203.2 M      0
  64        2.364  1.455               206.4 M      0
 256        5.818  5.818               208.9 M      0

toy, 3 ranks owning [8, 8, 12] matrices: identical to single-process Newton-Schulz: True
```

<details>
<summary>Hint for TODO 2</summary>

A min-heap of `(load, rank)` pairs gives "least-loaded rank, lowest id on ties" for free: `heapq.heappop` returns the smallest tuple. Visit items in `sorted(range(len(costs)), key=lambda i: (-costs[i], i))`.

</details>

<details>
<summary>Hint for step 3</summary>

Baseline-0's 36 MLP matrices ($2816\times768$) cost 37.7 GFLOP each, far more than the attention matrices. On 32 ranks, four ranks must hold two of them: 75.4 GFLOP against a mean of $1713.3/32 = 53.5$, so 1.41 is the floor for any schedule. On 64 ranks one MLP matrix alone (37.7) is 1.41 times the mean (26.8). In the MoE layer, the four $1024\times1024$ attention matrices are the largest items; once the mean per rank drops below one of them, they set the floor (1.455 at $W = 64$). That is why EUROPA owned the experts and gathered the dense matrices separately.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-07/lesson-06/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-07/lesson-06`.

</details>

### Exercise: assign the experts

An MoE layer has 6 expert matrices with Newton–Schulz costs $[9, 8, 6, 5, 4, 4]$ (arbitrary units) and $W = 3$ ranks. **(a)** Assign them with LPT; give each rank's load and the imbalance. **(b)** What is the best possible makespan? **(c)** Under row sharding with gather-and-scatter, what fraction of each matrix crosses the network in the optimizer step?

<details>
<summary>Hint</summary>

The list is already sorted. For (b), the total is 36, so no schedule beats $36/3 = 12$; check whether 12 is reachable. For (c), use $2\frac{W-1}{W}$.

</details>

<details>
<summary>Solution</summary>

**(a)** $9 \to r_0$ (9), $8 \to r_1$ (8), $6 \to r_2$ (6), $5 \to r_2$ (11), $4 \to r_1$ (12), the last $4 \to r_0$ (13). Loads $13, 12, 11$, mean 12, imbalance $13/12 \approx 1.083$.

**(b)** The rank holding 9 would need exactly 3 more to reach 12, and there is no 3, so 12 is impossible; LPT's 13 is optimal. Graham's bound for $W = 3$ is $\tfrac43 - \tfrac19 = \tfrac{11}{9}$, so LPT could never be worse than $12 \cdot 11/9 \approx 14.7$ here.

**(c)** $2\cdot\frac23 = \frac43$ of each matrix's elements — more than the matrix itself, because two thirds of it travels to the owner and two thirds of the result travels back. Under Owned, none of it does.

</details>

### Debugging exercise

A colleague adds Muon to an FSDP job and, to avoid communication, calls `newton_schulz` on each rank's local shard of every matrix. Training runs and the loss goes down, but it is clearly worse than a single-GPU Muon run at the same step count, and the gap grows from 8 to 32 GPUs. What is wrong, and how do you prove it in a unit test?

<details>
<summary>Answer</summary>

Each rank orthogonalises only its rows. The stacked update has orthonormal rows within each shard but not across shards, so it is not Muon's step. With more GPUs each shard has fewer rows, and the update approaches "normalise each small group of rows", which is why the gap grows with $W$. The test: `shardwise_newton_schulz(G, W)` differs from `newton_schulz(G)`, while `owned_muon_orthogonalize` equals it bit for bit, as `test_optim_sharding.py` checks. The fix is to gather to an owner, or to use an Owned placement.

</details>

## Common mistakes

- **Applying Newton–Schulz to FSDP shards.** It silently changes the optimizer; the loss still goes down, so nothing crashes.
- **Assigning owners round-robin.** Matrix costs differ by large factors, and the step waits for the busiest rank. Use the Newton–Schulz FLOPs as costs, and LPT.
- **Expecting ownership to cut forward/backward traffic.** It does not: weights still reach every rank for compute. Only the optimizer-step gather and scatter disappear.
- **More ranks than matrices.** Some ranks idle and no schedule can fix it (Baseline-0 at $W = 256$). Own experts, gather the few dense matrices.
- **Reading "free memory" from `nvidia-smi` when the allocator is per stream.** Memory cached by a side stream cannot serve the compute stream. Inspect the allocator's per-stream state (a memory snapshot) before you conclude there is fragmentation.

## References

- PyTorch team, *TorchTitan update: new SOTA models, performance at scale, TitanRL* (2026-10-22): read the FlexShard section (placements, Muon, FP8 all-gathers); skim the rest unless you use TorchTitan. https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/
- EUROPA consortium, *Training a 1T-Parameter MoE on EU Public Infrastructure with PyTorch and TorchTitan* (2026-11-12): read all of it; every section is a memory or communication argument you can check with this lesson's arithmetic. https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/
- Yandex, *AliceAI-Foundation-80B-A3B* technical report: section 4.2.2 (distributed Muon) only. https://arxiv.org/abs/2611.34529
- meta-pytorch, *FlexShard*: skim the placement table; the API is experimental and will change. https://github.com/meta-pytorch/flex_shard
- R. L. Graham, *Bounds on multiprocessing timing anomalies*, SIAM Journal on Applied Mathematics 17(2), 1969 (the $\tfrac43 - \tfrac1{3W}$ bound for LPT).
- Shared code: `labs/common/frontierlab/optim/sharding.py`, `muon.py`, `cost.py`.

## Next

The module project: [Optimizer decision report](../../projects/module-07-optimizer-decision.md). Then Module 8: [08.1 · Number formats and scaling](../module-08/lesson-01.md).
