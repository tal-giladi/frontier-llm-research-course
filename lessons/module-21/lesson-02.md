---
id: "21.2"
module: 21
minutes: 40
practice_minutes: 60
prerequisites: ["21.1", "02.1", "02.4"]
objectives:
  - Walk through Liger Kernel's `liger_cross_entropy_kernel` (v0.8.6) and explain each stage — the int64 row offset, the early return for ignored rows, the online max and sum, the in-place gradient, the global non-ignore count — with the math behind it.
  - Say what each optional feature (z-loss, label smoothing, soft-capping, class weights, token accuracy) adds to the forward pass and to the gradient, and how the kernel's constexpr flags remove the parts not in use.
  - Explain how the fused linear cross-entropy reuses the same kernel on chunks of rows, and compute its chunk size and the memory it bounds.
  - Answer reading questions about a kernel as code — which addresses a program reads, how many HBM bytes the kernel moves, what it writes in place — and check the answers against a float64 reference run in the interpreter.
volatility: implementation
sources:
  - title: "Liger Kernel v0.8.6 (release 2026-12-04) — src/liger_kernel/ops/cross_entropy.py"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py
  - title: "Liger Kernel v0.8.6 — src/liger_kernel/ops/fused_linear_cross_entropy.py"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/fused_linear_cross_entropy.py
  - title: "Liger Kernel v0.8.6 — src/liger_kernel/ops/utils.py (element_mul_kernel, target_nll)"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/utils.py
  - title: "Hsu et al. — Liger Kernel: Efficient Triton Kernels for LLM Training"
    url: https://arxiv.org/abs/2410.10989
  - title: "Milakov, Gimelshein — Online normalizer calculation for softmax (Algorithm 3)"
    url: https://arxiv.org/abs/1805.02867
  - title: "Chowdhery et al. — PaLM (training setup, 'Loss function' paragraph: z-loss on the softmax normaliser)"
    url: https://arxiv.org/abs/2204.02311
  - title: "Gemma Team — Gemma 2: Improving Open Language Models at a Practical Size (logit soft-capping)"
    url: https://arxiv.org/abs/2408.00118
last_verified: "2026-12-05"
---

# 21.2 · Reading a production kernel: Liger's cross-entropy

The cross-entropy kernel in Liger Kernel is the most widely copied Triton kernel in LLM training code, and it is the one a research engineer is most likely to need to change: every new loss term lands there. This lesson reads it at a pinned release, v0.8.6 (2026-12-04), stage by stage, connects every line to the math of parent course lesson 08.5, and has you answer reading questions about it as code, checked against a clean course-owned kernel of the same shape that runs on your CPU.

## Why this matters at a frontier lab

At large vocabularies the loss is one of the biggest memory and bandwidth items of a training step (lesson 02.2 measured Baseline-0's logits at 4 GiB in fp32 at $B = 32$). Fused kernels like Liger's remove most of that traffic, so they end up in the training stack. Then a paper proposes z-loss, a logit cap, or a new token weighting, and the change has to go *into* the fused kernel, because unfusing it gives the memory back. Before you can change it safely you must be able to read it: what each program does, where the gradient goes, which numbers are global and which are per row. Reading production code at a fixed tag, rather than a blog summary of it, is the habit this lesson builds.

## The idea

### The math the kernel implements

For one row of logits $x \in \mathbb{R}^V$ (one token position, $V$ the vocabulary size) with target class $y$:

$$\text{lse} = \log \sum_{j=1}^{V} e^{x_j}, \qquad \ell = \text{lse} - x_y, \qquad \frac{\partial \ell}{\partial x_j} = \text{softmax}(x)_j - [j = y]$$

With reduction "mean" over the $n$ rows whose target is not `ignore_index`, the loss is $\frac{1}{n}\sum \ell_i$ and every gradient row is divided by $n$. Parent course lesson 08.5 derived these and computed lse online; the kernel is that derivation, written per program.

### Stage by stage (line numbers at tag v0.8.6)

Open [`cross_entropy.py` at v0.8.6](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py) next to this section.

1. **Signature (lines 31–61).** Pointers `X_ptr` (the logits, shape $(BT, V)$), `Y_ptr` (targets), `weight_ptr` (optional class weights), `loss_ptr`, `z_loss_ptr`, `token_accuracy_ptr`, `predicted_tokens_ptr`; their strides; runtime scalars `n_cols` ($V$), `n_non_ignore`, `sum_non_ignore_weight`, `weight_sum`, `ignore_index`, `softcap`; and compile-time constants (`tl.constexpr`) `lse_square_scale`, `label_smoothing`, `reduction`, `RETURN_Z_LOSS`, `RETURN_TOKEN_ACCURACY`, `RETURN_PREDICTED_TOKENS`, `BLOCK_SIZE`, `HAS_WEIGHT`, `HAS_SOFTCAPPING`, `HAS_GRADIENTS`. Every constexpr flag compiles a separate kernel in which the `if FLAG:` branches that are off simply do not exist, so unused features cost nothing at run time.
2. **One program per row, int64 (line 96).** `program_id = tl.program_id(0).to(tl.int64)`. The comment cites Triton issue 1058: `program_id * X_stride` in int32 overflows once $BT \cdot V > 2^{31}$. The launcher (line 442) uses grid `(n_rows,)`.
3. **Target first, early return (lines 98–119).** Load $y$; if it equals `ignore_index`, write zeros over the row (only when gradients are needed: line 108's comment says preserving X otherwise avoids mutating the caller's logits), set accuracy outputs, and `return`. The loss buffer was zero-initialised by the launcher (line 394), so nothing is stored.
4. **First pass: online max and sum (lines 141–197).** Loop over the row in blocks of `BLOCK_SIZE`, load with `mask=X_offsets < n_cols, other=float("-inf")` and cast to fp32, then update the running max $m$ and the running sum $d$ (Milakov and Gimelshein, Algorithm 3):

   $$m' = \max(m, \max_j x_j), \qquad d' = d \cdot e^{m - m'} + \sum_j e^{x_j - m'}, \qquad \text{lse} = m + \log d$$

   It also keeps `d_others`, the same sum without the target term (line 191), used later for precision, and the label-smoothing sum `scaled_x_sum` (lines 180–186). Exponentials are written as `tl.exp2(x * LOG2_E)` (line 28's comment: it emits the hardware `ex2.approx` instruction). Two loads of the row in total: one here, one in the second pass.
5. **Second pass: the gradient, in place (lines 213–260).** For each block: softmax $= e^{x - m}/d$, plus the z-loss term, minus the smoothing term $\epsilon = \text{label\_smoothing}/V$, divided by `n_non_ignore` for "mean", times the soft-cap derivative, **stored over the logits** (`tl.store(X_ptr + X_offsets, X_block, ...)`). This is the memory trick (line 441 of the launcher: "store X_ptr gradient in X_ptr so we can save memory"): no separate $(BT, V)$ gradient tensor exists.
6. **The target-class fix-up (lines 262–293).** The loop wrote $\text{softmax}(x_y)/n$ at position $y$ without subtracting 1. A separate step recomputes $\partial \ell / \partial x_y$ once, in fp32, as $-d_\text{others}/d$ instead of $\text{softmax}(x_y) - 1$ — the comment explains that the subtraction cancels catastrophically as $\text{softmax}(x_y) \to 1$ and would lose most bits if done on a value already rounded to bf16 — and overwrites $X[y]$ after a `tl.debug_barrier()` (so the loop's store to $X[y]$ cannot land after it).
7. **The loss (lines 299–345).** $\ell$ via `target_nll(ori_X_y, m, d_others)` from `ops/utils.py`, a softplus form $\max(r, 0) + \log(1 + e^{-|r|})$ with $r = \log d_\text{others} + m - x_y$, which keeps $\ell$ accurate when it is tiny. Then label smoothing, then the z-loss $s \cdot \text{lse}^2$ (PaLM's auxiliary loss), each divided by `n_non_ignore` for "mean"; one fp32 store per row.

### The launcher (lines 365–494)

- `BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))` with `MAX_FUSED_SIZE = 65536 // 2` on CUDA (line 357): at $V = 32{,}768$ the whole row is one block; at $V = 151{,}936$ it is five blocks of 32,768.
- `n_non_ignore = target_mask.sum().item()` (line 404): the **global** count, computed once on the host. `.item()` waits for the GPU (a device-to-host sync). Every program divides by the same number, which is what makes the mean correct.
- `loss_1d` is fp32 "so that the reduction below does not accumulate bf16/fp16 rounding errors" (line 393); the final `torch.sum` runs outside the kernel.
- `num_warps` is 32 on Hopper and earlier, 8 for 2-byte inputs on Blackwell, 16 on AMD (lines 428–439): tuning measured by the Liger authors, per their comment.
- Backward (lines 521–566): the gradient is already in the saved buffer. If the incoming gradient is exactly 1.0 (the loss is the last op), nothing runs; otherwise `element_mul_kernel` (in `ops/utils.py`) scales it in place.

### How the fused linear cross-entropy reuses it

[`fused_linear_cross_entropy.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/fused_linear_cross_entropy.py) never builds the full $(BT, V)$ logits. Lines 103–105:

```python
inc_factor = triton.cdiv(V, chunk_mem_const * H)
chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
chunk_size = min(chunk_size, BT)
```

With `chunk_mem_const = 1` (line 27) a chunk of logits is about the size of the hidden states. For each chunk: one GEMM makes `logits_chunk` ($\text{chunk} \times V$), `liger_cross_entropy_kernel` overwrites it with its gradient (line 219, called with `n_non_ignore=total_n_non_ignore`, the count over **all** rows, line 233), then `grad_input[chunk] = grad_logits_chunk @ weight` (line 322) and `grad_weight += grad_logits_chunk.T @ input_chunk` (lines 324–375). That is lesson 02.2's chunked loss (`frontierlab.perf.chunked_ce`) with the CE part fused into one kernel.

### The course kernel

`labs/common/frontierlab/kernels/cross_entropy.py` is a course-owned kernel with the same shape — int64 row, early return, two passes, in-place gradient, global count — and none of the features. It is about 40 lines, written from the algorithm, not copied. It differs from Liger in three places you should be able to name: it uses `tl.where(cols == y, g - 1.0, g)` inside the loop instead of the fp32 fix-up step; it computes the loss as $(m - x_y) + \log d$ (exact digits for close values, though not the softplus form); and it uses `tl.exp`, not `tl.exp2`. Its harness results are in the lab.

## Worked example

One row $x = (1, 3, 2, 5)$, target $y = 1$, `BLOCK = 2`, and a second row that is ignored, so $n = 1$.

**First pass, block 1** ($1, 3$): $m = 3$, $d = 0 \cdot e^{-\infty} + e^{-2} + e^{0} = 0.13534 + 1 = 1.13534$.
**Block 2** ($2, 5$): $m' = 5$, $d' = 1.13534 \cdot e^{3-5} + e^{-3} + e^{0} = 0.15365 + 0.04979 + 1 = 1.20344$.
$\text{lse} = 5 + \log 1.20344 = 5.18518$. Directly: $\log(e^1 + e^3 + e^2 + e^5) = \log 178.606 = 5.18518$. Same.

**Loss:** $(m - x_y) + \log d = (5 - 3) + 0.18518 = 2.18518$.

**Second pass:** softmax $= e^{x - 5}/1.20344 = (0.01522, 0.11246, 0.04137, 0.83095)$ (sums to 1). Minus the one-hot at $y = 1$: gradient $(0.01522, -0.88754, 0.04137, 0.83095)$, which sums to 0. These four numbers replace the logits in memory; the ignored row becomes $(0, 0, 0, 0)$. The lab's `read_kernel.py` prints exactly this, from inside the kernel.

**Bytes at Baseline-0's main-path shape** ($BT = 8 \cdot 1024 = 8{,}192$ rows, $V = 32{,}768$, bf16 logits, $b = 2$): one row is 64 KiB. The kernel reads it twice and writes it once: $8{,}192 \cdot (3 \cdot 65{,}536 + 4) + 8 \cdot 8{,}192 = 1.61$ GB, a lower bound of $0.48$ ms at 3.35 TB/s. The eager model of `frontierlab.kernels.cost.eager_ce_bytes` (cast to fp32, log-softmax that saves its output, its backward, cast back: $2b + 24 = 28$ bytes per logit) gives 7.52 GB, $2.24$ ms. Both PROJECTED; the ratio, not the exact numbers, is what the reading tells you.

**Chunk size at Baseline-0's full step** ($BT = 32{,}768$, $H = 768$, $V = 32{,}768$): `inc_factor` $= \lceil 32{,}768 / 768 \rceil = 43$; $\lceil 32{,}768 / 43 \rceil = 763$; next power of two $1{,}024$ rows. A chunk of bf16 logits is $1{,}024 \cdot 32{,}768 \cdot 2 = 64$ MiB, against 4 GiB for the whole fp32 logits tensor.

**When int32 overflows:** the largest offset is $(BT - 1) \cdot V + V - 1$. At $V = 32{,}768$ it passes $2^{31} - 1$ at $BT = 65{,}536$ rows; at a vocabulary near 152,000 it passes at about 14,100 rows — one 16K-token micro-batch.

## Shapes and cost

| Tensor | Shape | dtype | Device | Notes |
|---|---|---|---|---|
| `X` (logits in, gradient out) | (BT, V), row stride ≥ V | bf16 / fp16 / fp32 | GPU (CPU via interpreter) | overwritten when gradients are needed |
| `Y` (targets) | (BT,) | int64 | same | `ignore_index` (default −100) marks skipped rows |
| `loss_1d` | (BT,) | fp32 | same | zero-initialised; summed outside the kernel |
| one block inside a program | (BLOCK_SIZE,) ≤ (32,768,) | fp32 | registers | after `.cast(tl.float32)` |
| logits chunk (fused linear) | (chunk_size, V) | input dtype | GPU | one at a time |

Per non-ignored row with gradients: $3Vb + 4$ bytes and about $5V$–$8V$ FLOPs (exp, max, sums, divides): intensity a few FLOPs per byte, memory-bound everywhere. Grid: $BT$ programs, plenty for any GPU.

## Build it

```python
import frontierlab.kernels                                   # sets TRITON_INTERPRET=1 without a GPU
from frontierlab.kernels.cross_entropy import ce_forward, cross_entropy, fused_linear_ce
from frontierlab.kernels.reference import ce_reference
from frontierlab.kernels.harness import check_ce, report
from frontierlab.kernels.cross_entropy import harness_fn

loss, per_row, grad = ce_forward(logits.clone(), target)     # grad IS the (overwritten) logits buffer
ref_loss, ref_grad = ce_reference(logits, target)            # float64, autograd
print(report(check_ce(harness_fn)))                          # 10 cases, all PASS (lab output below)
```

`cross_entropy(logits, target, inplace=True)` is the autograd wrapper (`CourseCrossEntropy`): like Liger's, it computes the gradient in the forward pass and only scales it in backward. `fused_linear_ce(h, W, target, chunk_rows)` is the chunked reuse, tested against float64 autograd in `labs/common/tests/test_kernels.py`.

## What the evidence says

- **PUBLICLY DOCUMENTED** (code at tag v0.8.6, read 2026-12-05): everything in the stage-by-stage walk, including the comments quoted. The launcher's `num_warps` choices are the authors' measured tuning (company claim; no benchmark is in the repository file).
- **ESTABLISHED.** Online softmax (Milakov and Gimelshein 2018) and computing the CE gradient in the forward pass to avoid materialising logits (Liger Kernel; Cut Cross-Entropy, lesson 02.2). The Liger paper's speed and memory figures are company claims for their settings; this module measures its own (21.4).
- **PROMISING / MODEL-SPECIFIC.** z-loss comes from PaLM, which used it for training stability; logit soft-capping is used by Gemma 2 (its report, section 2) and was replaced by QK-norm in Gemma 3 (lesson 01.1). Whether either helps *your* model is an experiment, not a kernel question.
- **INFERENCE.** The byte counts above are this course's model (each tensor read and written once, caches ignored).

## Lab

> [!NOTE]
> This lab reads and checks; it compares nothing, so it has no experiment contract.

**Folder:** [`labs/module-21/lesson-02/`](../../labs/module-21/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-21/lesson-02` passes, and you have written answers to the five reading questions below.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× Ampere-or-newer GPU | `TRITON_INTERPRET=0 python labs/module-21/lesson-02/read_kernel.py` runs part 2 compiled if you move the inputs to CUDA; reading is the same (not run in this build; part of the Module 21 pilot) |
| Free GPU (Colab/Kaggle T4) | T4 | not supported by current Triton; use the CPU variant |
| Free CPU | laptop; `read_kernel.py` measured at about 19 s, the tests at about 21 s (16-thread Windows 11 laptop, torch 2.14.1+cpu, triton-windows 3.8.0.post29) | everything below |

1. **Trace it.** Run `python labs/module-21/lesson-02/read_kernel.py`. Check part 1's $m$, $d$, lse, loss and gradient against the worked example. Part 2 is the harness on the course kernel: ten cases, all PASS.
2. **Answer as code** (`lab.py`): `program_reads` (TODO 1), `kernel_hbm_bytes` (TODO 2), `liger_chunk_size` (TODO 3, from the three lines quoted above), `online_lse` (TODO 4, the recurrence replayed in Python), `gradient_row` (TODO 5, what the second pass writes). The tests compare TODO 5 with what the course kernel actually wrote.
3. **Read Liger.** With the file at v0.8.6 open, answer in your notes:

<details>
<summary>Reading questions (answers in the next block)</summary>

1. Which line would break if `n_non_ignore` were computed inside each program from its own row?
2. A caller logs `logits.argmax(-1)` after calling `LigerCrossEntropyFunction` with `logits.requires_grad=True`. What does it log?
3. Why is `lse_square_scale` a `tl.constexpr` while `softcap` is a runtime value, and what does that cost when you sweep the z-loss scale?
4. Why does the kernel need `tl.debug_barrier()` before overwriting `X[y]` (line 269)?
5. Name two things the backward pass does *not* do.

</details>

<details>
<summary>Answers</summary>

1. Every division by `n_non_ignore` (the gradient at lines 235/279, the loss at line 332): a program only knows its own row, so the mean needs the global count from the launcher.
2. The argmax of the *gradient*, not of the logits: the forward pass overwrote them. Liger offers `return_predicted_tokens` (computed during the first pass) for exactly this.
3. A constexpr is baked into the compiled kernel: each distinct `lse_square_scale` value compiles a new kernel (and lets the z-loss code vanish when it is 0). A sweep over many values pays a compile per value; `softcap`'s on/off switch is the constexpr `HAS_SOFTCAPPING`, its value is runtime.
4. The loop's stores and the fix-up store both write `X[y]`; on a GPU, different threads of the program may perform them, so without a barrier the loop's value could land last. (The interpreter runs everything in order and cannot show this.)
5. It does not recompute softmax, and it does not run at all when the upstream gradient is exactly 1.0; it only scales the stored gradient.

</details>

<details>
<summary>Hint for TODO 1 and TODO 2</summary>

A program's row starts at `program_id * x_stride`; the loop starts are `range(0, n_cols, block)`; the last block has `n_cols - start` valid lanes. For bytes: 8 per target, $3Vb + 4$ per kept row with gradients ($Vb + 4$ without), $Vb$ per ignored row with gradients.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-21/lesson-02/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-21/lesson-02`.

</details>

## Common mistakes

- **Using the logits after a fused CE call.** With gradients on, they hold the gradient. Log metrics before the loss, or ask the kernel for them.
- **Per-chunk counts.** Calling the kernel on chunks of rows with each chunk's own `n_non_ignore` makes the "mean" wrong for every chunk. Liger passes the total; so must any wrapper you write.
- **Expecting PyTorch's all-ignored behaviour.** `F.cross_entropy` with every target ignored and reduction "mean" returns NaN ($0/0$). Liger's kernel returns early on every row and the loss is 0. Neither is wrong, but code that checks for NaN will behave differently.
- **Reading a kernel at `main`.** The file changes between releases; line numbers, arguments (v0.8.6 has `token_accuracy_ptr` and `predicted_tokens_ptr`, which a two-year-old blog post will not show) and precision details move. Pin the tag you read, and the tag you run.
- **Forgetting the host sync.** `.item()` in the launcher stalls the CPU until the GPU catches up; inside `torch.compile` it breaks the graph. Lesson 21.4 shows the alternative.

## References

- Liger Kernel v0.8.6 (2026-12-04): [`ops/cross_entropy.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py), [`ops/fused_linear_cross_entropy.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/fused_linear_cross_entropy.py), [`ops/utils.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/utils.py). Line numbers in this lesson are at that tag.
- P.-L. Hsu et al., *Liger Kernel: Efficient Triton Kernels for LLM Training*. https://arxiv.org/abs/2410.10989
- M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, Algorithm 3. https://arxiv.org/abs/1805.02867
- A. Chowdhery et al., *PaLM*, training setup, "Loss function" paragraph (z-loss; page 14 per the comment in Liger's kernel). https://arxiv.org/abs/2204.02311
- Gemma Team, *Gemma 2*, section 2 (logit soft-capping). https://arxiv.org/abs/2408.00118
- Lessons [21.1](lesson-01.md), [02.2](../module-02/lesson-02.md) (chunked loss), [02.4](../module-02/lesson-04.md). Parent course lessons 08.4 (FlashAttention, a first Triton kernel) and 08.5 (fused linear cross-entropy, vocabulary tiling, online lse) derive the math used here.

## Next

[21.3 · Changing a kernel and proving it is still right](lesson-03.md)
