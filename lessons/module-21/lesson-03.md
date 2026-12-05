---
id: "21.3"
module: 21
minutes: 40
practice_minutes: 90
prerequisites: ["21.2", "01.1"]
objectives:
  - Add a feature (z-loss) to a fused cross-entropy kernel, deriving its forward and gradient terms first and checking them by hand on a four-logit row.
  - Build and use a correctness harness against a float64 reference, with tolerances set by where each number is stored and cases that target where kernel bugs hide.
  - Diagnose five planted kernel bugs (missing mask, wrong row offset, int32 offset overflow, low-precision accumulation, a per-chunk count) from harness output, and name the one the harness cannot catch and the check that does.
  - State what the Triton interpreter cannot show (races, barriers, tl.dot precision, libdevice and inline assembly, out-of-bounds reads) and what to run on a GPU instead.
volatility: implementation
sources:
  - title: "Triton programming guide — Debugging Triton (interpreter limits, compute-sanitizer, triton-viz)"
    url: https://triton-lang.org/main/programming-guide/chapter-3/debugging.html
  - title: "Triton 3.8 source — python/triton/runtime/interpreter.py (create_dot, create_barrier, inline_asm, extern_elementwise)"
    url: https://github.com/triton-lang/triton/blob/main/python/triton/runtime/interpreter.py
  - title: "Liger Kernel v0.8.6 — src/liger_kernel/ops/cross_entropy.py (z-loss and soft-capping terms)"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py
  - title: "Chowdhery et al. — PaLM (training setup, 'Loss function' paragraph: z-loss)"
    url: https://arxiv.org/abs/2204.02311
  - title: "Goldberg — What Every Computer Scientist Should Know About Floating-Point Arithmetic"
    url: https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html
last_verified: "2026-12-05"
---

# 21.3 · Changing a kernel and proving it is still right

A kernel change is a few lines; proving it is right is the actual work. This lesson adds z-loss to the course cross-entropy kernel — forward term and gradient term — and then builds the evidence that the change is correct: a float64 reference, tolerances that follow where each number is stored, and a set of cases aimed at the places kernel bugs hide. You then use the same harness to find five planted bugs, one of which no test at laptop size can catch.

## Why this matters at a frontier lab

A wrong kernel rarely crashes. It returns a loss that looks reasonable and gradients that are a little off, only for some shapes, only for padded rows, only at the largest batch. The run trains, the curves look plausible, and three weeks later an ablation "shows" that the new loss term hurts. Kernel changes are where silent bugs enter research results, which is why labs gate them behind correctness checks the same way lesson 02.4 gated performance claims. The harness in this lesson is what a reviewer will ask to see before your fused z-loss goes into a shared training stack.

## The idea

### Step 1: derive before you type

z-loss (PaLM's auxiliary loss; Liger's `lse_square_scale`) adds $s \cdot \text{lse}^2$ per non-ignored row, where $s$ is a small scale and $\text{lse} = \log\sum_j e^{x_j}$. It pushes the softmax normaliser towards $\log Z = 0$, which PaLM used for training stability. The per-row loss and its gradient:

$$\ell = \underbrace{\text{lse} - x_y}_{\text{cross-entropy}} + s\,\text{lse}^2, \qquad \frac{\partial \ell}{\partial x_j} = p_j - [j = y] + 2 s\,\text{lse}\, p_j, \qquad p_j = \frac{e^{x_j}}{\sum_k e^{x_k}}$$

because $\partial\,\text{lse}/\partial x_j = p_j$. Both are divided by $n$ (the global non-ignore count) for reduction "mean", as Liger does. In the kernel the change is two lines: the second pass adds `2.0 * s * lse * p` to every column before the one-hot is subtracted, and the loss adds `s * lse * lse`. `lse` is already computed after the first pass, so no extra pass over memory is needed — the change costs zero bytes.

A built-in sanity check: plain cross-entropy gradient rows sum to $\sum_j p_j - 1 = 0$. With z-loss they sum to $2 s\,\text{lse}$. A gradient row that sums to 0 after your change means the z-loss gradient is missing.

### Step 2: a reference you can read

The reference is `frontierlab.kernels.reference.ce_reference`: plain PyTorch, float64, `torch.logsumexp`, `gather`, and `torch.autograd.grad` for the gradient. It is slow and obviously right. A kernel is compared with it, never with another kernel (two kernels can share a bug) and never with itself at another block size (same bug, different shape).

### Step 3: tolerances follow storage, not hope

The reference sees exactly the same rounded inputs as the kernel, so the remaining error is the kernel's own. Where a number is stored decides how much error it may carry:

| Quantity | Stored in | Relative tolerance | Why |
|---|---|---|---|
| loss (any input dtype) | fp32 | $10^{-5}$ | accumulated and stored in fp32; unit roundoff $2^{-24} \approx 6 \times 10^{-8}$, a few hundred operations per row |
| gradient, fp32 or fp64 input | fp32 / fp64 | $10^{-5}$ | computed in fp32 |
| gradient, fp16 input | fp16 | $2 \times 10^{-3}$ | stored in fp16: unit roundoff $2^{-11} = 4.9 \times 10^{-4}$ |
| gradient, bf16 input | bf16 | $1.6 \times 10^{-2}$ | stored in bf16: unit roundoff $2^{-8} = 3.9 \times 10^{-3}$ |

Errors are relative: loss error ÷ $\max(1, |\ell|)$, gradient max error ÷ the gradient's max magnitude. A tolerance loose enough to pass a bug is as useless as none; the fp16 loss tolerance is $10^{-5}$, not $10^{-3}$, precisely because the loss never passes through fp16 — and that tight bound is what catches bug 4 below.

### Step 4: cases aimed at the hiding places

`frontierlab.kernels.harness.ce_cases(block)` (with `BLOCK = 64` in the lab):

| Case | What it targets |
|---|---|
| $V = 2 \cdot \text{BLOCK}$ | the plain path |
| $V = 2 \cdot \text{BLOCK} + 3$ | the last, partly masked block: masks and `other=` |
| $V < \text{BLOCK}$ | a row shorter than one block |
| first half of the rows ignored | `ignore_index`, the early return, the global count (and uneven chunks) |
| all rows ignored | $0/0$: the kernel's convention is loss 0, zero gradient |
| logits near $10^4$ | the running max (without it $e^{10^4}$ overflows) and cancellation in the loss |
| strided rows (padded vocabulary) | `row * X_stride` vs `row * n_cols`, masks against padding |
| reduction "sum" | the other branch of the reduction |
| fp16 and bf16, $V = 32 \cdot \text{BLOCK} + 3$ | fp32 accumulation over 33 blocks |

Every case puts the logits in a buffer with an extra **guard row** after the last row (and the padding columns), filled with 50.0. A kernel that reads past the end of a row then reads the next row or the guard, still inside the allocation: the bug becomes a wrong number instead of undefined behaviour. Guard values (canaries) are the cheapest out-of-bounds detector there is.

### What the interpreter cannot show

The interpreter is how the lab runs on a laptop, so know what it hides. From the Triton debugging guide and the interpreter's source (`triton/runtime/interpreter.py`, Triton 3.8):

- **One program at a time.** Programs run sequentially in grid order, so races between programs, and missing synchronisation inside a program, cannot appear. `tl.debug_barrier()` is a no-op (its source comment: the barrier "applies to each program in a grid, so it's a no-op in the interpreter"). Liger's barrier before overwriting `X[y]` would look unnecessary here; it is not.
- **`tl.dot` is `np.matmul`** at the accumulator's dtype; the `input_precision` argument (default "tf32" on NVIDIA, also "tf32x3", "ieee", "bf16x3", "bf16x6") is ignored. A kernel whose accuracy depends on TF32 rounding passes in the interpreter and differs on an A100.
- **No inline assembly, no `extern_elementwise`** (both raise `NotImplementedError`). In practice `libdevice` functions fail too: `libdevice.tanh`, which Liger uses for soft-capping, raised an `InterpreterError` in this build. Write `tanh(u) = 2\,\text{sigmoid}(2u) - 1` with `tl.sigmoid` if a kernel must run in both modes.
- **No bf16 arithmetic** (documented): loading bf16 and casting to fp32 worked in this build; computing in bf16 does not.
- **Out-of-bounds reads are not checked.** An unmasked load past the end of a tensor returns whatever is in memory (zeros, in our test). On a GPU use `compute-sanitizer python script.py`; it reports out-of-bounds accesses and races.
- **Interpreter time is not kernel time** (lesson 21.4).

So the interpreter proves the arithmetic and the indexing at small sizes. A GPU run of the same harness, a large-shape test and the sanitizer cover the rest.

## Worked example

### z-loss on four logits

Row $x = (1, 3, 2, 5)$, $y = 1$, one row ($n = 1$), $s = 10^{-4}$. From lesson 21.2: $\text{lse} = 5.18518$, $p = (0.01522, 0.11246, 0.04137, 0.83095)$, cross-entropy $2.18518$.

- Forward: $s\,\text{lse}^2 = 10^{-4} \cdot 26.8861 = 0.00269$. Loss $= 2.18518 + 0.00269 = 2.18787$.
- Gradient: $2 s\,\text{lse} = 1.03704 \times 10^{-3}$. Extra term $= 1.03704 \times 10^{-3} \cdot p = (1.58, 11.66, 4.29, 86.17) \times 10^{-5}$. Gradient $= (0.01524, -0.88742, 0.04141, 0.83181)$.
- Sanity check: the gradient sums to $1.03704 \times 10^{-3} = 2 s\,\text{lse}$, not 0.

The lab's first test is exactly this row.

### Tolerance arithmetic

A bf16 gradient entry of $0.83181$ is stored as the nearest bf16 value; bf16 has 8 significant bits, so the spacing near $0.83$ is $2^{-8} = 0.0039$ and the rounding error is at most half of that, $0.00195$, or $0.23\%$ of the value. Relative to the row's largest gradient that is under the $1.6\%$ bound with room for the few roundings before the store. A kernel bug that shifts the same entry by 5% fails.

### The int32 bug in numbers

Bug 3 below computes `row * X_stride` in int32. At the harness sizes the largest offset is below $7 \cdot 2{,}051 pprox 14{,}000$, far below $2^{31}$, so every case passes. The arithmetic says when it breaks: the largest element offset is $(BT - 1) \cdot \text{stride} + V - 1$; at $V = \text{stride} = 32{,}768$ it exceeds $2^{31} - 1 = 2{,}147{,}483{,}647$ at $BT = 65{,}537$ rows. The interpreter cannot allocate that much on a laptop ($65{,}537 \cdot 32{,}768 \cdot 4$ bytes $= 8.6$ GB in fp32), so this bug is caught by a check function and a code-review rule ("every program id that multiplies a stride is cast to int64"), plus one large-shape test on a GPU.

## Shapes and cost

| Tensor | Shape | dtype | Device |
|---|---|---|---|
| harness logits buffer | (6 + 1 guard, V + pad) with V up to 32 · 64 + 3 = 2,051 | fp32 / fp16 / bf16 | CPU (interpreter) or GPU |
| logits view passed to the kernel | (6, V), row stride V + pad | same | same |
| reference loss, gradient | scalar, (6, V) | fp64 | CPU |
| z-loss kernel extra state | `lse`, one fp32 scalar per program | fp32 | registers |

The z-loss change adds about $2V$ FLOPs per row and no bytes; the kernel stays memory-bound and its roofline time is unchanged (PROJECTED; lesson 21.4 measures). The harness costs 10 kernel runs per configuration, about 3–4 s in the interpreter on the lab laptop.

## Build it

```python
import frontierlab.kernels                                  # before triton
from frontierlab.kernels.harness import ce_cases, check_ce, report, all_ok

rows = check_ce(ce_zloss, ce_cases(block=64, lse_square_scale=1e-2))   # kw goes to kernel and reference
print(report(rows))
assert all_ok(rows)
```

`check_ce(fn, cases)` builds each case's inputs (with the guard row), copies them so the kernel may overwrite them, runs the float64 reference with the same options, and returns one row per case: loss error, gradient error, the two tolerances, PASS or FAIL (a crash is a FAIL with its message, not a crashed harness). Any function with the signature `fn(logits, target, ignore_index, reduction, **kw) -> (loss, grad)` can be checked: the course kernel (`frontierlab.kernels.cross_entropy.harness_fn`), your z-loss kernel, Liger's kernel on a GPU with a two-line adapter.

## What the evidence says

- **REASONABLE INDUSTRY PRACTICE.** Checking kernels against a high-precision reference over shape grids that include non-multiples of the block size, padded strides, edge cases and every supported dtype; per-dtype tolerances; compute-sanitizer for memory errors. Liger's repository has its own tests for this kernel (`test/transformers/test_cross_entropy.py` at v0.8.6); this harness is the course's version, not a copy.
- **PUBLICLY DOCUMENTED.** The interpreter's limits (debugging guide) and its implementation details listed above (Triton 3.8 `interpreter.py`, read 2026-12-05; the `tl.dot` and barrier behaviour are source facts, not documented promises, and may change).
- **ESTABLISHED.** z-loss as a stabiliser in PaLM's training setup. Its effect on your model is a separate experiment with its own contract; this lesson only proves the kernel computes it.
- **Measured here (CPU, interpreter).** The bug table in the lab: which cases each planted bug fails. These are facts about these kernels at these sizes, not about all bugs.

## Lab

### Experiment contract

- **Question:** does the z-loss kernel compute the same loss and gradient as the float64 reference, for every case in the harness, at $s \in \{0, 10^{-4}, 10^{-2}\}$?
- **Hypothesis and status:** yes, within the stated tolerances (an exact mathematical change; the only risk is an implementation bug).
- **Baseline:** `ce_reference(..., lse_square_scale=s)` in float64; and the unchanged course kernel, which must still pass at $s = 0$.
- **Changed variable:** the kernel (z-loss added). **Controlled:** inputs (seeded), BLOCK = 64, case list, tolerances, Triton and torch versions.
- **Comparison axis:** equal inputs; the question is equality, not speed.
- **Budget:** CPU, under a minute; main path a few GPU-minutes.
- **Metrics and decision rule:** relative loss and gradient errors per case. **Accept** the change only if every case passes at every scale, and the hand-worked row matches to $10^{-5}$; any FAIL rejects it. No retrying with looser tolerances.
- **Correctness checks:** the harness itself is checked: it must FAIL the five planted bugs where expected and a z-loss kernel with the gradient term missing.
- **Fallback evidence:** none needed; this lab is fully runnable on a CPU.
- **Limits:** interpreter sizes only; races, `tl.debug_barrier`, int32 overflow at large shapes and GPU numerics are not covered (see "What the interpreter cannot show").

**Folder:** [`labs/module-21/lesson-03/`](../../labs/module-21/) · **Time:** about 90 minutes · **Pass check:** `pytest labs/module-21/lesson-03` passes and your bug table is complete.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× Ampere-or-newer GPU, ~10 GPU-minutes | steps 1–4 on CPU, then the harness compiled on the GPU (`TRITON_INTERPRET=0`, inputs on CUDA), one large-shape run of the course kernel at $BT \cdot V > 2^{31}$ (for example $BT = 70{,}000$, $V = 32{,}768$ in bf16, 4.6 GB) against a chunked PyTorch reference, and `compute-sanitizer python labs/module-21/lesson-03/run_harness.py --buggy` (not run in this build; part of the Module 21 pilot) |
| Free GPU (Colab/Kaggle T4) | T4 | current Triton does not support the T4; use the CPU variant |
| Free CPU | laptop; measured on a 16-thread Windows 11 laptop (torch 2.14.1+cpu, triton-windows 3.8.0.post29): reference tests about 22 s, `run_harness.py` about 28 s, `run_harness.py --buggy` about 51 s | steps 1–4 |

1. **Derive, then change.** On paper, derive the z-loss gradient and redo the worked example. Then add the two terms to `ce_zloss_kernel` in `lab.py` (TODO 1) and delete the `raise` line in `ce_zloss()`.
2. **Prove it.** `python labs/module-21/lesson-03/run_harness.py` runs the harness at three scales. All three must PASS. Then break your own change on purpose — delete the gradient term only — and check that the harness fails at $s = 10^{-2}$ but not at $s = 0$. Note which cases fail and why the loss still passes.
3. **Find the planted bugs.** `python labs/module-21/lesson-03/run_harness.py --buggy` runs the harness on the five kernels in `buggy.py`. For each: diff it against `ce_kernel` in `frontierlab/kernels/cross_entropy.py`, find the changed line, and record which case catches it and the fix in `bug_diagnosis()` (TODO 2). Do not open the answer block until your table is done.
4. **The one the harness misses.** One bug passes every case. Implement `int32_safe` (TODO 3) and use it to say at which batch size the bug would corrupt training for $V = 32{,}768$ and for $V = 151{,}936$.

<details>
<summary>Hint for TODO 1</summary>

`lse` is already there after the first pass. In the second pass the gradient before the one-hot is `p + 2.0 * lse_square_scale * lse * p`; the loss is `(m - x_y) + tl.log(d) + lse_square_scale * lse * lse`. Both are then divided by `n_non_ignore` for "mean" by the existing lines.

</details>

<details>
<summary>Hint for TODO 2</summary>

Run `--buggy` and look at which rows say FAIL. A bug caught only by the strided case is about the row offset; one caught only by the fp16/bf16 long-row cases is about precision; one that fails even at $V = 2 \cdot \text{BLOCK}$ with no ignored rows is about the normalisation.

</details>

<details>
<summary>The five bugs (open after your table is done)</summary>

| Bug | Changed line | Caught by | Fix |
|---|---|---|---|
| 1 missing mask | first-pass `tl.load(X_ptr + cols)` with no mask | every case where V is not a multiple of BLOCK (padded lanes read the next row or the guard) | `mask=cols < n_cols, other=float("-inf")` |
| 2 wrong row offset | `X_ptr += row * n_cols` | only "strided rows (padded vocab)" | `row * X_stride` |
| 3 int32 offset | `row = tl.program_id(0)` without `.to(tl.int64)` | no case at interpreter sizes | cast to int64; `int32_safe` plus a GPU test at $BT \cdot V > 2^{31}$ |
| 4 low-precision accumulation | the running sum `d` kept in the input dtype (`.to(X_ptr.dtype.element_ty)`) | the fp16 and bf16 long-row cases, through the **loss** (fp16 loss error $5 \times 10^{-5}$ against a $10^{-5}$ bound) | keep `d` in fp32 |
| 5 per-chunk count | the launcher passes each 2-row chunk's own `n_non_ignore` | nearly every case (each chunk divides by 2 instead of 6) | pass the global count |

Bug 4 also shows why tolerances must follow storage: with a fp16-sized loss tolerance ($2 \times 10^{-3}$) it passes. Bug 2 shows why the strided case exists: contiguous tensors hide it completely.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-21/lesson-03/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-21/lesson-03`.

</details>

## Common mistakes

- **Adding the forward term only.** The loss matches; the gradient does not include $2s\,\text{lse}\,p$. Since the gradient is computed in the forward pass, autograd will not fix it for you. Test gradients, always.
- **Testing only power-of-two vocabularies and contiguous tensors.** Masks, `other=` and strides are exercised only by $V$ not a multiple of BLOCK and by padded rows.
- **One tolerance for everything.** A fp16 bound on an fp32-stored loss lets precision bugs through; an fp32 bound on a bf16 gradient fails correct kernels.
- **Comparing against the old kernel.** Two kernels can share a bug; compare against the float64 reference.
- **Believing the interpreter about races and barriers.** It runs one program at a time and treats `tl.debug_barrier` as a no-op.
- **Changing tolerances after a FAIL.** That is changing the contract after seeing the result; write it down if you do, and say why.

## References

- [Debugging Triton](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) (interpreter limits, compute-sanitizer, triton-viz); Triton 3.8 [`interpreter.py`](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/interpreter.py) (read from the installed 3.8 wheel; the link is the current main branch).
- Liger Kernel v0.8.6 [`ops/cross_entropy.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py), z-loss lines 229–230 and 326–335.
- A. Chowdhery et al., *PaLM*, training setup, "Loss function" paragraph. https://arxiv.org/abs/2204.02311
- D. Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*. https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html
- Lessons [21.2](lesson-02.md) and [01.1](../module-01/lesson-01.md) (the course correctness suite, of which this harness is the kernel-level member). Parent course lesson 08.5 derives the cross-entropy gradient used here.

## Next

[21.4 · Is it worth it? Measuring and integrating a kernel](lesson-04.md)
