---
id: "21.1"
module: 21
minutes: 35
practice_minutes: 60
prerequisites: ["02.1", "02.2"]
objectives:
  - Read a Triton kernel line by line and say, for any program id, which elements it loads, which lanes are masked and what `other=` puts in them.
  - Explain what `tl.constexpr`, `tl.arange`, pointer-plus-offset arithmetic, row strides and the reductions `tl.max` / `tl.sum` do, and why `BLOCK` must be a power of two.
  - Run kernels on a CPU through the Triton interpreter and debug them with Python `print`.
  - Finish a fused RMSNorm forward kernel from TODOs and check it against a float64 reference, including strided rows and fp16 input.
  - Compute the HBM bytes a fused kernel saves over the eager op chain and turn them into a roofline time on a named GPU.
volatility: implementation
sources:
  - title: "Triton tutorial 01 — Vector addition"
    url: https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
  - title: "Triton tutorial 02 — Fused softmax"
    url: https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
  - title: "Triton tutorial 05 — Layer normalization"
    url: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
  - title: "Triton programming guide — Debugging Triton (interpreter, limits, device_print, compute-sanitizer)"
    url: https://triton-lang.org/main/programming-guide/chapter-3/debugging.html
  - title: "triton.language API reference (load, store, arange, program_id, max, sum, dot)"
    url: https://triton-lang.org/main/python-api/triton.language.html
  - title: "Tillet, Kung, Cox — Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (MAPL 2019)"
    url: https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf
  - title: "triton on PyPI (3.9.0, 2026-10-27; Linux wheels only) and the triton-lang/triton README (supported GPUs)"
    url: https://pypi.org/project/triton/
  - title: "triton-windows (community fork with Windows wheels)"
    url: https://github.com/triton-lang/triton-windows
  - title: "Liger Kernel v0.8.6 — src/liger_kernel/ops/rms_norm.py"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/rms_norm.py
last_verified: "2026-12-05"
---

# 21.1 · The Triton programming model, read first

Triton is the language most custom kernels in today's training stacks are written in: Liger Kernel, flash-linear-attention, much of torch.compile's generated code. This lesson teaches you to read it: what a program is, what a block of offsets is, how pointers, strides and masks decide which memory a program touches, and where the speed of a fused kernel comes from in bytes. You run two kernels on your CPU through the Triton interpreter and finish a fused RMSNorm kernel yourself.

## Why this matters at a frontier lab

Research code runs on kernels you did not write. A new loss term, a logit cap, a different normalisation: each one sooner or later meets a fused Triton kernel that does not support it, and someone has to read that kernel, change it, and prove the change is right. That someone is usually the research engineer who wants the feature, not the kernel team. The skill this module builds is that one: read production Triton fluently, run and test it, make small safe changes, measure them honestly, and know when to stop.

> [!IMPORTANT]
> **What this module is not.** You are a research or training engineer here, not a kernel engineer. Writing high-performance kernels from scratch — tiling and swizzling a matrix multiplication, designing autotuning searches, warp specialisation, Triton's lower-level Gluon dialect (`triton.experimental.gluon`, which exposes layouts, shared memory and warp specialisation), CUTLASS/CuTe in C++, or hand-written PTX — is what kernel engineers do. If you want a look, Triton's [matrix-multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) and [CUTLASS](https://github.com/NVIDIA/cutlass) are the doors. This module stays on the other side of them: every kernel here is memory-bound and row-wise, which is where most research-driven changes land anyway.

## The idea

### A kernel is one function run by many programs

A CUDA kernel is written per thread. A Triton kernel is written per **program**: one instance of the function that works on a whole **block** of elements at once, as vectors. You launch it on a **grid** — a tuple of up to three sizes — and Triton runs one program per grid point. Inside, `tl.program_id(axis=0)` tells a program which one it is. How the block is split over threads, how loads are vectorised and how shared memory is used is the compiler's job (Tillet, Kung and Cox, 2019). That is the whole bargain: you think in blocks, Triton thinks in threads.

Here is the vector add from Triton tutorial 01, as it sits in `labs/common/frontierlab/kernels/basics.py`:

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                     # which block of the 1-D grid this program is
    offsets = pid * BLOCK + tl.arange(0, BLOCK)     # BLOCK element indices this program owns
    mask = offsets < n_elements                     # the last block may run past the end
    x = tl.load(x_ptr + offsets, mask=mask)         # masked lanes are not read
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)   # masked lanes are not written

grid = (triton.cdiv(n, BLOCK),)                     # ceil(n / BLOCK) programs
add_kernel[grid](x, y, out, n, BLOCK=1024)
```

Read it line by line:

- **Pointers.** When you pass a `torch.Tensor`, the kernel receives a pointer to its first element, typed by its dtype. `x_ptr + offsets` is a *block of pointers*: one address per lane. Pointer arithmetic counts elements, not bytes.
- **`tl.arange(0, BLOCK)`** makes the vector $0, 1, \dots, \text{BLOCK}-1$. Its length must be a power of two, and it must be known when the kernel is compiled.
- **`tl.constexpr`** marks an argument as a compile-time constant. `BLOCK` is one: Triton compiles a separate version of the kernel for each value, and the compiler can unroll and vectorise with it. A plain integer argument like `n_elements` is a runtime value.
- **Masks.** The grid rounds up, so the last program's offsets can run past the end. `mask=offsets < n` turns those lanes off: a masked load does not touch memory, a masked store does not write.
- **`other=`.** A masked load returns *something* in the masked lanes. By default it is undefined; `other=v` makes it `v`. It matters as soon as the loaded vector goes into a reduction.

### Rows, strides and reductions

Most kernels a research engineer meets are **row-wise**: one program per row of a 2-D tensor (one token's hidden vector, one token's logits). The row-wise softmax from `basics.py`, a simplified form of tutorial 02:

```python
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)                          # one program per row
    cols = tl.arange(0, BLOCK)                      # BLOCK >= n_cols: the whole row in one block
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)                       # subtract the row max: exp() cannot overflow
    num = tl.exp(x)                                 # padded lanes: exp(-inf) = 0, so they add nothing
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, num / den, mask=mask)
```

- **The row stride.** Row $r$ starts at element `r * row_stride`, not `r * n_cols`. They differ when the tensor is a slice of a wider one (`x[:, :V]`, a padded vocabulary). The kernel asks for the stride and uses it.
- **`BLOCK = next_power_of_2(n_cols)`.** For $n_\text{cols} = 37$ that is 64: 27 lanes are padding.
- **`other=-inf` here, `other=0.0` in RMSNorm.** Padded lanes enter `tl.max` and `tl.sum`. For a max-then-exp-then-sum, $-\infty$ is neutral: it never wins the max and $e^{-\infty} = 0$. For a sum of squares, $0$ is neutral. Choosing `other` is choosing the identity element of the reduction that follows — get it wrong and every row whose length is not a power of two is silently wrong.
- **Reductions.** `tl.max(x, axis=0)` and `tl.sum(x, axis=0)` reduce a block to a scalar inside one program. They are where accumulation precision matters: the kernel casts to fp32 first (`x.to(tl.float32)`).

### Where the speed comes from: bytes

Lesson 02.1 showed RMSNorm, softmax and cross-entropy are memory-bound: intensity around 1 FLOP per byte, far below an H100's ridge of 295. Their time is bytes ÷ bandwidth. In eager PyTorch every op is its own kernel that reads its inputs from HBM and writes its output back (02.2). The RMSNorm chain `x.pow(2)`, `.mean(-1)`, `x * rstd`, `* w` makes seven full passes over the tensor. A fused kernel loads each row once into registers, does all four steps there, and writes once: two passes. Same FLOPs, about $3.5\times$ fewer bytes, so about $3.5\times$ less time at the roofline. That, not faster arithmetic, is the whole win of the kernels in this module.

Liger Kernel's `_rms_norm_forward_kernel` (`src/liger_kernel/ops/rms_norm.py`, v0.8.6) is this kernel plus three things: it also stores `rstd` per row for the backward pass, it supports an `offset` on the weight (Gemma's $1 + w$), and it has three `casting_mode`s ("llama", "gemma", "none") that decide which steps run in fp32.

### The interpreter: Triton on a CPU

Setting the environment variable `TRITON_INTERPRET=1` before Triton is imported makes `@triton.jit` return an interpreted function: the kernel runs on the CPU with NumPy, **one program at a time**, in grid order (Triton debugging guide). Inside it you can use Python `print` and `pdb`. The guide lists two limits: no bfloat16 *operations* (cast to fp32 first) and no indirect memory access (loading a pointer and loading through it). `frontierlab.kernels` sets the variable for you when no CUDA device is present (`labs/common/frontierlab/kernels/_env.py`), so import it before `triton`.

What the interpreter is for: reading, correctness and debugging. What it is not for: timing. An interpreted kernel is Python and NumPy; its run time tells you nothing about the GPU (lesson 21.4).

> [!NOTE]
> **Versions, checked 2026-12-05.** The course pins torch 2.14.1, which requires Triton 3.8 on Linux. Triton 3.9.0 (PyPI, 2026-10-27) and torch 2.15.0 (2026-10-28, which requires Triton 3.9) exist; this module does not use them. Official Triton wheels are Linux-only; on Windows the labs use the community fork `triton-windows==3.8.0.post29`, whose interpreter this build verified. Compiled Triton needs an NVIDIA GPU of compute capability 8.0 or newer (A100, L4, H100, B200): the free Colab/Kaggle T4 (7.5) is not supported by current Triton.

## Worked example

### Which program touches what

Vector add, $n = 10$, `BLOCK = 4`. The grid is $\lceil 10/4 \rceil = 3$ programs.

| pid | offsets | mask | loads |
|---|---|---|---|
| 0 | 0, 1, 2, 3 | T T T T | 4 elements |
| 1 | 4, 5, 6, 7 | T T T T | 4 elements |
| 2 | 8, 9, 10, 11 | T T F F | elements 8, 9 |

Without the mask, program 2 would read and write elements 10 and 11, which belong to someone else's memory. The lab's `explore.py` prints exactly this table from inside the kernel.

### A softmax row with padding

Row $x = (1, 2, 3)$, `BLOCK = 4`, `other=-inf`: the program sees $(1, 2, 3, -\infty)$. Max $= 3$. Subtract: $(-2, -1, 0, -\infty)$. Exponentials: $(0.1353, 0.3679, 1, 0)$, sum $1.5032$. Output $(0.0900, 0.2447, 0.6652)$; lane 3 is masked on store. With `other=0.0` instead, the padded lane would be $0 - 3 = -3$ after the subtraction, $e^{-3} = 0.0498$ joins the sum ($1.5530$), and every output is about 3% too small. Nothing crashes.

### RMSNorm by hand

$$y_j = \frac{x_j}{\sqrt{\frac{1}{C}\sum_{k=1}^{C} x_k^2 + \epsilon}}\, w_j$$

$x$ is one row of length $C$, $w$ the learned gain, $\epsilon$ a small constant. With $x = (3, 4)$, $w = (1, 2)$, $\epsilon = 0$: mean of squares $(9 + 16)/2 = 12.5$, $\text{rstd} = 1/\sqrt{12.5} = 0.28284$, $y = (3 \cdot 0.28284 \cdot 1,\ 4 \cdot 0.28284 \cdot 2) = (0.8485, 2.2627)$. With `BLOCK = 2` there is no padding; with $C = 3$ and `BLOCK = 4` the padded lane loads `other=0.0`, adds $0$ to the sum of squares, and the kernel divides by $C$, not by `BLOCK`.

### Bytes saved, tiny numbers

Two rows of four fp32 values ($8$ elements, $32$ bytes per full pass). Fused: read $x$ (32) + write $y$ (32) + read $w$ (16) + write 2 rstd values (8) = 88 bytes. Unfused: 7 passes (224) + $w$ (16) + 3 per-row values × 2 rows × 4 bytes (24) = 264 bytes, $3.0\times$. At Baseline-0's shape (8 × 1024 tokens, $C = 768$, bf16) the same counts give 25.2 MB fused against 88.1 MB unfused ($3.5\times$): $7.5$ µs against $26.3$ µs at the H100 SXM's 3.35 TB/s. Both are PROJECTED roofline lower bounds (lesson 02.1's formula); the lab prints them.

## Shapes and cost

| Tensor | Shape | dtype | Device |
|---|---|---|---|
| `x` (RMSNorm input, one micro-batch of Baseline-0) | (8 · 1024, 768) | bf16 (main path) / fp32 or fp16 (CPU lab) | GPU / CPU |
| `w` | (768,) | same as `x` | same |
| `y` | (8 · 1024, 768) | same as `x` | same |
| `rstd` (production kernels) | (8 · 1024,) | fp32 | same |
| inside one program: the row | (BLOCK,) = (1024,) | fp32 after the cast | registers |

Cost per row: $4C$ FLOPs (square, sum, scale, gain), $2C \cdot b$ bytes moved ($b$ bytes per element) when fused. Intensity $\approx 4C / 4C = 1$ FLOP per byte in bf16: memory-bound on every GPU in `frontierlab.perf.roofline.HARDWARE`. One program per row means 8,192 programs here — plenty to fill an H100's 132 SMs.

## Build it

The four kernels of this lesson live in `labs/common/frontierlab/kernels/`, with tests in `labs/common/tests/test_kernels.py`:

```python
import frontierlab.kernels                       # first: sets TRITON_INTERPRET=1 without a GPU
from frontierlab.kernels.basics import add, softmax
from frontierlab.kernels.rmsnorm import rmsnorm
from frontierlab.kernels.reference import rmsnorm_reference
from frontierlab.kernels import cost

y = rmsnorm(x, w)                                # one program per row, BLOCK = next_power_of_2(C)
print((y.double() - rmsnorm_reference(x, w)).abs().max())        # ~1e-7 in fp32
print(cost.rmsnorm_bytes(8 * 1024, 768, 2), cost.rmsnorm_bytes(8 * 1024, 768, 2, fused=False))
```

Every kernel is checked against a float64 PyTorch reference (`frontierlab/kernels/reference.py`), never against another kernel: the reference is the code whose correctness you can see by reading it. The tests include a row count, a non-power-of-two width (37), strided rows (a `[:, :40]` view of a 64-wide tensor) and fp16 input.

Two debugging tools from the Triton guide to keep in mind: in the interpreter, `print` and `pdb` work inside the kernel; compiled, `tl.device_print` prints from the GPU and `tl.device_assert` checks a condition (only when `TRITON_DEBUG=1`). On NVIDIA GPUs `compute-sanitizer python script.py` finds out-of-bounds accesses and races that the interpreter cannot show.

## What the evidence says

- **ESTABLISHED.** Fusing memory-bound elementwise and row-wise chains into one kernel to save HBM traffic: the reason Triton tutorials 02 and 05, Liger Kernel, torch.compile's Inductor and FlashAttention exist. The byte ratio here is this course's count (lesson 02.1's convention); the time ratio on a real GPU is PROJECTED until the Module 21 pilot measures it.
- **PUBLICLY DOCUMENTED.** The interpreter, its two documented limits, and the debugging operators (Triton debugging guide, checked 2026-12-05). The GPU requirement (compute capability 8.0+) is from the Triton README; the Windows fork is a community project, not an official release.
- **REASONABLE INDUSTRY PRACTICE.** Research engineers read and patch kernels; performance specialists write new ones. The split is how this course scopes the skill, not a documented rule.

## Lab

> [!NOTE]
> This lab compares nothing, so it has no experiment contract. Lessons 21.3 and 21.4 have one.

**Folder:** [`labs/module-21/lesson-01/`](../../labs/module-21/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-21/lesson-01` passes.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× Ampere-or-newer GPU (L4, A100, H100), a few GPU-minutes | the same steps with `TRITON_INTERPRET=0` so the kernels compile; the tests then run on CUDA if you move the tensors there (not run in this build; part of the Module 21 pilot) |
| Free GPU (Colab/Kaggle T4) | T4 | current Triton does not support the T4 (compute capability 7.5): use the CPU variant on the same machine |
| Free CPU | laptop; `explore.py` measured at about 19 s and the reference tests at about 21 s (16-thread Windows 11 laptop, torch 2.14.1+cpu, triton-windows 3.8.0.post29; most of it is importing torch) | everything below, through the interpreter |

Setup, once for the module:

```bash
pip install -r labs/module-21/requirements.txt
```

1. **Watch the programs.** Run `python labs/module-21/lesson-01/explore.py`. Part 1 prints, from inside the kernel, each program's offsets and mask — check them against the table in the worked example. Then implement `add_program_elements` in `lab.py` (TODO 1).
2. **Break the softmax on purpose.** Copy `softmax_kernel` from `frontierlab/kernels/basics.py` into a scratch file, change `other=-float("inf")` to `other=0.0`, and run it on a (4, 37) tensor against `torch.softmax`. Then on a (4, 64) tensor. Write down why one shape fails and the other passes.
3. **Write the RMSNorm kernel.** Finish `rmsnorm_kernel` in `lab.py` (TODO 2, steps b–f in its docstring) and delete the `raise` line in `rmsnorm()`. The tests check float32 at widths 37 and 768, fp16, and strided rows.
4. **Count the bytes.** Implement `fusion_saving` (TODO 3). Then answer in one sentence: at Baseline-0's width, the fused kernel moves $3.5\times$ fewer bytes; what would make the measured speed-up on a GPU smaller than $3.5\times$? (Lesson 02.2 has the answer.)

<details>
<summary>Hint for TODO 2</summary>

Copy the structure of `softmax_kernel`: `cols = tl.arange(0, BLOCK)`, `mask = cols < n_cols`, one masked `tl.load` for the row (with `other=0.0`, then `.to(tl.float32)`), one for `W_ptr + cols`. The mean of squares is `tl.sum(x * x, axis=0) / n_cols`.

</details>

<details>
<summary>Stronger hint for TODO 2</summary>

The row's first element is at `X_ptr + row * X_row_stride`; the output row at `Y_ptr + row * Y_row_stride`. `rstd = 1.0 / tl.sqrt(mean_sq + eps)`; store `x * rstd * w` with the same mask. If the strided test fails, you used `n_cols` instead of the stride somewhere.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-21/lesson-01/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-21/lesson-01`.

</details>

## Common mistakes

- **Importing `triton` before setting `TRITON_INTERPRET`.** The decision is made when `@triton.jit` runs; set it later and the kernels try to compile for a GPU you do not have. Import `frontierlab.kernels` first, or set the variable in the shell.
- **The wrong `other=`.** It must be the identity of the reduction that follows ($-\infty$ for max and log-sum-exp, $0$ for a sum). The bug only shows when the row length is not a multiple of `BLOCK`, so tests at power-of-two widths miss it.
- **`row * n_cols` instead of `row * row_stride`.** Correct for contiguous tensors, wrong for every slice and padded vocabulary.
- **Dividing a padded reduction by `BLOCK`.** The mean of squares is over the $C$ real columns.
- **Accumulating in bf16 or fp16.** Cast loaded blocks to fp32 before `tl.sum`; the guide also says the interpreter does not run bf16 arithmetic at all.
- **Timing the interpreter.** Its times measure Python, not the kernel.

## References

- Triton tutorials (checked 2026-12-05): [01 vector add](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html), [02 fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), [05 layer norm](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html), [03 matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) (kernel-engineer territory).
- [Debugging Triton](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) and the [triton.language reference](https://triton-lang.org/main/python-api/triton.language.html).
- P. Tillet, H. T. Kung, D. Cox, *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*, MAPL 2019. https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf
- [triton on PyPI](https://pypi.org/project/triton/), [triton-lang/triton](https://github.com/triton-lang/triton), [triton-windows](https://github.com/triton-lang/triton-windows); [triton-viz](https://github.com/Deep-Learning-Profiling-Tools/triton-viz) for visualising memory access.
- Liger Kernel v0.8.6, [`ops/rms_norm.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/rms_norm.py).
- Lessons [02.1](../module-02/lesson-01.md) (roofline, byte counting) and [02.2](../module-02/lesson-02.md) (fusion, torch.compile). The parent course's lesson 08.4 wrote a first Triton kernel; this lesson assumes nothing from it.

## Next

[21.2 · Reading a production kernel: Liger's cross-entropy](lesson-02.md)
