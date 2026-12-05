---
id: "21.4"
module: 21
minutes: 40
practice_minutes: 75
prerequisites: ["21.3", "02.4"]
objectives:
  - Explain what `triton.testing.do_bench` measures (time budgets in ms, L2 flush, CUDA events, the mean by default) and why the course's interleaved, paired method is the one to use for a decision.
  - Convert a measured kernel time into achieved bandwidth and a fraction of the roofline, and into a step-level gain with Amdahl's law.
  - Compare a hand kernel with eager PyTorch, torch.compile and Liger at the real shape, after a correctness gate, and read the Triton that torch.compile generated with `TORCH_LOGS="output_code"`.
  - Register a Triton kernel with `torch.library.triton_op`, `wrap_triton` and `register_autograd` so it composes with autograd and torch.compile, and say what breaks without it.
  - Apply a pre-stated rule to choose between a hand kernel, torch.compile, Liger, and asking a kernel engineer.
volatility: implementation
sources:
  - title: "triton.testing.do_bench (Triton 3.8 API reference; signature and source read from the installed wheel)"
    url: https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html
  - title: "PyTorch tutorial — Using User-Defined Triton Kernels with torch.compile (triton_op, wrap_triton, register_autograd; PyTorch 2.6+)"
    url: https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html
  - title: "PyTorch 2.15 — torch._logging / TORCH_LOGS (output_code)"
    url: https://docs.pytorch.org/docs/2.15/logging.html
  - title: "PyTorch — torch.library (triton_op, wrap_triton, register_autograd, register_kernel)"
    url: https://docs.pytorch.org/docs/stable/library.html
  - title: "Liger Kernel v0.8.6 — src/liger_kernel/ops/cross_entropy.py"
    url: https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py
  - title: "NVIDIA H100 Tensor Core GPU — specifications (H100 SXM 3.35 TB/s)"
    url: https://www.nvidia.com/en-us/data-center/h100/
last_verified: "2026-12-05"
---

# 21.4 · Is it worth it? Measuring and integrating a kernel

A correct kernel is not yet a useful one. This lesson measures it: first how Triton's own `do_bench` times a kernel and why the course's interleaved, paired method from lesson 02.4 is the one to decide with; then achieved bandwidth against the roofline; then the comparison that matters — your kernel against eager PyTorch, torch.compile and Liger at the real shape. It ends with the two things that make a kernel usable in a real training stack: registering it as a PyTorch operator so torch.compile can trace it, and a rule for when to keep it, when to drop it, and when to ask a kernel engineer.

## Why this matters at a frontier lab

Every hand-written kernel is code someone must maintain across Triton, PyTorch and GPU generations: Triton dropped Volta and Turing support in 3.3, Liger's launcher already branches on Hopper, Blackwell and AMD for its warp counts. A kernel earns that cost only if it beats the alternatives that cost nothing to maintain — `torch.compile`, which generates Triton for the same fusion automatically, and a maintained library like Liger — by a margin you can show. Research engineers who skip this step end up owning a kernel that is 3% faster than compile in a microbenchmark, 0% faster in the training step, and broken by the next Triton release.

## The idea

### What `do_bench` measures

`triton.testing.do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean")` (Triton 3.8, source read from the installed wheel):

1. Runs `fn` once and synchronises, then times 5 runs to estimate one call's cost.
2. Converts `warmup` and `rep` — **milliseconds of budget, not counts** — into numbers of calls: $\max(1, \text{warmup}/\text{estimate})$ and $\max(1, \text{rep}/\text{estimate})$.
3. Before every timed call, **clears the L2 cache** (writes a large buffer) and sets the tensors in `grad_to_none` to `.grad = None`.
4. Times each call with a pair of CUDA events, synchronises once at the end, and returns the **mean** by default (also "median", "min", "max", "all", or `quantiles`).

That is a good microbenchmark of one kernel: warm, synchronised, cache effects removed. What it is not is a comparison. Two `do_bench` calls run one after the other, so any drift — clocks, temperature, another tenant — hits them differently; it reports a mean, which one spike can move; and it gives no interval. Lesson 02.4's method is built for comparisons: arms interleaved round by round on the same inputs, per-round ratios, the median ratio with a bootstrap interval, a rule written down first. Use `do_bench` to look at one kernel; use `frontierlab.perf.interleaved` and `speedup` to decide.

> [!WARNING]
> Interpreter timings are meaningless. On a CPU with `TRITON_INTERPRET=1`, `do_bench` cannot run (in this build it raised `RuntimeError: 0 active drivers`), and timing the interpreted kernel with any other timer measures Python and NumPy. In this build the interpreted course kernel took 393 ms on a (64, 1000) fp32 problem that eager PyTorch did in 1.5 ms on the same CPU. Neither number says anything about a GPU.

### Achieved bandwidth

A memory-bound kernel's natural score is the bandwidth it achieved: the bytes it must move (lesson 21.2's count) divided by the measured time, compared with the datasheet bandwidth $W$:

$$\text{fraction of roofline} = \frac{Q / t_\text{measured}}{W}$$

Well-written row-wise kernels reach a large fraction of $W$ on big rows; a low fraction means launch overhead (too little work), too few programs, or bytes your count missed. A fraction above 1 means your byte count is wrong (the data came from cache) or the timer is.

### torch.compile is the first alternative, and you can read what it wrote

Lesson 02.2 showed `torch.compile` fusing elementwise chains. For the eager loss `F.cross_entropy(logits.float(), y)` it generates Triton kernels for the log-softmax and its backward. You can read them: run with `TORCH_LOGS="output_code"` and the generated Python module with the Triton source is printed. Inductor names its kernels by category (PyTorch 2.14 source, `torch/_inductor/codegen/triton.py`): `triton_poi_fused_...` for pointwise kernels, `triton_red_fused_...` for reductions that loop over a long row, `triton_per_fused_...` for "persistent" reductions that hold the whole row at once, decorated with `@triton_heuristics.pointwise`, `.reduction` or `.persistent_reduction`. Read them with lesson 21.1's eyes: how many kernels, how many passes over the $(BT, V)$ logits, where the fp32 cast happens, whether the gradient is written separately. If compile already makes two passes over the logits, a hand kernel has little left to win.

### Registering a kernel so torch.compile can see it

Calling a Triton kernel from Python inside a compiled region does not work well: Dynamo cannot trace into a raw launch. The supported path since PyTorch 2.6 is `torch.library.triton_op` (PyTorch tutorial "Using User-Defined Triton Kernels with torch.compile"):

```python
from torch.library import triton_op, wrap_triton

@triton_op("frontierlab::course_ce", mutates_args={})
def course_ce(logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    grad = logits.contiguous().clone()
    ...
    wrap_triton(ce_kernel)[(n,)](grad, grad.stride(0), target, per_row, v, n_valid, ignore_index,
                                 MEAN=True, HAS_GRAD=True, BLOCK=block_size(v), COUNT_PTR=True)
    return per_row.sum(), grad

course_ce.register_autograd(_backward, setup_context=_setup_context)
```

(`labs/common/frontierlab/kernels/torchop.py`.) Four decisions in those lines:

- **`wrap_triton(kernel)[grid](...)`** is what lets the tracer record the launch as a graph node with its arguments instead of an opaque call.
- **`mutates_args={}`** promises the op changes none of its inputs. Liger's trick of writing the gradient over the logits would break that promise; the op copies the logits and returns the gradient instead. One extra $(BT, V)$ buffer buys an op that behaves like any other.
- **No `.item()` inside.** Liger's launcher computes `n_non_ignore` with `.item()`, a device-to-host sync that a compiled graph cannot contain. Here the count stays a 1-element tensor on the device and the kernel loads it (the `COUNT_PTR` constexpr in `ce_kernel`).
- **`register_autograd`** attaches the backward (the tutorial prefers it to `torch.autograd.Function`); the backward must itself be PyTorch ops or other `triton_op`s. Under compile, only the `configs`, `key`, `restore_value` and `reset_to_zero` arguments of `triton.autotune` are supported.

One more fact, from the torch 2.14.1 source (`torch/_library/triton.py`): with `TRITON_INTERPRET=1`, `wrap_triton` returns the interpreted kernel unchanged. Eager calls of the op work on a CPU (the lab does this); tracing it under `torch.compile` does not, so compiled tests of a `triton_op` need a GPU. A production op registers a CPU fallback made of PyTorch ops with `register_kernel`.

### The decision

Four options, in order of maintenance cost: a maintained library kernel (Liger), `torch.compile`, your own hand kernel, a kernel engineer's time. The course's rule, stated before measuring:

1. **Reject** if the correctness harness fails. Nothing else matters.
2. **Ask a kernel engineer** if the change sits in a compute-bound kernel — inside a GEMM, an attention inner loop, anything whose speed depends on tiling, tensor-core layouts or pipelining. That is out of scope for this module and for a research engineer's afternoon.
3. **Use Liger** (or the maintained library) if it already offers the feature: it is tested across GPUs and versions by people whose job that is.
4. **Keep the hand kernel** only if the lower end of its paired speed-up interval over torch.compile, at the real shape, is at least 1.10 — and the gain survives Amdahl at the step level.
5. Otherwise **use torch.compile**.

## Worked example

### do_bench's mean against the paired median

Ten interleaved rounds, ms per call; in round 7 a background job slowed both arms, unequally:

| round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1.00 | 1.02 | 0.99 | 1.01 | 1.00 | 1.03 | **9.00** | 1.00 | 0.98 | 1.01 |
| new | 0.80 | 0.81 | 0.79 | 0.80 | 0.80 | 0.82 | **4.00** | 0.80 | 0.79 | 0.81 |

Means: $18.04/10 = 1.804$ ms and $11.22/10 = 1.122$ ms, a ratio of $1.61$ — what two `do_bench` means would report if the spike landed like this. Per-round ratios are all $1.24$–$1.26$ except round 7 ($2.25$); their median is $1.25$, with a 95% bootstrap interval of $[1.25, 1.26]$. The paired median ignores the spike; the ratio of means is 29% too optimistic. (These are the lab's test numbers.)

### Achieved bandwidth at Baseline-0's shape

$BT = 8{,}192$, $V = 32{,}768$, bf16, gradients on: lesson 21.2 counted $Q = 1.611$ GB, a roofline floor of $0.481$ ms on an H100 SXM (3.35 TB/s). If the kernel measures $0.60$ ms: $1.611 / 0.60 \times 10^{-3} = 2{,}685$ GB/s, $80\%$ of the roofline. If it measures $1.2$ ms: $40\%$, and the first suspect is too few bytes per program or the launch configuration — not the math. Both times are hypothetical, to show the arithmetic; the pilot measures the real one.

### From op to step

From lesson 02.1's per-op model, Baseline-0's step at $B = 8$, $T = 1024$ on an H100 has a lower bound of about 11.4 ms. The eager loss model moves 7.52 GB (2.24 ms at the roofline), the fused kernel 1.61 GB (0.48 ms). If the step ran at its bounds, the saving would be $1.76$ ms of $11.4$, a $1.18\times$ step speed-up at most — and only if torch.compile had not already fused part of the eager loss. PROJECTED, from the course's byte models; the pilot measures eager, compile and kernel at this shape.

### The rule on three outcomes

- Harness passes, Liger has z-loss, compile is 1.3× slower than Liger: **use Liger** (rule 3).
- Harness passes, no library has your new loss term, your kernel over compile: $1.04\times$, 95% CI $[0.98, 1.09]$: **use torch.compile** (lower end $0.98 < 1.10$).
- The change needs a new term inside FlashAttention's inner loop: **ask a kernel engineer** (rule 2), whatever the microbenchmark says.

## Shapes and cost

| Tensor | Shape | dtype | Device |
|---|---|---|---|
| logits (main path) | (8,192, 32,768) | bf16 | GPU, 537 MB |
| targets | (8,192,) | int64 | GPU; 1/8 of rows set to −100 in the benchmark |
| gradient (op output) | (8,192, 32,768) | bf16 | GPU; the op's extra buffer (in place in Liger) |
| per-row loss | (8,192,) | fp32 | GPU |
| `n_valid` (op) | (1,) | fp32 | GPU — stays on the device, no host sync |
| logits (free CPU) | (64, 1,000) | fp32 | CPU, interpreter |

Bytes per arm and step-level shares are in the worked example. The benchmark itself: 5 warm-up and 30 timed interleaved rounds per arm, each a forward and backward over 537 MB — a few seconds per arm on an H100, plus compile time for the two compiled arms (reported separately, lesson 02.4).

## Build it

```python
import frontierlab.kernels
from frontierlab.kernels.torchop import cross_entropy_op          # the registered op
from frontierlab.kernels import cost
from frontierlab.perf.timing import interleaved, speedup

loss = cross_entropy_op(logits, target)                           # differentiable; composes with compile
res = interleaved({"compiled": step_compiled, "course_op": step_op}, warmup=5, rounds=30, device="cuda",
                  setup=fresh_copies)                             # setup runs outside the timed region
print(speedup(res["compiled"], res["course_op"]))                 # paired median and 95% CI
q = cost.ce_kernel_bytes(8192, 32768, 2)                          # bytes the kernel must move
print(q / res["course_op"].median / 3.35e12)                      # fraction of the H100's bandwidth
```

`labs/module-21/lesson-04/bench_kernels.py` does all of it: the float64 correctness gate on every arm, interleaved timing of eager, compiled, course kernel, course op under compile and Liger (if `liger-kernel==0.8.6` is installed), paired speed-ups over eager and over compile, the kernel's achieved bandwidth, and `do_bench` numbers for contrast. The op's eager path is tested on CPU in `labs/common/tests/test_kernels.py` (forward, backward, and that it mutates nothing).

## What the evidence says

- **PUBLICLY DOCUMENTED.** `do_bench`'s behaviour (Triton 3.8 source and API page); `triton_op`, `wrap_triton`, `register_autograd`, the autotune restrictions and the CPU-fallback requirement (PyTorch tutorial, checked 2026-12-05); `TORCH_LOGS="output_code"` (PyTorch 2.15 logging docs); Inductor's kernel naming (torch 2.14.1 source); the interpreter behaviour of `wrap_triton` (torch 2.14.1 source).
- **REASONABLE INDUSTRY PRACTICE.** Comparing a hand kernel against torch.compile and a maintained library at the production shape before adopting it; preferring the maintained option on a tie. The 1.10 threshold is this course's choice, not a standard; set your own and write it down first.
- **ESTABLISHED (lesson 02.4).** Interleaved, paired comparisons with intervals for performance decisions.
- **Measured here, CPU only:** the correctness gate (eager, course kernel and course op all pass against float64 at (64, 1000) fp32, relative errors below $10^{-7}$) and the interpreter's 393 ms against eager's 1.5 ms (16-thread Windows laptop, torch 2.14.1+cpu, triton-windows 3.8.0.post29), which shows only that interpreter time is not kernel time. All GPU numbers are PROJECTED until the Module 21 pilot.

## Lab

### Experiment contract

- **Question:** at Baseline-0's main-path loss shape, is the course cross-entropy kernel (as a registered op under torch.compile) worth keeping over torch.compile of the eager loss and over Liger v0.8.6?
- **Hypothesis and status:** the kernel moves about $4.7\times$ fewer bytes than the eager model, so it beats eager clearly; against torch.compile the gain is unknown (compile also fuses) — reported effect for eager, may not appear against compile.
- **Baseline:** torch.compile of `F.cross_entropy(logits.float(), y)` (PyTorch 2.14.1, default mode); eager as a second reference.
- **Changed variable:** the loss implementation. **Controlled:** the same logits and targets (1/8 ignored) for every arm, fresh copies before each round outside the timed region, dtype, GPU, torch and Triton versions, warm-up and round counts.
- **Comparison axis:** equal work (same rows, vocabulary, forward and backward).
- **Budget:** main path 1× H100 SXM or A100, about 15 GPU-minutes; free CPU about 30 s (gate only).
- **Metrics and decision rule:** median time per arm over 30 interleaved rounds after 5 warm-up rounds; paired speed-up over compile with a 95% bootstrap interval; achieved bandwidth of the kernel alone. Rule: the five-step rule in "The decision", with `min_gain = 1.10`.
- **Correctness checks:** every arm passes the float64 gate (loss relative error $\le 10^{-4}$, gradient within the dtype tolerance of 21.3) before it is timed; a failing arm is excluded and reported.
- **Fallback evidence:** the Module 21 pilot's GPU result, labelled as provided, if you have no Ampere-or-newer GPU.
- **Limits:** one shape and one GPU; the step-level effect follows only through Amdahl; Triton and PyTorch versions pinned (2.14.1 / 3.8); results on 2.15 / 3.9 may differ.

**Folder:** [`labs/module-21/lesson-04/`](../../labs/module-21/) · **Time:** about 75 minutes · **Pass check:** `pytest labs/module-21/lesson-04` passes; your report states the decision the rule gives, with its numbers (or the pilot's, labelled).

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× H100 SXM or A100 80 GB (an L4 works at a smaller shape), about 15 GPU-minutes | `bench_kernels.py --device cuda --rows 8192 --vocab 32768 --dtype bf16 --rounds 30 --hw H100-SXM --out runs/l214/result.json`, then `TORCH_LOGS="output_code"` with `--only compiled --rounds 3` (not run in this build; part of the Module 21 pilot) |
| Free GPU (Colab/Kaggle T4) | T4 | not supported by current Triton; use the CPU variant and the pilot's numbers. A paid Colab L4 or A100 runs the main path |
| Free CPU | laptop; `bench_kernels.py` measured at about 25 s, the reference tests at about 22 s (16-thread Windows 11 laptop, torch 2.14.1+cpu, triton-windows 3.8.0.post29) | steps 1–4; step 5 with the pilot's numbers |

1. **Bandwidth.** Implement `bandwidth_report` (TODO 1) and check the worked example's 80%.
2. **Statistics.** Implement `compare_statistics` (TODO 2) with `frontierlab.perf.timing.speedup`. Then change round 7 so the spike hits only the new arm, and see which statistic notices.
3. **Register a kernel.** Register the fused RMSNorm forward (`frontierlab.kernels.rmsnorm.rmsnorm_fwd_kernel`) as `lab21::rmsnorm` with `triton_op`, launch it through `wrap_triton`, and attach a PyTorch backward with `register_autograd` (TODO 3; the formulas are in `lab.py`). The test checks the forward and both gradients against float64 autograd. This is the common real pattern: a fused kernel forward, a PyTorch backward, until the backward is worth fusing too.
4. **The rule.** Implement `decide` (TODO 4) exactly as stated, and write your `min_gain` in your notes before step 5.
5. **Measure and decide.** Run `bench_kernels.py` (main path) or read the pilot's result. Report: each arm's median with interval, the paired speed-ups over compile, the kernel's fraction of the roofline, the number of Triton kernels and passes over the logits in compile's output code, and the decision. Then one sentence on what `do_bench` alone would have told you.

<details>
<summary>Hint for TODO 2</summary>

`speedup` takes two `Timing` objects with samples in seconds: `Timing([t / 1e3 for t in base_ms])`. With equal sample counts it pairs them round by round and returns `{"speedup": ..., "ci": (lo, hi)}`.

</details>

<details>
<summary>Hint for TODO 3</summary>

Follow `frontierlab/kernels/torchop.py` line by line: the decorator, `x.contiguous()`, `torch.empty_like`, `wrap_triton(rmsnorm_fwd_kernel)[(n_rows,)](y, y.stride(0), x, x.stride(0), w, rstd, n_cols, eps, BLOCK=...)`. In `setup_context(ctx, inputs, output)`, `inputs` is `(x, w, eps)` and `output` is `(y, rstd)`. The backward receives one gradient per output; ignore the one for `rstd` and return `(dx, dw, None)`.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-21/lesson-04/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-21/lesson-04`.

</details>

## Common mistakes

- **Comparing against eager only.** Eager is the easiest baseline to beat. The question is whether the kernel beats torch.compile and the maintained library.
- **Two `do_bench` means as a speed-up.** Not interleaved, no interval, one spike moves it. Fine for looking, not for deciding.
- **Forgetting `warmup` and `rep` are milliseconds.** `do_bench(fn, warmup=5, rep=20)` is 5 and 20 ms of budget, not 5 and 20 calls.
- **Timing the interpreter.** It measures Python.
- **Calling a raw kernel inside a compiled function**, or a `.item()` inside a `triton_op`. Register the op, launch through `wrap_triton`, keep counts on the device.
- **Declaring `mutates_args={}` and then writing into an input.** The compiler trusts the declaration; an in-place write it does not know about corrupts results silently.
- **Keeping a kernel for a 3% microbenchmark gain.** Apply Amdahl at the step level and the maintenance cost; below the rule's threshold, delete it.

## References

- `triton.testing.do_bench`: [API reference](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html); behaviour described from the Triton 3.8 source (`triton/testing.py`).
- PyTorch tutorial, [Using User-Defined Triton Kernels with torch.compile](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html); [torch.library](https://docs.pytorch.org/docs/stable/library.html); [logging and TORCH_LOGS](https://docs.pytorch.org/docs/2.15/logging.html).
- Liger Kernel v0.8.6, [`ops/cross_entropy.py`](https://github.com/linkedin/Liger-Kernel/blob/v0.8.6/src/liger_kernel/ops/cross_entropy.py) (launcher, `num_warps`, `.item()`).
- [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) (bandwidth used above).
- Lessons [02.4](../module-02/lesson-04.md) (benchmark method), [02.2](../module-02/lesson-02.md) (torch.compile), [21.2](lesson-02.md) (byte counts), [21.3](lesson-03.md) (the harness and tolerances).

## Next

The module project: [Modify, verify, measure, decide](../../projects/module-21-kernel-change.md).
