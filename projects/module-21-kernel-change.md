# Module 21 project — Modify, verify, measure, decide

Take one research-driven feature all the way through a fused kernel: add **logit soft-capping**
(Gemma 2 caps its final logits at $c = 30$; Liger's `softcap`) to the course cross-entropy kernel,
forward and gradient; prove it correct with the harness of lesson
[21.3](../lessons/module-21/lesson-03.md); measure it against eager PyTorch, torch.compile and Liger
v0.8.6 with the method of lesson [21.4](../lessons/module-21/lesson-04.md); and decide with a rule you
wrote down first. Then review a colleague's soft-capping pull request that "passes its tests" and
"is 2.1x faster".

**Time:** 5–7 hours attended. **Compute:** main path about 30 GPU-minutes on one H100 SXM or A100
(an L4 at a smaller shape works); free CPU for everything except the timings, which then come from the
Module 21 pilot, labelled as provided. Current Triton does not support the free T4. Files:
[`labs/module-21/project/`](../labs/module-21/project/) (`lab.py`, `run_project.py`, `pr_softcap.py`).

## The math to derive first

With $u_j = x_j / c$ and $z_j = c \tanh(u_j)$ (so $|z_j| < c$):

$$\ell = \log\sum_j e^{z_j} - z_y, \qquad \frac{\partial \ell}{\partial x_j} = \big(\text{softmax}(z)_j - [j = y]\big)\,\big(1 - \tanh^2 u_j\big)$$

Check by hand on $x = (1, 3, 2, 5)$, $y = 1$, $c = 4$: $z = 4\tanh(x/4) = (0.9797, 2.5406, 1.8485, 3.3931)$
(each to 4 decimals), and the chain-rule factors $1 - \tanh^2(x/4) = (0.9400, 0.5966, 0.7864, 0.2804)$.
`test_softcap_by_hand` checks your kernel on this row against the float64 reference.

## Deliverables

1. **The change.** `ce_softcap_kernel` in `lab.py` with capping in both passes and the chain-rule
   factor in the gradient (TODO 1). Two traps, both from reading Liger's kernel (v0.8.6, lines 163–165
   and 255–258): the masked lanes, and the precision of $1 - \tanh^2$ when $|u|$ is large.
2. **Correctness evidence.** `python labs/module-21/project/run_project.py`: the harness at $c = 30$ and
   $c = 5$, including a case where the cap binds (logits around $40\,\mathcal{N}(0, 1)$). Every case
   passes; paste the tables. `pytest labs/module-21/project` passes.
3. **Measurement** (main path): `run_project.py --measure --device cuda --rows 8192 --vocab 32768
   --dtype bf16 --rounds 30 --hw H100-SXM --out runs/m21/result.json` — the float64 gate for every arm,
   medians with intervals, paired speed-ups over eager and over torch.compile, the kernel's achieved
   bandwidth as a fraction of the roofline, and Liger's soft-capping arm if `liger-kernel==0.8.6` is
   installed. Add the number of Triton kernels torch.compile generated for the eager soft-capped loss
   (`TORCH_LOGS="output_code"`) and how many passes over the logits they make.
4. **Step-level estimate.** Amdahl: the kernel's saving as a fraction of Baseline-0's step at the same
   shape (lesson 02.1's model, or a measured step), labelled PROJECTED or measured.
5. **The decision**, by the rule of lesson 21.4, with its numbers.
6. **The review** of `pr_softcap.py` (debugging task below).
7. **Run cards** for every GPU run (`templates/run-card.md`): GPU SKU, driver, torch 2.14.1, Triton
   3.8.x, Liger version, cost.

## Experiment contract (fill in before deliverable 3)

Copy [`templates/experiment-contract.md`](../templates/experiment-contract.md) and fill every line.
Minimum content:

- **Question:** "At (8,192 × 32,768) bf16 logits on <GPU>, is the soft-capped course kernel worth
  keeping over torch.compile of the eager soft-capped loss, and over Liger v0.8.6's `softcap`?"
- **Hypothesis and status:** your expectation from the byte counts (21.2) and from compile's output
  code — stated before measuring; "may not appear against compile".
- **Baseline:** torch.compile of `F.cross_entropy(c * torch.tanh(logits.float() / c), y)`; eager as a
  second reference; Liger as the maintained option.
- **Changed variable:** the loss implementation. **Controlled:** logits and targets (1/8 ignored),
  $c = 30$, dtype, GPU, torch/Triton/Liger versions, warm-up and rounds, fresh copies outside the timed
  region.
- **Comparison axis:** equal work (forward and backward over the same logits).
- **Budget:** GPU-minutes per arm and the cost at your rental price.
- **Metrics and decision rule:** paired speed-up over compile with a 95% interval; the five-step rule of
  21.4 with your `min_gain`, written and dated now.
- **Correctness checks:** the harness (deliverable 2) and the float64 gate on every timed arm.
- **Fallback evidence:** the pilot's result, labelled as provided.
- **Limits:** one shape, one GPU, pinned versions; what a different vocabulary or Triton 3.9 might change.

## Debugging task

[`labs/module-21/project/pr_softcap.py`](../labs/module-21/project/pr_softcap.py) is a pull request
whose description says the tests pass and the kernel is 2.1x faster. Run
`python labs/module-21/project/run_project.py --review` (about 30 s on a laptop): the author's test
passes, the course harness fails almost everywhere. List every flaw — in the kernel, in the test and in
the claim — with the evidence for each, then fix the kernel.

<details>
<summary>Reference list of flaws</summary>

1. **The gradient has no chain-rule factor.** The second pass computes $\text{softmax}(z) - \text{onehot}$
   and stores it; it never multiplies by $1 - \tanh^2(x/c)$. The harness shows gradient errors of 1–55% of the largest gradient
   in every case, and a relative error of about 370 when the cap binds ($c = 5$, logits around
   $40\,\mathcal{N}(0,1)$), because there the true gradient is nearly zero.
2. **Masked lanes are not re-masked after the cap.** Padded lanes load `other=-inf`, and
   $c \tanh(-\infty / c) = -c$, not $-\infty$: every padded lane adds $e^{-c - m}$ to the sum. At $c = 30$
   that is invisible ($e^{-30}$); at $c = 5$ the loss is off by $1.6$–$4.3 \times 10^{-4}$ whenever $V$
   is not a multiple of BLOCK, and exact when it is (the "V = 2 * BLOCK" row: $10^{-10}$). Liger
   re-masks with `tl.where(X_offsets < n_cols, X_block, float("-inf"))` right after the cap (line 165).
3. **The author's test checks the loss only, at V = 128 and 256** — multiples of BLOCK = 64, so neither
   bug can show. It also uses only $c = 30$ with unit-scale logits, where the cap barely binds.
4. **The speed claim compares against eager only.** The question is whether the kernel beats
   torch.compile and Liger's existing `softcap`, which needs no new code at all.
5. **Two `do_bench` means.** Not interleaved, no interval, one run each (lesson 21.4).
6. **A speed-up of a wrong kernel.** No correctness gate before timing; a kernel that skips the
   chain-rule factor does less work and would look faster.
7. **No step-level number and no decision rule.** Even a correct 2.1x on the loss is a fraction of
   that at the step (Amdahl), and "ready to merge" was not tied to any pre-stated rule.

The fix for 1 and 2 is the reference solution's kernel. A further precision trap: computing the factor
as `1 - t * t` from an fp32 `t` close to ±1 cancels; the reference writes it as
$4\,\sigma(2u)\,\sigma(-2u)$ ($\sigma$ the sigmoid), which is the same quantity without the cancellation
— with `1 - t * t` the "cap binds" case fails the $10^{-5}$ gradient bound in this build ($2 \times 10^{-5}$).

</details>

## Written defence (1–2 pages)

1. Which harness case would have caught each of the PR's two kernel bugs first, and why did the
   author's test miss both?
2. Your soft-capped gradient passes at $c = 30$. Why is $c = 5$ with large logits the more important
   case, and what does it test that $c = 30$ does not?
3. Why must the tanh be written with `tl.sigmoid` for the interpreter, and does that change anything
   on the GPU? (Which is more accurate near $u = 0$, and does it matter at your tolerances?)
4. Your kernel over torch.compile: what is the interval, and what does your rule say? If you did not
   keep the kernel, what would have to change (shape, vocabulary, a feature compile cannot fuse) for the
   answer to flip?
5. Liger v0.8.6 already has `softcap`. Under what circumstances would you still keep your own kernel?
6. What did torch.compile's generated code do with the soft-capped loss: how many kernels, how many
   passes over the logits, where was the fp32 cast?
7. Which of your conclusions would you re-check after upgrading to torch 2.15 and Triton 3.9?

## Self-check against the rubric

Score each criterion of [`templates/experiment-rubric.md`](../templates/experiment-rubric.md) 0–2.

| # | Criterion | Done looks like here |
|---|---|---|
| 1 | Question and decision | The comparison question and the decision rule (with `min_gain`) are dated before the first GPU run. |
| 2 | Controls | Same logits, targets, $c$, dtype, GPU and versions for every arm; fresh copies outside the timed region. |
| 3 | Axis and budget parity | Equal work stated; every arm got the same warm-up and rounds; compile time reported separately. |
| 4 | Correctness | Harness tables at $c = 30$ and $c = 5$ all PASS; float64 gate per arm with numbers. |
| 5 | Uncertainty | Every time has a 95% interval; speed-ups are paired. |
| 6 | Conclusion matches evidence | The decision follows the rule; GPU numbers you did not run are labelled as the pilot's. |
| 7 | Limits | One shape and one GPU; pinned versions; what would change the answer. |

A project passes at 10 of 14 with no zero. Whether your kernel wins is not a criterion: "use Liger" or
"use torch.compile" with sound evidence scores the same as "keep the kernel".
