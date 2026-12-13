# Bitwise-deterministic large-scale pretraining (Megatron-Core): fingerprint-and-trace debugging

- **Topic ID:** bitwise-deterministic-training
- **Status:** ADD
- **Next review:** on new evidence
- **Course change:** lessons/module-01/lesson-05.md (dated section 'Update (2026-12-13): finding where two runs diverge' in The idea; lab step 6; two common mistakes; quiz q5)
- **Candidates:** C-20261009-05, C-20261025-01, C-20261118-01

## Summary

Making pretraining runs byte-for-byte reproducible at thousands of GPUs: ordered per-rank tensor fingerprints to find the first diverging step/rank/op, progressive tracing down to kernels, and deterministic kernel fixes, with the measured 'determinism tax'.

## Evidence

- https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/ — 2026-10-06; 800 deterministic steps at 2,432 GPUs on a trillion-parameter hybrid, overhead 17% -> 1.5% for one recipe (company claim); tracing workflow is Megatron-LM PR #7262, not confirmed merged.
- https://pytorch.org/blog/torchtitan-update-new-sota-models-performance-at-scale-titanrl/ — TorchTitan reports bitwise-matching eager vs graph training, deterministic pipeline parallelism, and batch-invariant trainer/generator log-probs (company claim). A second framework documenting determinism work, partly answering this topic's bar (W43).

## Evidence (added 2026-11-22)

- https://arxiv.org/abs/2611.21584 — CertiSum (Rhyner, Gao, de Lasa, Durvasula, Vijaykumar; U. Toronto / Vector Institute): FP32 accumulation of MXFP4 products is order-independent when every partial sum fits the 24-bit significand; outputs are certified by a bound and the rest recomputed exactly. 200-step Qwen3-8B-Base runs bit-identical across MI350X and GB200 and across DP/TP/CP layouts; +11.8-60.5% step latency over non-exact MXFP4 (authors). No code found. A hand-checkable teaching angle for 07.3: summation order matters only when a partial sum rounds.
- https://github.com/NVIDIA/Megatron-LM/pull/7262 — 'Add mcore-determinism-debug skill', merged into main 2026-10-30 (verified 2026-11-29): fingerprint every op in two supposedly bit-identical runs and diff the traces; recommends `torch.hash_tensor` with chunking because whole-tensor reductions can miss permutations; labeled docs-only.
- https://arxiv.org/abs/2611.28830 — 'hidden sensitivity' in pretraining: a 1e-5 weight perturbation gives 35.7% top-1 disagreement after 200 steps at near-identical loss (authors; daily 2026-11-22), a teaching point for why bitwise reproducibility is needed for debugging.

## Evidence (added 2026-12-13)

- https://arxiv.org/abs/2612.12468 — Certunda (Zhang, Dimitrov, Bojja Venkatakrishnan, Hamidi Dehshali; 2026-12-08): certified rounding for bit-identical inference; Llama-3.1-8B-Instruct identical on H100 and MI300X across batch sizes and TP degrees; 2-8% of linear outputs recomputed; small-batch decode 1.6-2.2x slower (authors). A second independent certified-rounding group after CertiSum.
- https://arxiv.org/abs/2612.14014 — BitExact LLM (Y. Mao, single author; 2026-12-08): integer-limb BF16 inference, 0-bit divergence across H100 Triton/cuBLAS and x86 CPU on seven checkpoints; 2.57-7.14 tok/s eager decode (author; code linked, not opened).
- Re-verified 2026-12-13: PR #7262 merged 2026-10-30 (commit 902feb8); NVIDIA post 2026-10-06 numbers (17% -> 2% -> 1.5% overhead; 800 steps at 2,432 GPUs); CertiSum abstract (11.8-60.5% overhead, MI350X/GB200 bit-identical).

## What would change the decision

PR #7262 merged, or a second framework/lab documenting a comparable determinism workflow. A debugging-methodology extension of 07.3 (reproducibility) would then fit, with a toy fingerprinting exercise.

Update 2026-11-29: trigger met. Queued behind the MTP foundation and FLy; candidate content: a toy fingerprint-and-diff exercise on the course GPT and CertiSum's 'summation order matters only when a partial sum rounds' argument.

Update 2026-12-13: ADDED as a dated section in 01.5 (this course's reproducibility lesson): fingerprint-diff-narrow workflow, permutation-blind hashes, 'order matters only when a partial sum rounds' worked in float32, cost figures labelled as company/author claims, and a CPU exercise (lab step 6, solution in the lesson) that finds the origin of a batch-invariance divergence with forward-hook fingerprints.

## History

- 2026-10-11 — WAIT — useful engineering methodology but single-vendor and its central tool is an unmerged PR — weekly/2026-W41.md — candidates C-20261009-05
- 2026-10-25 — WAIT — TorchTitan now documents comparable determinism work (a second framework), and batch invariance for RL is taught in the new 16.4; the pretraining fingerprint-and-trace workflow itself is still single-vendor; next review date unchanged — weekly/2026-W43.md — candidates C-20261025-01
- 2026-11-22 — WAIT (evidence added, review date unchanged) — CertiSum (C-20261118-01, U. Toronto/Vector) is a third, independent group documenting bitwise-identical training, across AMD/NVIDIA and DP/TP/CP layouts in MXFP4; no code or framework integration yet; judge at the scheduled 2026-11-29 review — weekly/2026-W47.md — candidates C-20261118-01
- 2026-11-29 — WAIT — both halves of the stated bar are now met (Megatron-LM PR #7262, the determinism-debug skill, merged 2026-10-30, docs-only; TorchTitan and CertiSum as further groups); qualifies as a 07.3 extension (fingerprint-and-trace debugging, order-independent accumulation) and waits only for the one-ADD budget — weekly/2026-W48.md
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT — re-judged against this course: 01.5 already teaches nondeterminism sources and a bitwise CPU rerun, so the delta is fingerprint-and-trace debugging and order-independent accumulation as a dated 01.5 extension; still qualified, first in the queue for next week's ADD budget — weekly/2026-W49.md — candidates none new
- 2026-12-13 — ADD — the stated bar was met on 2026-11-29 and two more independent bit-identical papers appeared this week (Certunda, BitExact); added as a dated 01.5 section with a CPU fingerprinting exercise and quiz q5 — weekly/2026-W50.md — candidates none staged (daily D rows 2026-12-10, 2026-12-11)
