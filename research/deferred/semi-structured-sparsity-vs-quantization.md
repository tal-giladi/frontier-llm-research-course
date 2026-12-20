# Is 2:4 sparsity still worth it? Semi-structured sparsity vs lower precision for LLM inference

- **Topic ID:** semi-structured-sparsity-vs-quantization
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261022-02

## Summary

At a fixed bit-width and tensor-core tier, adding 2:4 sparsity is worse than dropping precision whenever a lower precision exists; at the lowest precision 2:4 still gives 1.3-1.7x on linear layers, but needs retraining.

## Evidence

- https://arxiv.org/abs/2610.28947 — single author, hardware-measured on three GPU generations; no code.

## What would change the decision

A course-author decision to add post-training quantization (see ternary-post-training-quantization), plus independent confirmation; then a worked trade-off example in that lesson.

Update 2026-11-30 (renumbering, requested by Tal outside the weekly cycle): the PTQ lesson that was 08.7 is now 08.8 (lessons/module-08/lesson-08.md); 08.7 is now speculative decoding, split out of 08.6. Wherever this file says 08.7 for PTQ, read 08.8.

## History

- 2026-10-25 — WAIT — single paper for a foundation (PTQ) the course does not have — weekly/2026-W43.md — candidates C-20261022-02
- 2026-11-15 — WAIT — the PTQ foundation it depended on now exists (08.7); re-judge against it on its own evidence at the scheduled review — weekly/2026-W46.md — candidates none new
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-20 — WAIT — home is 15.4 (KV and weight quantisation for serving), which exists; still no independent confirmation of the trade-off result — weekly/2026-W51.md
