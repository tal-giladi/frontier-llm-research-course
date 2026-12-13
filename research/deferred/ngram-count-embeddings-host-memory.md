# The COUNT: n-gram count embeddings stored in host memory as a pretraining addition

- **Topic ID:** ngram-count-embeddings-host-memory
- **Status:** WAIT
- **Next review:** 2027-01-10
- **Course change:** none
- **Candidates:** C-20261015-02, C-20261206-01

## Summary

Adds n-gram count embeddings kept in CPU memory to pretraining, claimed to be compute-cheap and adaptable without training.

## Evidence

- https://arxiv.org/abs/2610.20456 — single paper, no code.
- Related signal: the Qwen4 preview recorded in W39 also used an offloadable N-gram lookup embedding table.
- https://huggingface.co/Qwen/Qwen4-35B-A3B — Qwen4-35B-A3B model card and https://huggingface.co/blog/qwen4: per-layer n-gram embedding (10M entries, ~20.5B parameters) at layer 2, 'without extra compute or accelerator memory' (company claim, no ablation). Same release has a 4-stream gated residual and Qwen Sparse Attention (C-20261206-01, 2026-12-06).

## What would change the decision

Independent reproduction or a second major model using host-memory n-gram tables with a published ablation; then a Module 12 extension.

## History

- 2026-10-18 — WAIT — interesting systems trade-off, single paper — weekly/2026-W42.md — candidates C-20261015-02
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT (evidence added, review date unchanged) — Qwen4-35B-A3B is an Apache-2.0 release with a 20.5B-parameter per-layer n-gram table, but there is no technical report or ablation, so the stated bar (second major model with a published ablation) is half met — weekly/2026-W49.md — candidates C-20261206-01
- 2026-12-13 — WAIT — re-judged against this course: 06.4 (conditional memory, Engram) already teaches lookup memory, so the delta is host-memory count tables; Qwen4-35B-A3B ships one but no technical report or ablation appeared this week — weekly/2026-W50.md
