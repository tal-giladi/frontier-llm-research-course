# SPARE: per-layer MoE expert-pruning budgets from routing entropy

- **Topic ID:** moe-expert-pruning-routing-entropy
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261025-03

## Summary

Training-free, selector-agnostic allocation of how many experts to prune per layer: layers with more diffuse routing (higher entropy of normalized top-K gates) are pruned more. Beats uniform allocation on Mixtral, Qwen3 and DeepSeek families at equal budget (authors).

## Evidence

- https://arxiv.org/abs/2610.29662 — single paper, no code.

## What would change the decision

Independent reproduction or adoption in an MoE compression toolkit, plus a course decision on deployment compression; then an extension of 12.4.

## History

- 2026-10-25 — WAIT — single paper for a deployment topic the course does not yet cover — weekly/2026-W43.md — candidates C-20261025-03
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-20 — WAIT — home would be 15.4 (serving compression) with MoE from 06.x; still a single paper, no toolkit adoption — weekly/2026-W51.md
