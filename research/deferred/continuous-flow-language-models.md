# Large Flow Language Models (Lafa): continuous flow LMs initialized from AR checkpoints, with self-speculative decoding

- **Topic ID:** continuous-flow-language-models
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261021-02, C-20261205-04

## Summary

Blockwise continuous-flow LMs (causal across blocks, flow within) scaled to 8B on under 30B tokens from AR checkpoints; distillable to few-step flow maps; self-speculative decoding reported at 2.54x AR throughput (authors).

## Evidence

- https://arxiv.org/abs/2610.28559 — single paper; code at https://github.com/lafa-gh/large-flow-lms.
- https://arxiv.org/abs/2612.06003 — FLUNG 8B (Black Forest Labs), trained from scratch on ~1T tokens; weights https://huggingface.co/black-forest-labs/flung-8b (CC BY-NC 4.0); not reproduced (C-20261205-04, 2026-12-06).

## What would change the decision

A course decision on non-autoregressive generation paradigms (discrete diffusion vs flow), plus independent reproduction or adoption.

## History

- 2026-10-25 — WAIT — a new paradigm signal, not a teachable settled mechanism; one day old — weekly/2026-W43.md — candidates C-20261021-02
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT (evidence added, review date unchanged) — FLUNG 8B is a from-scratch flow LM with open weights and a controlled 1B comparison against discrete diffusion; the non-AR scope question for Tal is still open — weekly/2026-W49.md — candidates C-20261205-04
- 2026-12-20 — WAIT — re-judged against this course: 06.7 already teaches non-autoregressive generation (masked diffusion, LLaDA), so the parent's paradigm question is settled here and the home is a dated 06.7 extension; still no independent reproduction of the flow-LM results — weekly/2026-W51.md
