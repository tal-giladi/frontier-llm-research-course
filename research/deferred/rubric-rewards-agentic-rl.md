# Correctness-gated rubric / LLM-judge rewards for agentic RL

- **Topic ID:** rubric-rewards-agentic-rl
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261212-01

## Summary

LLM-judge rubrics used as a secondary reward in agentic SWE RL, gated on unit-test pass so they shape how a task is solved without trading off resolution. Design axis: universal rubrics, pairwise comparison with a reference agent, or generated task-specific rubrics; cost is RL step time and offline rubric generation; risk is judge exploitation.

## Evidence

- https://arxiv.org/abs/2612.16829 — Scalena et al. (Cohere, 2026-12-10): 30B-A3B MoE, CISPO, 436 tasks; rubric-gated runs keep SWE-bench Verified pass@1 within CIs while leftover scratch artifacts fall 29.5% -> 5.4%; step time 1.4x-3.3x of correctness-only; judge exploitation remains (company paper, no code).

## What would change the decision

Released rubrics or code, or a second group reproducing the gated-rubric result. Then a dated 16.1 or 16.4 extension: correctness-gated secondary rewards, with a toy judge-exploitation check (claimed vs actual verification).

## History

- 2026-12-13 — WAIT — single company paper without code; clean experimental design that fits 16.1/16.4, but no reproduction — weekly/2026-W50.md — candidates C-20261212-01
