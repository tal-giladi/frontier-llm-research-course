# Ares: spectral adaptive-rank optimizer exploiting gradient-subspace collapse in RLVR

- **Topic ID:** rlvr-spectral-adaptive-rank-optimizer
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261015-03

## Summary

Claims RLVR gradients concentrate in a low-rank subspace and builds an adaptive-rank spectral optimizer around it.

## Evidence

- https://arxiv.org/abs/2610.16533 — single paper with code.

## What would change the decision

Independent reproduction of the subspace-collapse plot or adoption in an RL library; would build on the new Muon lesson 03.4 and on 16.1-16.2.

## History

- 2026-10-18 — WAIT — single paper; now has a natural home after 03.4 if it holds up — weekly/2026-W42.md — candidates C-20261015-03
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: home would be Module 7 (Muon) with 14.x; no reproduction or RL-library adoption — weekly/2026-W50.md
