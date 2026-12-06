# GraphForge: evidence-graph-anchored synthesis of agent training tasks

- **Topic ID:** agent-training-data-synthesis-graphforge
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261004-03, C-20261010-04, C-20261030-02, C-20261030-03

## Summary

Builds an evidence graph over a workspace of real files and derives both the task statement and its grading rubric from it, producing grounded, verifiable training tasks for file-reading, tool-using "working agents".

## Evidence

- https://arxiv.org/abs/2609.38923 — single paper; data/models claimed on Hugging Face, not verified.
- https://arxiv.org/abs/2610.10549 — Synthesis Through Simulation (STS, SAP): schema-free synthetic agent-training data from policy-enforcing simulated APIs; open-source repo URL not yet confirmed live.
- https://arxiv.org/abs/2610.37161 — WorkFactory: synthetic professional-task generation for agent training (authors' release).
- https://arxiv.org/abs/2610.37786 — WebAnything: automated reconstruction of web environments for agent training (authors' release) (W44).

## What would change the decision

Verified data release plus independent use, or a similar task-and-rubric synthesis method adopted by a major agent-training effort; home would be Module 19 or 11 (data).

## History

- 2026-10-04 — WAIT — plausible technique, single paper, release unverified — weekly/2026-W40.md — candidates C-20261004-03
- 2026-10-11 — WAIT — a second, independent synthetic agent-data pipeline (STS) adds signal but no reproduction or adoption; next review date unchanged — weekly/2026-W41.md — candidates C-20261010-04
- 2026-11-01 — WAIT — two more independent single-paper instances of verified synthetic task/environment generation for agent training; pattern recurring but no cross-adoption or reproduction; next review date unchanged — weekly/2026-W44.md — candidates C-20261030-02, C-20261030-03
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT — re-judged against this course (home would be 16.1, environments and verifiers); DR Tulu 2's simulated environments are a related but separate topic (agent-rl-simulated-search-environments); no cross-adoption yet — weekly/2026-W49.md — candidates none new
