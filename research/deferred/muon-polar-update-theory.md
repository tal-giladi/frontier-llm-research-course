# A quadratic lens on Muon's polar update: when orthogonalization helps, and why few Newton-Schulz steps can beat exact

- **Topic ID:** muon-polar-update-theory
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none (Muon is taught in 03.4)
- **Candidates:** C-20261025-02

## Summary

On matrix quadratics PolarGD behaves like GD preconditioned by the iterate, so tiny singular values slow it; Muon's inexact Newton-Schulz treats them more like GD and can converge faster than exact orthogonalization. About a quarter of attention singular values in a Muon-trained transformer fall in that regime (authors).

## Evidence

- https://arxiv.org/abs/2610.30280 — Richtarik/Orvieto group; ICML 2026 workshop version; no code.

## What would change the decision

Main-venue acceptance or independent reproduction of the singular-value measurement; then a dated theory extension of 03.4 that can be checked with code/src/llmre/optim/muon.py on a toy quadratic.

## History

- 2026-10-25 — WAIT — credible theory bearing on taught code, but workshop-level evidence only — weekly/2026-W43.md — candidates C-20261025-02
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-20 — WAIT — home is 07.1 (Muon from scratch; the parent's 03.4 and code/src/llmre paths do not apply here); still workshop-level evidence — weekly/2026-W51.md
