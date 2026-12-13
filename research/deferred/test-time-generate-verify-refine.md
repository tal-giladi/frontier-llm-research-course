# GenCorrect: generate-verify-refine test-time pipelines for olympiad-level reasoning (Nemotron)

- **Topic ID:** test-time-generate-verify-refine
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261012-04

## Summary

Iterative generate, self-verify and refine loop at test time, reported to reach gold-level IMO/IOI results with released code and checkpoints.

## Evidence

- https://huggingface.co/blog/nvidia/nemotron-ioi-and-imo-2026 — NVIDIA's own report; IMO results externally graded; IOI run unofficial (company claim).

## What would change the decision

Independent reproduction of the gains outside competition settings, or a published ablation separating the loop from the base model; then an extension of 17.1.

## History

- 2026-10-18 — WAIT — single-organization report; mechanism overlaps 17.1-17.2 and its generality is unshown — weekly/2026-W42.md — candidates C-20261012-04
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: home is Module 15 (inference compute allocation); no independent reproduction or ablation separating the loop from the base model — weekly/2026-W50.md
