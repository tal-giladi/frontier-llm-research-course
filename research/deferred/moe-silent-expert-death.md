# Silent expert death in sparse MoE pretraining and a transient first-layer LM auxiliary loss

- **Topic ID:** moe-silent-expert-death
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261215-02

## Summary

Lower-layer routed experts can stop contributing functionally during MoE pretraining while loss and load-balance curves look healthy; a lesion test and per-layer expert weight-norm tracking reveal it. The paper's fix is a temporary next-token loss on the first MoE layer, decayed to zero over a few thousand steps.

## Evidence

- https://arxiv.org/abs/2612.17604 — the paper (2026-12-10); single group, no code or data release.

## What would change the decision

A second group reporting the same early-layer collapse (or its absence) on another MoE family, or code; then an exercise in 06.x or 07.5 (lesion the early experts of the course MoE checkpoint).

## History

- 2026-12-20 — WAIT — single paper, no code; the diagnostic is teachable but the failure is not yet shown outside one setup; home 06.x / 07.5 — weekly/2026-W51.md — candidates C-20261215-02
