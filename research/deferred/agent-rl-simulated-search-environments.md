# Simulated local-search environments for deep-research agent RL, and the sim-to-real gap

- **Topic ID:** agent-rl-simulated-search-environments
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261204-02

## Summary

DR Tulu 2 trains deep-research agents only in per-task simulated environments (local corpus expanded with likely-queried pages), cutting search latency ~233x, and reports no gap against live-search training.

## Evidence

- https://arxiv.org/abs/2612.02821 — AI2/UW group; DR-Tulu2-4B best open agent on 9 of 10 benchmarks (authors); environments and model not yet linked.

## What would change the decision

Release of environments/model and an independent sim-vs-live measurement; then a 16.3 note on measuring environment fidelity before trusting simulated rollouts.

## History

- 2026-12-06 — WAIT — single paper; the sim-to-real claim is the authors' and the artefacts are not yet public — weekly/2026-W49.md — candidates C-20261204-02
