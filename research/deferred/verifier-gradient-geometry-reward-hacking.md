# Predicting reward hacking from verifier gradient geometry, not confusion-matrix statistics

- **Topic ID:** verifier-gradient-geometry-reward-hacking
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261217-01

## Summary

With a log-linear policy and at least four actions, two verifiers with identical false-positive and false-negative rates can drive policy-gradient RLVR to accuracy 1 and to accuracy 0; what decides it is how accepted-wrong and accepted-right completions align in gradient space. The paper simulates linearised RLVR on a bank of base-model completion gradients to rank verifiers.

## Evidence

- https://arxiv.org/abs/2612.24033 — the paper (2026-12-15), code linked; single group.
- https://arxiv.org/abs/2612.29096 — 'Count the constraints, not the tests' (daily 2026-12-20, C line): adjacent single paper on what limits RL from execution feedback.

## What would change the decision

A second group confirming the ranking gain at larger scale or with non-SGD optimizers, or an RL stack adopting a pre-training verifier check; the Proposition 1 counterexample alone could then be a dated 12.1 exercise.

## History

- 2026-12-20 — WAIT — two days old at staging, single paper; would sharpen 12.1's false-positive-rate method once corroborated — weekly/2026-W51.md — candidates C-20261217-01
