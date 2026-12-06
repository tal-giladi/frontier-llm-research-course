# Learning-rate transfer for GRPO post-training under CompleteP (width and depth)

- **Topic ID:** rl-hyperparameter-transfer-completep
- **Status:** WAIT
- **Next review:** 2027-01-17
- **Course change:** none
- **Candidates:** C-20261204-03

## Summary

Shows the GRPO objective is compatible with CompleteP and that learning rates tuned small transfer more reliably across width and depth during RLVR than under standard parameterization, up to 3.6B.

## Evidence

- https://arxiv.org/abs/2612.02728 — single paper, abstract gives no numbers; requires a base model trained under CompleteP.

## What would change the decision

Numbers in the full paper plus a second group or an RL stack supporting parameterization-aware LR scaling; then an extension note in 07.3.

## History

- 2026-12-06 — WAIT — small scale, single paper, needs a CompleteP-trained base that open checkpoints do not have — weekly/2026-W49.md — candidates C-20261204-03
