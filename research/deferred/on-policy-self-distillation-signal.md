# What carries the teacher signal in on-policy (self-)distillation: privileged-context correctness, teacher proximity, and activation offsets

- **Topic ID:** on-policy-self-distillation-signal
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261201-03, C-20261202-03, C-20261205-02

## Summary

Three single papers on the same method taught in 13.2: the correctness of the privileged trajectory in on-policy self-distillation barely matters; a teacher's log-prob on the student's own tokens ('proximity') predicts distillation gain better than teacher strength; and privileged OPSD shifts thinking models by a question-independent residual offset whose removal recovers full-budget accuracy.

## Evidence

- https://arxiv.org/abs/2611.35936 — correct vs incorrect privileged context give nearly the same update directions (authors).
- https://arxiv.org/abs/2611.38593 — single author, 172 problems; a 'future self' teacher beat stronger teachers (authors).
- https://arxiv.org/abs/2612.04920 — activation offset and 'recentering' on Qwen3 / OLMo 3 (authors).

## What would change the decision

A second group confirming any one of the three findings, or a distillation stack (TRL, verl) adding a proximity check or offset correction; then a dated note and lab ablation in 13.2.

## History

- 2026-12-06 — WAIT — three distinct single-paper findings on one method; none reproduced or released with code — weekly/2026-W49.md — candidates C-20261201-03, C-20261202-03, C-20261205-02
