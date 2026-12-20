# Rescaling before comparing format-trained and round-after FP4 models

- **Topic ID:** fp4-trained-vs-rounded-rescaling-confound
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261216-03

## Summary

Function-preserving per-coordinate rescaling of a model changes its NVFP4-rounded loss without changing its unrounded function; the paper reports that rescaling both arms removes most of the advantage claimed for training in NVFP4 over rounding after training.

## Evidence

- https://arxiv.org/abs/2612.19886 — the paper (2026-12-12); single small-scale study, no code.

## What would change the decision

Confirmation at larger scale or by a second group, or quantisation toolkits adopting pre-rounding rescaling for FP4 comparisons; then an 08.3 exercise on the confound.

## History

- 2026-12-20 — WAIT — single small-scale paper, no code; a good confound check for 08.3 once corroborated — weekly/2026-W51.md — candidates C-20261216-03
