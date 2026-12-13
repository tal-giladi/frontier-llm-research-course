# Summarising instead of dropping unselected keys in sparse attention (Level of Detail attention)

- **Topic ID:** sparse-attention-summary-keys-lod
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261208-01

## Summary

Training-free approximate attention that groups keys into similarity regions storing counts and key/value sums; closed regions enter the softmax as one summary logit $s(q,\bar k) + \log n$, routed regions are opened exactly, so every key is covered once and opening all regions recovers dense attention. It addresses a specific failure of top-k sparse attention: dropped keys vanish from the softmax normaliser.

## Evidence

- https://arxiv.org/abs/2612.06330 — Goldstein, Cheah, Shimose (2026-11-04): LongBench v2 and RULER 64K close to full attention on two 27-32B FP8 models in vLLM on MI325X; attention-only speed-ups of 4x to over 13x at 128K; no quality numbers at 128K; no matched-budget comparison with top-k/DSA/Quest (authors). Code: https://github.com/featherless-ai/LoD-paper (not opened).

## What would change the decision

A matched-budget comparison against top-k / DSA-style selection (by the authors or another group), or a serving engine adopting summary-based attention. Then a dated 05.2/05.3 extension: dropping vs summarising unselected keys, with the $\log n$ correction worked by hand and a toy-scale attention-output-error experiment.

## History

- 2026-12-13 — WAIT — single paper with code but no matched-budget sparse baseline and quality measured at a shorter length than the timing; a checkable mechanism for 05.2/05.3 if the comparison appears — weekly/2026-W50.md — candidates C-20261208-01
