# Pretraining loss vs post-trained capability: where loss-to-downstream prediction breaks

- **Topic ID:** loss-vs-posttrained-capability
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261208-02

## Summary

Paired pretraining-loss and aggregate-capability numbers for released frontier models show that post-training (RL, reasoning) moves capability at nearly fixed pretraining loss, so a loss-based downstream predictor has to condition on the post-training recipe.

## Evidence

- https://www.anthropic.com/research/measuring-capabilities-pacing-frontier — J. Kaplan (Anthropic, 2026-12-04): loss vs internal AECI for released models (e.g. near-identical loss for three Claude Sonnet versions with AECI 130/133/140); loss is per-lab on each lab's own held-out data, not comparable across labs; datasets and AECI construction not released (company claim; policy-motivated post).

## What would change the decision

A checkable analysis with data (Epoch's public ECI against published losses, or a paper with same-base-different-post-training checkpoints), or a second lab publishing comparable pairs. Then a dated caveat in 11.2 (predicting downstream capability) with a toy exercise: same base checkpoint, different post-training, equal loss, different task score.

## History

- 2026-12-13 — WAIT — a single company post with an internal, unreleased index and per-lab loss values; the caveat is real and fits 11.2, but the numbers cannot be checked — weekly/2026-W50.md — candidates C-20261208-02
