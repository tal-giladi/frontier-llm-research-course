# Neuron-level circuit size scales roughly as 1/learning-rate: a recipe confound for circuit comparisons

- **Topic ID:** circuit-size-learning-rate-confound
- **Status:** WAIT
- **Next review:** 2027-01-17
- **Course change:** none
- **Candidates:** C-20261205-03

## Summary

In 35 small Llama-style models differing only in peak LR and seed, the minimal set of MLP neurons for a grammatical behaviour shrinks roughly in inverse proportion to LR while the number of residual directions stays about three.

## Evidence

- https://arxiv.org/abs/2612.05505 — single author, 90M–371M models; code at github.com/marcoshernanz/circuits-fewer-neurons (not opened).

## What would change the decision

Replication at larger scale or by a second group; then a common-mistakes note in Module 17 on comparing neuron-level circuit sizes across differently trained models.

## History

- 2026-12-06 — WAIT — single-author, small models, not reproduced — weekly/2026-W49.md — candidates C-20261205-03
