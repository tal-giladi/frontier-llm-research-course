# MXFP8 attention can leak masked future tokens through block scales shared along the token axis

- **Topic ID:** mxfp8-attention-causality-leak
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261201-02

## Summary

A block scale that spans the token axis lets a masked future token change how earlier values are rounded, so earlier predictions depend on the future despite the mask. A prefix-vs-full-sequence prediction test detects it; the proposed fix uses token-local scales in mixed blocks.

## Evidence

- https://arxiv.org/abs/2611.36044 — single paper, no code; the Transformer Engine claim is the authors' and not confirmed by NVIDIA.

## What would change the decision

Transformer Engine acknowledging or patching the behaviour, released code, or an independent reproduction; then a common-mistakes item and correctness check in 08.2.

## History

- 2026-12-06 — WAIT — concrete and testable, but a single unreproduced paper making a claim about a vendor library that the vendor has not confirmed — weekly/2026-W49.md — candidates C-20261201-02
