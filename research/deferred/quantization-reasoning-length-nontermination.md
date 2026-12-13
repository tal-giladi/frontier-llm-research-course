# Low-bit quantization lengthens reasoning traces: non-termination and speed-up dilution

- **Topic ID:** quantization-reasoning-length-nontermination
- **Status:** WAIT
- **Next review:** 2027-01-24
- **Course change:** none
- **Candidates:** C-20261210-01

## Summary

Compressing a reasoning model changes how long it thinks, not only per-token accuracy: at 3 bits or 50% sparsity non-termination rises sharply (loops or long loop-free traces), and under W4A4 the thinking terminator becomes less likely, so part of the per-token speed-up is spent on extra tokens. The deployment metric becomes tokens-to-answer and termination rate at a fixed budget.

## Evidence

- https://arxiv.org/abs/2612.11997 — Felicio (2026-12-07): 84 compressed variant-task combinations, six reasoning models; severe compression raised non-termination in 48 of 49 combinations; forcing an answer recovers a median 20% of lost accuracy (author, abstract-level).
- https://arxiv.org/abs/2612.12635 — Fan et al. (2026-12-08): W4A4 Qwen3.6-27B and DeepSeek-V4-Flash think longer on hard problems ("termination delay"); a training-free think-budget recipe cuts thinking length 24-43% (authors, abstract-level).

## What would change the decision

Code from either paper, a third group reproducing the length effect, or a serving stack (vLLM, SGLang, llama.cpp) documenting it. Then a dated 15.4 extension: measure output length and non-termination per quantisation format at a fixed token budget on the course's reasoning toy and recompute capacity in tokens-to-answer. The toy measurement could be built regardless, so this is a strong candidate once one more confirmation appears.

## History

- 2026-12-13 — WAIT — two independent single papers agree on the direction, read at abstract level only, no code; promising and cheap to check at toy scale in 15.4, but one more confirmation is needed before teaching it as a finding — weekly/2026-W50.md — candidates C-20261210-01
