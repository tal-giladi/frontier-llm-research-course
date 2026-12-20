# Rounding-location alignment: keeping RoPE/SwiGLU/RMSNorm intermediates in FP32 to remove training-inference mismatch

- **Topic ID:** rl-mismatch-rounding-location-alignment
- **Status:** WAIT
- **Next review:** 2027-01-10
- **Course change:** none
- **Candidates:** C-20261026-01, C-20261202-01

## Summary

Identifies where inside the forward pass BF16 rounding differs between trainer and inference engine and aligns only those points (RoPE, SwiGLU, residual RMSNorm intermediates kept in FP32 until their BF16 outputs), reportedly preventing RL collapse in four Qwen-family models without changing kernels or the RL objective.

## Evidence

- https://arxiv.org/abs/2610.32951 — Ke, Cai, Wang (Oct 2026): authors' runs only; no code or venue.
- https://arxiv.org/abs/2611.39082 — draw-once (coupled) stochastic rounding when exporting trainer weights to an FP8 sampler; +11–19 points over fresh draws, 266x fewer changed-weight bytes (authors); single paper, no code (C-20261202-01, 2026-12-06).

## Evidence (added 2026-12-13)

- https://arxiv.org/abs/2612.12468 — Certunda: certified-rounding inference makes RL rollouts generated on MI300X agree with H100 rescoring on every log-probability, while vLLM and HF differ on >90% of tokens (authors). A different route to zero trainer/sampler mismatch (specify the result rather than align rounding locations); no code located.
- https://arxiv.org/abs/2612.11484 — MiniMax-M4 report sec. 6.4: 'bitwise rollout-training alignment' used in Forge V2 (company claim, no code).
- https://arxiv.org/abs/2612.27534 — (added 2026-12-20, C-20261219-01) IsoExec: numerics contracts plus a shared batch-invariant schedule give bitwise-identical trainer and rollout log-probabilities; integrations with SkyRL, veRL and Slime stated by the authors. The vLLM blog (https://vllm.ai/blog/2026-08-21-isoexec, seen in search only) places the code in a SkyRL fork (github.com/zanderjiang/SkyRL-IsoExec), not upstream; search also surfaced a vLLM post on train-inference consistency (2026-10-14), a Google TPU post on bitwise-zero mismatch and VeXact in the verl-project organisation (not read). No reward-curve comparison of zero mismatch vs corrected mismatch yet.

## What would change the decision

Code release plus an independent reproduction, or adoption of the alignment in a major RL stack (verl, TRL, TorchTitan); then a short example in 16.4's causes section.

## History

- 2026-11-01 — WAIT — a specific, checkable mechanism for 16.4's mismatch, but one paper with no code or reproduction — weekly/2026-W44.md — candidates C-20261026-01
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT (evidence added, review date unchanged) — draw-once stochastic rounding at FP8 weight export is a further single-paper source of trainer/sampler mismatch; no code or RL-stack adoption — weekly/2026-W49.md — candidates C-20261202-01
- 2026-12-13 — WAIT — re-judged against this course (14.3 training/inference mismatch is the home); two new single-system sources (Certunda certified rounding, MiniMax Forge bitwise alignment) but still no code release plus independent reproduction or RL-stack adoption of rounding-location alignment — weekly/2026-W50.md — candidates C-20261207-01
- 2026-12-20 — WAIT (evidence added, review date unchanged) — IsoExec is a third route to zero mismatch with code in a fork; several systems now claim bitwise trainer-rollout equality, so at the 2027-01-10 review check upstream status in verl/SkyRL and whether any shows a learning-quality effect; strong candidate for a 14.3 dated section then — weekly/2026-W51.md — candidates C-20261219-01
