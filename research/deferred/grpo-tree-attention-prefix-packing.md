# Tree attention / shared-prefix packing for GRPO rollouts (TRL AsyncGRPO)

- **Topic ID:** grpo-tree-attention-prefix-packing
- **Status:** WAIT
- **Next review:** 2027-01-10
- **Course change:** none
- **Candidates:** C-20261017-01

## Summary

Packs a group's rollouts that share a prompt prefix into one tree-masked sequence so the prefix is processed once during scoring and training.

## Evidence

- https://github.com/huggingface/trl/releases/tag/v1.16.0 and https://github.com/huggingface/trl/pull/7328 — merged and shipped in TRL; maintainer benchmarks only.
- https://github.com/huggingface/trl/releases/tag/v1.19.0 — AsyncGRPO tree packing extended to Nemotron-H/LFM (daily 2026-11-26).
- NeMo Automodel `prefix_tree` dataset component (docs.nvidia.com, seen in search 2026-11-29, host not reachable) states its layout matches verl RFC #6401; https://arxiv.org/abs/2602.00482 (AReaL-DTA) and https://arxiv.org/abs/2506.05433 (Prefix Grouper) are related shared-prefix methods.

## What would change the decision

Independent benchmarks or adoption in a second RL stack (verl, OpenRLHF), or TRL making it a default; then an extension of 16.1 with a toy tree-mask implementation.

Update 2026-11-29: promote on a verified implementation in a second RL stack (verl RFC #6401 landing, NeMo RL) plus a published speed measurement.

## History

- 2026-10-18 — WAIT — merged in a major library but a single source and days old — weekly/2026-W42.md — candidates C-20261017-01
- 2026-11-29 — WAIT — TRL extended AsyncGRPO tree packing to more architectures (v1.19.0) and NVIDIA NeMo Automodel documents a prefix-tree layout said to match a verl RFC, but neither verl's own implementation nor an independent benchmark could be verified from this session — weekly/2026-W48.md
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
