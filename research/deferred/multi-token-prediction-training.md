# Multi-token prediction (MTP) training objective and its gradient interference (Soft-MTP)

- **Topic ID:** multi-token-prediction-training
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261031-04

## Summary

MTP adds heads that predict several future tokens (used by DeepSeek-V3 and as native speculative-decoding drafters, e.g. in Nemotron 3.5 and vLLM's MTP drafter). Soft-MTP claims a gradient-interference flaw in standard MTP training and a fix, tested up to 1.2B parameters.

## Evidence

- https://arxiv.org/abs/2610.38331 — Soft-MTP (single author, code released, up to 1.2B).
- vLLM lists MTP among its speculative-decoding drafters (docs.vllm.ai speculative_decoding page).

## What would change the decision

MTP itself may deserve a foundation (training objective + drafter for 08.6) once its use is documented across several open model families; Soft-MTP specifically needs independent reproduction at larger scale.

Update 2026-11-30: speculative decoding is now lesson 08.7 (split out of 08.6), and PTQ is 08.8. The MTP foundation's drafter link points to 08.7.

## History

- 2026-11-01 — WAIT — MTP is relevant to 08.6 and the DeepSeek-V3 guide but the candidate is a single small-scale paper; base MTP to be considered as its own topic — weekly/2026-W44.md — candidates C-20261031-04
- 2026-11-15 — WAIT — the PTQ foundation landed this week, so per SCOPE-DECISIONS 2026-11-03 the author-approved MTP foundation may now be an ADD in a later week; this Soft-MTP file is re-judged against it once that exists — weekly/2026-W46.md — candidates none new
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-20 — WAIT — re-judged against this course: 06.1 already teaches multi-token prediction as a training objective and drafter, so the MTP foundation exists; Soft-MTP itself still needs an independent reproduction at larger scale, then at most a dated 06.1 note — weekly/2026-W51.md
