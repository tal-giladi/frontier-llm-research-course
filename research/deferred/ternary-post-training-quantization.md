# RoleQ: role-aligned scales for post-training ternary quantization

- **Topic ID:** ternary-post-training-quantization
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261018-02

## Summary

Post-training ternary (~1.59-bit) quantization with scales aligned to each weight's role.

## Evidence

- https://arxiv.org/abs/2610.21808 — single paper, no code found.
- Curriculum gap noted for the author: the course has no inference post-training-quantization lesson (GPTQ/AWQ/INT8/INT4).

## What would change the decision

Code plus independent results; but first the course needs a foundational PTQ lesson, which is a structural decision for the author rather than a weekly ADD.

Update 2026-11-30 (renumbering, requested by Tal outside the weekly cycle): the PTQ lesson that was 08.7 is now 08.8 (lessons/module-08/lesson-08.md); 08.7 is now speculative decoding, split out of 08.6. Wherever this file says 08.7 for PTQ, read 08.8.

## History

- 2026-10-18 — WAIT — single paper and the foundational PTQ material it builds on is not in the course — weekly/2026-W42.md — candidates C-20261018-02
- 2026-11-15 — WAIT — the PTQ foundation it depended on now exists (08.7); re-judge against it on its own evidence at the scheduled review — weekly/2026-W46.md — candidates none new
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: home would be 15.4 / Module 8; no code or independent results — weekly/2026-W50.md
