# RL for discrete diffusion language models: denoising-step token credit assignment (DTCA and related)

- **Topic ID:** diffusion-lm-rl-credit-assignment
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261029-01

## Summary

Adapts GRPO-style RL to masked diffusion LMs by assigning credit to tokens according to the denoising step at which they were committed. Two adjacent papers solve the same problem differently.

## Evidence

- https://arxiv.org/abs/2610.35201 — DTCA (single paper, no code or venue).

## What would change the decision

The course does not teach diffusion LMs; that is an author-level paradigm question (with continuous-flow-language-models). Reopen if the author adds diffusion LMs or if one method is adopted in an open diffusion-LM training stack.

## History

- 2026-11-01 — WAIT — depends on a paradigm the course does not cover; single paper, no code — weekly/2026-W44.md — candidates C-20261029-01
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-20 — WAIT — re-judged against this course: 06.7 teaches masked diffusion LMs, so the paradigm is in scope (home 06.7 or 14.x); still a single paper with no code or adoption in an open diffusion-LM training stack — weekly/2026-W51.md
