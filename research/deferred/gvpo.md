# GVPO: Group Variance Policy Optimization

- **Topic ID:** gvpo
- **Status:** WAIT
- **Next review:** 2027-01-24
- **Course change:** taught only as design-space reading in lessons/module-14/lesson-01.md (labs/common/frontierlab/rlscale/objectives.py, gvpo_loss); not presented as standard practice
- **Candidates:** none (added before the weekly process existed)

## Summary

Replaces GRPO's importance ratio + clipping with a weight derived from the closed-form optimum of
KL-constrained reward maximization; equivalent to an MSE between group-centered implicit reward
and group-centered reward; unique optimum; extends to on-policy distillation.

## Evidence

- GVPO (NeurIPS 2025) — https://arxiv.org/abs/2504.19599
- GVPO++ extension — http://arxiv.org/abs/2609.21432v1
- No known frontier-lab or major open-source RL stack adoption as of 2026-09-26.
- https://raw.githubusercontent.com/verl-project/verl/main/examples/README.md — verl lists `recipe/gvpo` under 'algorithm research variants' (verified 2026-11-29); authors' code https://github.com/jszkc/GVPO (per the paper, not fetched).
- https://arxiv.org/abs/2504.19599 — GVPO paper (NeurIPS 2025 poster); https://arxiv.org/pdf/2609.21432 GVPO++ (same line, seen in search 2026-11-29).

## What would change the decision

Independent reproduction at LLM scale, or adoption as an option in a major RL stack (verl,
OpenRLHF, TRL) or a frontier technical report → review for an arm of lesson 14.2.

Update 2026-11-29: a verl research recipe meets the letter of 'adoption in a major RL stack' but not its intent (verl's recipe/ folder holds research baselines). Promote on an independent reproduction at LLM scale, a core trainer option, or use in a model technical report; reject at the next review if none appears.

## History

- 2026-09-26 — WAIT — single paper line, no independent validation or adoption yet; kept as design-space reading in F.2. — n/a
- 2026-11-29 — WAIT — partial adoption: verl lists `recipe/gvpo` among its research-variant recipes and GVPO is a NeurIPS 2025 poster with a GVPO++ follow-up, but there is no core option in verl/TRL/OpenRLHF, no independent reproduction and no frontier report using it — weekly/2026-W48.md
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
