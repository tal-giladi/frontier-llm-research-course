# Mode-matched baselines for weight edits: thinking-off recovers most of the MIT Qwen3.5-0.8B edit's MATH-500 gain

- **Topic ID:** weight-edit-inference-config-baseline
- **Status:** ADD
- **Next review:** on new evidence
- **Course change:** lessons/module-17/lesson-06.md (dated update in What the evidence says; quiz q5)
- **Candidates:** C-20261205-01

## Summary

A preregistered re-test of the MIT weight-space-programming edit on Qwen3.5-0.8B. It reproduces the published thinking-on scores and adds the non-thinking baseline that lesson 17.6 listed as missing: switching thinking off recovers about 82% of the edit's MATH-500 gain without touching the weights; the edit keeps a 7.85-point edge in its best mode at 5.9x the tokens.

## Evidence

- https://arxiv.org/abs/2612.05890 — Cochran (AI for Altruism), 2026-12-03, preprint with preregistration (https://osf.io/w4g7u) and stated code/outputs (https://osf.io/3r9vq, not opened). Verified on the arXiv HTML 2026-12-06: arms 7.8 / 51.2 (thinking on), 43.4 / 45.0 (thinking off); 82% recovered (95% bootstrap 77–87%); +7.85 (90% CI 5.79–9.91); thinking-off edit effect +1.60 (90% CI −0.27–3.47, TOST-equivalent within 5 points); tokens 30,908 / 21,671 / 3,702 / 3,736.
- https://rikiyat.github.io/blog/weight-space-programming/ — the MIT post's 2026-11-12 'Response to Comments' agrees qualitatively that thinking-off raises the base score (already cited in 17.6).

## What would change the decision

Reopen if a fine-tuning or token-matched baseline is published, or if the result fails to reproduce from the OSF materials.

## History

- 2026-12-06 — ADD — independent preregistered re-test that reproduces the published numbers and runs the exact baseline 17.6 names as missing; fits as a dated evidence update, no new mechanism — weekly/2026-W49.md — candidates C-20261205-01
