# Thinkingbox: grading agents by terminal backend state and repeat-reliability (pass^N)

- **Topic ID:** agent-eval-terminal-state-reliability
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261012-01, C-20261027-01

## Summary

Agent benchmark that grades by inspecting the environment's final backend state instead of the agent's self-report, and reports repeat-reliability pass^N alongside pass@k.

## Evidence

- https://arxiv.org/abs/2608.19741 — single benchmark paper with code (Microsoft co-authors); the announcing blog post URL was not verified.
- https://arxiv.org/abs/2610.32285 — Trial by Trace: component-level harness benchmark with failure attribution; single paper, no code (W44).

## What would change the decision

Use by an independent evaluation suite or lab report; then a short section in 13.x/19.x next to pass@k (llmre/evaluation/pass_at_k.py).

## History

- 2026-10-18 — WAIT — sound evaluation idea but a single benchmark without third-party use — weekly/2026-W42.md — candidates C-20261012-01
- 2026-11-01 — WAIT — a second single-paper agent-reliability benchmark (harness components, failure attribution); no code, no adoption; next review date unchanged — weekly/2026-W44.md — candidates C-20261027-01
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: home is Module 16 (agent evaluation, 16.1/16.4) next to pass@k; no code, no independent suite has adopted terminal-state grading or pass^N in this week's daily files — weekly/2026-W50.md
