# AbridgeKV: compressing completed reasoning blocks into learned pause-token KV entries

- **Topic ID:** reasoning-kv-compression-pause-tokens
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261018-03, C-20261102-02

## Summary

Trains the model to summarize finished reasoning blocks into a few pause-token KV entries and evict the originals during long-CoT decoding.

## Evidence

- https://arxiv.org/abs/2610.20641 — single paper, no code; vLLM numbers from the authors' harness.
- https://arxiv.org/abs/2610.37921 — FAD-KV: training-free dictionary/sparse-coding KV compression with a fixed-size, atom-reusing dictionary for long-CoT decoding; a different mechanism from AbridgeKV; no code.

## What would change the decision

A second independent paper or a merged serving-stack implementation.

## History

- 2026-10-18 — WAIT — single paper, requires training, no code — weekly/2026-W42.md — candidates C-20261018-03
- 2026-11-08 — WAIT — a second, mechanistically different single paper (dictionary KV compression) for the same problem; no code or reproduction; next review date unchanged — weekly/2026-W45.md — candidates C-20261102-02
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: home would be Module 15 (KV for reasoning traces); no second paper or merged serving implementation this week — weekly/2026-W50.md
