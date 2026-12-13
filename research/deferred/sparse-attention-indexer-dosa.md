# DoSA: certificate-based conditional Top-K scoring for sparse-attention indexers

- **Topic ID:** sparse-attention-indexer-dosa
- **Status:** WAIT
- **Next review:** 2027-02-07
- **Course change:** none
- **Candidates:** C-20261014-02

## Summary

Speeds up the Top-K indexer of DeepSeek-style sparse attention by scoring conditionally with certificates that skip blocks that cannot enter the Top-K.

## Evidence

- https://arxiv.org/abs/2610.13990 — single paper, no code, SGLang baselines (authors' measurements).

## What would change the decision

Code release plus adoption in a serving stack; the course would first need native sparse attention (see block-sparse-attention-pisa, sparse-attention-decoding-ffd).

## History

- 2026-10-18 — WAIT — single paper, no code, and its prerequisite (native sparse attention) is not taught — weekly/2026-W42.md — candidates C-20261014-02
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: the missing prerequisite now exists (05.2 learned sparse attention), so it could be a 05.2 note; still single paper, no code, no serving adoption — weekly/2026-W50.md
