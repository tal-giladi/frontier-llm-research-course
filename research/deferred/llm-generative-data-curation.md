# Generative curation: an LLM curator for extraction and filtering of pretraining data, distilled into a classifier cascade

- **Topic ID:** llm-generative-data-curation
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261203-01

## Summary

One LLM, given a description of useful data, does both HTML extraction and quality filtering, then is distilled into a FastText → small transformer → BERT cascade. Reported to keep far more tokens than DCLM while lowering bits per byte at up to 2.9B (authors).

## Evidence

- https://arxiv.org/abs/2612.02061 — Ryan, Held, Kotha, Choi, Yang, Liang; Atlantic-CC 17.1T tokens; code/models stated as released, no URL located.

## What would change the decision

The dataset/code located and a second group training on or comparing against Atlantic-CC at larger scale; then a dated extension in 10.2 (cascade agreement rate and kept-token yield vs loss).

## History

- 2026-12-06 — WAIT — strong group and a teachable pattern, but small-scale, self-reported and not yet used by others — weekly/2026-W49.md — candidates C-20261203-01
