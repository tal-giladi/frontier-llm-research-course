# Low-bit KV-cache quantization (rotation choices: FlagRot vs RotateKV/KIVI)

- **Topic ID:** kv-cache-low-bit-quantization
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261105-03

## Summary

Quantizing the KV cache to 2-4 bits per value, where rotating key channels (Hadamard) before quantization usually reduces error. FlagRot chooses per 32-channel group whether to rotate, by calibrated attention error, and stores the choice in spare sign bits.

## Evidence

- https://arxiv.org/abs/2611.03992 and https://github.com/KunmingSHAO/FlagRot_releaser — 12 models, beats RotateKV on 9/12 at 2.5 bits (authors); vLLM plugin with Hopper kernels; Apache-2.0; no reproduction.

## What would change the decision

First the author-approved post-training-quantization foundation (weights) has to exist; then KV-cache quantization as such (KIVI-style per-channel keys / per-token values, supported in vLLM/SGLang) is the candidate extension of 08.6 or the PTQ lesson, with methods like FlagRot as examples only after independent reproduction.

Update 2026-11-30 (renumbering, requested by Tal outside the weekly cycle): the PTQ lesson that was 08.7 is now 08.8 (lessons/module-08/lesson-08.md); 08.7 is now speculative decoding, split out of 08.6. Wherever this file says 08.7 for PTQ, read 08.8.

## History

- 2026-11-08 — WAIT — a single paper with good code, but it refines a technique (low-bit KV quantization) the course has not taught yet; depends on the pending PTQ foundation — weekly/2026-W45.md — candidates C-20261105-03
- 2026-11-15 — WAIT — the PTQ foundation it depended on now exists (08.7); re-judge against it on its own evidence at the scheduled review — weekly/2026-W46.md — candidates none new
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
