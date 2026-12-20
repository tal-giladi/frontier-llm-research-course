# Low-communication and cross-datacenter training (DiLoCo family, compute islands, butterfly mixing)

- **Topic ID:** low-communication-cross-datacenter-training
- **Status:** ADD
- **Next review:** on new evidence
- **Course change:** lessons/module-09/lesson-06.md (+ lesson-06.quiz.yaml), labs/module-09/lesson-06/, labs/common/frontierlab/dist/lowcomm.py, labs/common/tests/test_dist_lowcomm.py
- **Candidates:** C-20261108-03

## Summary

Training one model across separate clusters with infrequent synchronization: local inner-optimizer steps, an outer optimizer on the averaged parameter deltas every H steps (DiLoCo), streaming/fragment-wise sync, compressed deltas, and gossip/butterfly mixing instead of all-reduce. Module 09 currently teaches only synchronous, colocated methods (09.1-09.3).

## Evidence

- https://arxiv.org/abs/2311.08105 — DiLoCo (Google DeepMind, verified by the daily run).
- OpenDiLoCo and INTELLECT-1 (Prime Intellect, open source, multi-continent runs) — per the daily record; not re-verified this week.
- https://arxiv.org/abs/2311.08105 — DiLoCo, re-read 2026-12-20: Algorithm 1; H = 500, outer Nesterov lr 0.7 / momentum 0.9; Table 2 (150M, 8 workers): 15.02 ppl vs 15.30 for 8x-batch data parallelism, 16.23 single-worker baseline; H = 1000 only 2.9% worse than H = 50.
- https://arxiv.org/abs/2501.18512 — Streaming DiLoCo: fragments of 3 layers, overlap tau = 1, 4-bit E3M0 outer gradients; 1B / 250B tokens: 11.05 TB vs 4,418 TB exchanged at equal eval loss 2.45 (10B/100B utilisation figures are simulations).
- https://arxiv.org/abs/2503.09799 — Scaling laws for DiLoCo (35M-10B): against a tuned DP baseline, M=1 better at every size; M=4 +2.0% at 35M, +0.3% at 2.4B; M=8 +3.9% / +1.1%; M=2 beats DP at 4B and 10B (Table 4).
- https://arxiv.org/abs/2407.07852 — OpenDiLoCo (Prime Intellect): independent open reproduction, two continents, 90-95% compute utilisation, 1B.
- https://arxiv.org/abs/2412.01152 — INTELLECT-1: 10B, 1T tokens, up to 14 nodes on 3 continents, 83-96% compute utilisation, ~400x less bandwidth (H = 100 x int8); outer state on CPU (section 2.1).
- https://arxiv.org/abs/2604.21428 and https://deepmind.google/blog/decoupled-diloco/ — Decoupled DiLoCo (2026-04-23): asynchronous learners with quorum merging; 12B across four US regions (company claim).
- https://arxiv.org/abs/2511.13761 — nanochat + DiLoCo: competitive pretraining loss but worse MMLU/GSM8K/HumanEval after mid-training and SFT (single independent study).
- https://github.com/pytorch/torchft — README lists LocalSGD and DiLoCo, "currently experimental" (checked 2026-12-20).
- https://www.coreauto.com/hitchhikers-guide-to-training-on-compute-islands — Core Automation case study (two-site 32B MoE; company claim; host not reachable; reviewed from a copy Tal provided).

## What would change the decision

ADDED 2026-12-20 as extension lesson 09.6. Revisit when an independent tuned-baseline comparison at more than 10B parameters, a downstream (post-trained) evaluation of a DiLoCo-pretrained model beyond the nanochat study, or upstream non-experimental support in torchft/torchtitan appears; Decoupled DiLoCo becomes teachable as more than a company claim once reproduced outside Google.

Earlier text: This is a new topic area for Module 09 (a possible 09.4), so the author decides whether it belongs (question in weekly/2026-W46.md). If yes, it can be an ADD built from the DiLoCo-family literature (Google DeepMind DiLoCo + Streaming DiLoCo, Prime Intellect's open reproductions), with Core Automation's numbers only as a labelled company-claim example.

## History

- 2026-11-15 — WAIT — underlying DiLoCo family is independently reproduced over three years, but it is a new area for Module 09, and the triggering post is a company blog with unreproduced numbers; scope question to the author — weekly/2026-W46.md — candidates C-20261108-03
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-13 — WAIT — re-judged against this course: Module 9 has no low-communication lesson, so a DiLoCo-family extension of Module 9 (built from the independently reproduced DiLoCo/Streaming DiLoCo literature) is in scope as an extension lesson, not a new module; queued for next week's ADD budget, behind nothing — weekly/2026-W50.md
- 2026-12-20 — ADD — first in the ADD queue since 2026-12-13; the mechanism is reproduced independently (OpenDiLoCo, INTELLECT-1), studied with scaling laws to 10B against a tuned baseline, and implemented in torchft; built as extension lesson 09.6 with a CPU lab and shared code — weekly/2026-W51.md — candidates C-20261108-03
