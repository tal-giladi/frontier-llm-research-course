# Staging — things worth considering

Temporary document for the current week. The daily run appends class **A** and **B**
candidates here (full records); the weekly review evaluates them, archives this content into
`weekly/YYYY-Www.md`, and resets this file. Nothing here is course material.

## Candidates

### C-20261207-01 · MiniMax Forge V2.0: the agentic-RL system and recipe behind MiniMax M4 (predictive P/D rollout scheduling, Tree-MSA prefix merging, bitwise rollout-training alignment, staged horizon expansion, FP4 QAT for experts)

- **Class:** B
- **Date discovered:** 2026-12-07
- **Date published:** 2026-12-04
- **Source:** https://huggingface.co/blog/MiniMaxAI/forge-v2
- **Organization/researchers:** MiniMax (organization post, no individual authors named)
- **Category:** RL/post-training
- **What changed:** MiniMax published the systems and algorithm write-up of the RL framework used to post-train MiniMax M4 (reported ~3T parameters, 1M-token context, ~10,000-accelerator cluster). It is the first primary source on M4's post-training reachable from this session (the M4 blog and technical report on minimax.io / GitHub were not reachable on 2026-12-06 and still are not).
- **Technical summary:** (all company claims, blog only, no paper or code) Rollout: a learned predictor of tool-call duration drives hot-switching of prefill/decode roles in 5-10 s (+51% throughput vs a fixed P/D split, +13% vs reactive switching); a persistent "Fast MegaEngine" megakernel for straggler requests (~60% less long-tail time, 1.2-1.3x end-to-end rollout). Training: Tree-MSA merges trajectory branches into a prefix tree (1.77x late-stage per-step training speedup on AutomationBench); rollout-trace-driven expert load balancing (EPLB; ~15% training, 18% decode, 6% prefill gains in small-EP configs); bitwise rollout-training alignment (efficiency ratios aligned vs unaligned reported as 87.5% training / 97.25% rollout / 95.64% end-to-end); speculative-decoding drafter refreshed by "Rollout Anchor Replay" so accepted length stays 4.4-4.6 instead of drifting 4.42 -> 4.23 with a frozen draft. MOPD (multi-teacher on-policy distillation) served by delta-compressed expert checkpoints (deltas 1-10% of a full checkpoint, <10 s expert switch). Fault tolerance: ~7 s rollout recovery from HBM-resident weight handles, <1 min end-to-end, rollback capped at one iteration. Algorithms: CISPO with a joint thinking-length and turn-count penalty for expert RL; MOPD with a clipped expert-minus-student log-prob advantage; staged horizon expansion from 32K said to close >80% of the full-length gap with 10-15% of the accelerator-hours (full-length from scratch >2.5x the compute). Numerics: block-scaled FP4 QAT on routed experts with stochastic rounding at weight sync; Muon on trunk weights with AdamW elsewhere, AdamW eps ~1e-7, Muon momentum 0.80.
- **Why it might matter:** One document gives frontier-scale (if unverified) numbers for several mechanisms the course keeps deferred, each waiting for evidence of adoption in a second major system: tree/prefix packing of rollouts, bitwise rollout-training alignment, stochastic rounding in RL weight sync, MOPD vs joint RL, and RL fault recovery. It is also a concrete, citable example of the length-curriculum cost argument (train short, extend) that a Module 14/15 experiment could test at toy scale. The numbers are not falsifiable from the post (no baselines described in enough detail, no code), so it is a pointer, not evidence a lesson can rest on.
- **Evidence of adoption:** used for MiniMax M4 post-training (company claim). No paper, no code, no independent measurement. The post mentions a technical report but does not link it; Forge V1.0 is described on minimax.io (not reachable from this session).
- **Major organizations using it:** MiniMax (authors).
- **Open-source implementation:** none
- **Paper:** none (blog only; Forge V1.0 blog https://www.minimax.io/blog/forge-scalable-agent-rl-en-1779896141, linked from the post, not opened: host unreachable)
- **Code:** none
- **Relationship to existing course material:** research/deferred/grpo-tree-attention-prefix-packing.md (a second large system using tree-merged rollouts, company claim); research/deferred/bitwise-deterministic-training.md and research/deferred/rl-mismatch-rounding-location-alignment.md (bitwise rollout-training alignment); research/deferred/bf16-stochastic-rounding-rl.md (stochastic rounding at weight sync); research/deferred/joint-multidomain-rl-vs-mopd.md (MOPD with clipped teacher-student advantage); research/deferred/distributed-training-fault-recovery.md; research/deferred/async-rl-staleness-correction.md (semi-async rollout); lessons/module-14/lesson-01.md..lesson-03.md (CISPO, training/inference mismatch); lessons/module-13/lesson-02.md (on-policy distillation in flagship pipelines).
- **Potential course lesson:** none on its own; at most a dated "industry practice (company claim)" note in 14.3 or 15.x once the M4 technical report is readable; attach as evidence to the deferred files above at their next review.
- **Confidence:** low
- **Recommendation:** monitor; attach to the listed deferred topic files at the 2026-12-13 review; re-check for the M4 technical report and any Forge code release.
