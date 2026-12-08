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

### C-20261208-01 · Level of Detail (LoD) Attention: training-free approximate attention that keeps unselected keys as count-corrected summaries instead of dropping them

- **Class:** B
- **Date discovered:** 2026-12-08
- **Date published:** 2026-11-04 (arXiv header stamp; listed in cs.LG "new" on 2026-12-07)
- **Source:** https://arxiv.org/abs/2612.06330
- **Organization/researchers:** Daniel Goldstein, Eugene Cheah (Featherless AI / EleutherAI), Masahiro Shimose (OpenMOSE)
- **Category:** attention
- **What changed:** Proposes an alternative to top-k sparse attention for long-context inference: instead of excluding unselected keys from the softmax, each layer/KV head groups keys into similarity-based regions (16-entry pages storing count and key/value sums); a closed region enters the softmax as one summary logit $s(q,\bar k) + \log n$, routed regions are opened to their exact entries (two-tier) or recursively (three-tier, residual summary by subtracting opened pages' statistics, merged by log-sum-exp). Every key is covered exactly once, and opening all regions recovers dense attention.
- **Technical summary:** Training-free, no weight changes; claimed O(N^{3/2}) prefill and O(N^{1/2}) per-step decode work. Tested on Qwen3.8-27B-FP8 and K2-Horizon-32B-FP8 in vLLM 0.27.1 on AMD MI325X. Quality (authors' numbers): ProLong 64K perplexity within 0.26% of full attention; LongBench v2 (capped at 131,072 tokens) Qwen 52.09 full vs 52.09 two-tier / 52.68 three-tier, K2 41.75 vs 43.94 / 43.74; RULER 64K two-tier Qwen 94.39 vs 96.17, K2 92.04 vs 93.06. Speed is attention-only: over 6x (abstract; 4x to over 13x in the body) at 128K for Qwen, smaller gains for K2 (attributed to head count / GQA ratio). Region-owned INT4 KV cache cuts cache memory 57.3% (Qwen) / 51.0% (K2) at 128K, but costs 10.3% more than full attention for K2 at 8K. No quality numbers at 128K; no head-to-head LLM comparison against Quest, DSA or top-k baselines (related work only); continuous batching and kernel portability left as future work. Also applied to MiniMax-H3 video generation (out of scope here).
- **Why it might matter:** 05.2/05.3 teach learned sparse attention (DSA-style top-k) and how to measure its cost and quality honestly. The $\log n$ count correction is a small, checkable mechanism that answers a specific failure of top-k (dropped keys vanish from the normaliser), and it fits a toy-scale experiment: dense vs top-k vs count-corrected summary at equal attended entries, measuring attention-output error and the softmax mass assigned to dropped keys. The paper itself illustrates 05.3's warnings (attention-only speed-ups, quality reported at a shorter length than timing, no matched-budget sparse baseline).
- **Evidence of adoption:** single paper; code released by the authors; no independent reproduction; not in any serving engine.
- **Major organizations using it:** none documented.
- **Open-source implementation:** https://github.com/featherless-ai/LoD-paper (Apache-2.0, one commit; read via the repo page only, nothing downloaded or run)
- **Paper:** https://arxiv.org/abs/2612.06330
- **Code:** https://github.com/featherless-ai/LoD-paper
- **Relationship to existing course material:** lessons/module-05/lesson-02.md (learned sparse attention), lessons/module-05/lesson-03.md (measuring cost and quality honestly); research/deferred/sparse-attention-indexer-dosa.md and research/deferred/sparse-attention-cross-layer-index-sharing.md (other sparse-attention selection methods, also single papers); research/deferred/kv-cache-low-bit-quantization.md (INT4 KV cache claim).
- **Potential course lesson:** at most a dated extension or exercise in 05.2/05.3: "dropping vs summarising unselected keys" with the $\log n$ correction worked by hand; needs a matched-budget comparison against top-k first.
- **Confidence:** low
- **Recommendation:** monitor; promote only if a matched-budget comparison against top-k/DSA appears (from the authors or others) or a serving engine adopts summary-based attention.

### C-20261208-02 · Anthropic (J. Kaplan), "Measuring model capabilities for pacing the frontier": pretraining loss and post-trained capability diverge (loss vs AECI data for released models)

- **Class:** B
- **Date discovered:** 2026-12-08
- **Date published:** 2026-12-04
- **Source:** https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
- **Organization/researchers:** Anthropic (Jared Kaplan)
- **Category:** evaluation
- **What changed:** A policy-motivated post (a reply to an OpenAI proposal to pace frontier development by pretraining loss) that publishes, for the first time from a frontier lab, paired pretraining-loss and aggregate-capability numbers for released models, and argues loss is a poor sole gate because RL and later stages move capability without moving pretraining loss. Proposes complementary measures: an overall post-training capability index (Epoch Capabilities Index, ECI, or Anthropic's internal AECI), monitor-evasion evals, AI R&D acceleration, loss, and (weakest) compute.
- **Technical summary:** (company claims; figures not reproducible from the post) Fig. 3 plots AECI against pretraining loss. Worked examples (as read from the post; exact per-model pairing to be re-checked by the weekly review): OpenAI GPT-4o and o1 losses about 0.904 and 0.902, GPT-4.5 about 0.876, with AECI 127 (GPT-4o), 142.5 (o1), 149 (o3) and 137 (GPT-4.5), i.e. the lowest-loss model is not the most capable; Claude 3.5, 3.6, 3.7 Sonnet have near-identical losses but AECI 130 / 133 / 140. Loss is per-lab cross-entropy on each lab's own held-out data (not comparable across labs; some Claude values from near-final checkpoints). States most 2026 Claude models used under 1e26 FLOPs. Also reproduces automated misalignment-audit scores from system cards (Fig. 4). Datasets, harnesses and AECI construction are not released.
- **Why it might matter:** 11.2 (predicting downstream capability) teaches loss-to-downstream mapping and observational scaling laws. These are rare published data points showing where that mapping breaks: post-training (RL, reasoning) changes capability at fixed pretraining loss, so a loss-based downstream predictor must condition on the post-training recipe. That is a concrete caveat a learner could test at toy scale (same base checkpoint, different post-training, same loss, different task score).
- **Evidence of adoption:** a position by one lab, built on its own internal index (AECI) and on Epoch's public ECI; no independent analysis yet. OpenAI's opposing proposal not read today.
- **Major organizations using it:** Anthropic (internal AECI); Epoch AI (publishes ECI).
- **Open-source implementation:** none
- **Paper:** none (blog post)
- **Code:** none
- **Relationship to existing course material:** lessons/module-11/lesson-02.md (predicting downstream capability; observational scaling laws in labs/common/frontierlab/scaling/downstream.py); lessons/module-11/lesson-01.md (compute regimes, for the 1e26 FLOP remark).
- **Potential course lesson:** at most a dated caveat in 11.2: "loss predicts pretraining capability, not post-trained capability" with these numbers labelled company claim; needs the cross-lab comparability caveat stated.
- **Confidence:** low
- **Recommendation:** monitor; re-check whether OpenAI's loss-pacing proposal or Epoch publish a loss-vs-ECI analysis with data that can be checked.
