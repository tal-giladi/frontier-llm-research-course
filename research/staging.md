# Staging — things worth considering

Temporary document for the current week. The daily run appends class **A** and **B**
candidates here (full records); the weekly review evaluates them, archives this content into
`weekly/YYYY-Www.md`, and resets this file. Nothing here is course material.

## Candidates

### C-20261214-01 · Training nGPT (v4): hypersphere-normalized Transformer recipe on 1B-30B hybrid Mamba-2/Transformer MoE, ~2x token efficiency vs AdamW (NVIDIA)

- **Class:** B
- **Date discovered:** 2026-12-14
- **Date published:** 2026-12-09 (arXiv:2608.01284v4; v1 2026-08-02, v2 2026-09-01, v3 2026-10-03)
- **Source:** https://arxiv.org/abs/2608.01284 (full text https://arxiv.org/html/2608.01284v4)
- **Organization/researchers:** Ilya Loshchilov, Boris Ginsburg (NVIDIA)
- **Category:** training
- **What changed:** v4 (seen today in the cs.LG replacements) turns nGPT (parameters and hidden states constrained to the unit hypersphere) into a full training recipe at scale: Logit Gradient Preconditioning, logarithmic learning-rate decay, GatedAdamW, angular update control and optional exploration mechanisms, evaluated on a Nemotron-3-style hybrid Mamba-2/Transformer MoE scaling ladder (1B/0.21B active on 88B tokens up to 30B/3.23B active on 1000B tokens; batch 768 x 8192).
- **Technical summary:** (authors' numbers, company paper) The 30B nGPT reaches the AdamW baseline's validation loss with about half the training tokens; Table 1 shows a 2.6-3.4% validation-loss gap across sizes (2.97% at 30B). Angular and regular learning rates with roughly linear batch-size scaling give comparable loss from 1B to 30B. The authors state the comparison changes parameterization and recipe together (not an isolated optimizer test); the baseline hyperparameters (AdamW 0.9/0.95, wd 0.1, WSD, per-size peak LR) came from colleagues, and nGPT multipliers/warmups were not retuned jointly. Stated limitations: no exhaustive ablations or scaling laws; the 30B run repeats ~500B unique tokens about twice; ~6% step overhead at 30B; rising Mamba-2 gradient norms unexplained; a 0.25% loss offset attributed to the hardware/software stack in angular-LR runs.
- **Why it might matter:** Module 7 teaches optimizers (Muon), hyperparameter transfer and schedules; a parameterization that claims a 2x token-efficiency gain at 30B over a tuned AdamW baseline, with an explicit angular learning rate that transfers across batch sizes, is the kind of claim 07.3/07.4 should teach students to test (matched-baseline tuning, confounded recipe changes, repeated-data effects).
- **Evidence of adoption:** NVIDIA's open-weight Dory1.0-4B is built on an nGPT backbone (already recorded in research/deferred/looped-recurrent-depth-lms.md), and the paper mentions an 8B dense nGPT trained on 4T tokens alongside Nemotron-H pretraining (company claim). No code, no Megatron-LM/NeMo integration stated, no independent reproduction of the 2x figure.
- **Major organizations using it:** NVIDIA (company claim)
- **Open-source implementation:** none for this recipe
- **Paper:** https://arxiv.org/abs/2608.01284
- **Code:** none
- **Relationship to existing course material:** lessons/module-07/lesson-03.md (hyperparameter transfer), lessons/module-07/lesson-04.md (schedules), lessons/module-07/lesson-05.md (stability forensics); research/deferred/muon-adamw-gap-robustness.md (another optimizer-vs-AdamW gap claim) and research/deferred/looped-recurrent-depth-lms.md (Dory uses nGPT). `lookup "nGPT"` finds no topic file of its own: new.
- **Potential course lesson:** a dated 07.3 extension or exercise: "a 2x token-efficiency claim — what would you need to believe it?" (tuned baseline, separated parameterization vs optimizer change, unique vs repeated tokens), optionally a toy nGPT vs AdamW run on the course lab model.
- **Confidence:** low
- **Recommendation:** monitor; promote if NVIDIA releases code or integrates nGPT into Megatron-Core, or a second group reproduces the token-efficiency gain against a jointly tuned baseline.

### C-20261215-01 · Stochastic rounding at weight sync enables end-to-end RL post-training of a 26B MoE in its NVFP4/MXFP8 release format

- **Class:** B
- **Date discovered:** 2026-12-15
- **Date published:** 2026-12-11 (arXiv:2612.18291v1)
- **Source:** https://arxiv.org/abs/2612.18291 (full text https://arxiv.org/html/2612.18291v1)
- **Organization/researchers:** Lejs Behric (single author; affiliation not stated on the page, collision.ai email address)
- **Category:** RL/post-training
- **What changed:** A second, independent line on the "weight sticking" problem: at RL learning rates, round-to-nearest (RTN) from FP32 master weights to the served format drops most updates; at 4 bits the served weights barely move. The paper applies stochastic rounding (SR) at each trainer-to-sampler weight sync and runs asynchronous RL with rollouts served directly in the model's release format.
- **Technical summary:** (author's numbers) Inkling 2 Mini (Thinking Machines, 26.4B total / 5.4B active MoE, released in NVFP4 and MXFP8), asynchronous REINFORCE with importance weights and score centering, AdamW at a constant LR of 1e-6, 250 updates, 952 training and 100 held-out agentic terminal tasks from a TMax subset. Mean held-out gain over the base model (steps 50-250, standard errors across tasks): BF16-RN +3.6 ± 0.9, BF16-SR +5.8 ± 1.2, FP4-RN +3.3 ± 0.7, FP4-SR +8.0 ± 1.1 (FP4-SR minus FP4-RN = +4.7 ± 0.9). Rollout engines need 2.75x less weight memory and decode about 2x faster. By KL from the masters, RTN copies drift far and SR copies stay close; SR of the same trained masters gives 2-3x the held-out gain of RTN. Stated limitations: one model and one task family, 250 updates with no tuning, standard errors are across tasks rather than across runs, the trainer still decodes to BF16 for matmuls, and in 16-bit a final stochastic cast after nearest training sometimes scored slightly higher than SR throughout.
- **Why it might matter:** Lesson 08.1 teaches round-to-nearest vs stochastic rounding and 08.3 the NVFP4 recipe; module 16 teaches trainer/sampler mismatch. A concrete, measurable case where the rounding mode at weight sync decides whether low-precision RL learns at all is a good worked example (the size of an RL update vs half an ulp, at BF16 and at FP4).
- **Evidence of adoption:** none stated; no framework named, no code. Third single paper on this mechanism (after 2611.13545 and the coupled-SR FP8 export of 2611.39082), each from a different group; none has code or an independent reproduction.
- **Major organizations using it:** none documented
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2612.18291
- **Code:** none
- **Relationship to existing course material:** research/deferred/bf16-stochastic-rounding-rl.md (its condition "code or an independent confirmation": this is a second group with numbers at 26B, but no code and not a reproduction of the same setup); research/deferred/rl-mismatch-rounding-location-alignment.md (2611.39082, coupled SR for FP8 export); lessons/module-08/lesson-01.md (rounding modes), lessons/module-08/lesson-03.md (NVFP4).
- **Potential course lesson:** the "weight sticking" CPU demo already proposed in the deferred file: RTN vs SR of tiny updates into BF16 and an FP4 grid, then the held-out-gain table above as the at-scale illustration.
- **Confidence:** medium
- **Recommendation:** attach as evidence to research/deferred/bf16-stochastic-rounding-rl.md; consider moving that topic toward ADD if a code release or an RL-stack integration (verl, TRL, slime, prime-rl) appears.

### C-20261215-02 · "Silent expert death" in sparse MoE pretraining and a transient first-layer LM auxiliary loss (LLAL)

- **Class:** B
- **Date discovered:** 2026-12-15
- **Date published:** 2026-12-10 (arXiv:2612.17604v1)
- **Source:** https://arxiv.org/abs/2612.17604 (full text https://arxiv.org/html/2612.17604v1)
- **Organization/researchers:** Hongye Jin, Linwei Li, Xiaotian Han, Xin Liu, Haoyang Wen, Sha Li, Chia-Yuan Chang, Qingyu Yin, Tuo Zhao, Binxuan Huang (affiliations not shown on the page)
- **Category:** MoE
- **What changed:** Names a failure that standard monitoring misses: lower-layer routed-expert banks stop being used functionally during pretraining while loss is smooth and routing looks balanced. Proposed fix: a temporary next-token loss on the first MoE layer (shared output head, temporary norm), weight decayed linearly 0.1 -> 0 over 2k-10k steps, then removed.
- **Technical summary:** (authors' numbers) Diagnostics: per-layer Frobenius norms of routed-expert weights shrink in early layers under AdamW; first-moment gradient magnitude in the first MoE layer falls sharply after the first steps; causal prefix lesions (zeroing routed experts from layer 1 onward) barely change 5-shot MMLU in the baseline (-0.56 points for the first five layers at 180B vs about -38.7 with LLAL). Runs on one Pre-Norm MLA backbone at 8K sequence length: 57.5B total / 1.11B active on 283B tokens (and 1.88T overtrained), 179B total / 3.13B active on 849B tokens, plus a 5.5B-45.3B scaling ladder at 500 tokens per active parameter. Validation loss improves by 0.022-0.030 nats; 8-task average +2.8 to +3.3 points; fitted-scaling-law compute-efficiency gain 1.20x; extra compute under 0.4%. The authors attribute the failure to attention starvation plus Pre-Norm gradient dilution. Limitations stated: one architecture, other attention types, sequence lengths and dense models untested; few seeds at 60B-180B.
- **Why it might matter:** The diagnostic (lesion the early experts; track per-layer expert weight norms and optimizer first moments) is a cheap check that 06.x MoE lessons and the 07.5 stability-forensics lesson could teach: a run can look healthy on loss and load-balance curves while a third of the expert stack does nothing.
- **Evidence of adoption:** none; no code or data release mentioned; no independent reproduction.
- **Major organizations using it:** none documented
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2612.17604
- **Code:** none
- **Relationship to existing course material:** lessons/module-06/ (MoE lessons, labs/common/frontierlab/blocks/moe.py), lessons/module-07/lesson-05.md (stability forensics). `lookup "dead expert"` / `"expert death"`: no matches; cf. research/deferred/moe-expert-pruning-routing-entropy.md (expert redundancy at inference, a different question). New.
- **Potential course lesson:** an exercise in 06.x: run the prefix-lesion and per-layer expert-norm diagnostic on the course lab MoE checkpoint.
- **Confidence:** low
- **Recommendation:** monitor; promote if a second group reports the same early-layer collapse (or its absence) on another MoE family, or code appears.

### C-20261216-01 · Nex N3-266B-Base: agent-rebuilt, standard-verified pretraining pipelines, with 514B tokens of verified data and processing traces released

- **Class:** B
- **Date discovered:** 2026-12-16
- **Date published:** 2026-12-12 (arXiv:2612.19608v1)
- **Source:** https://arxiv.org/abs/2612.19608 (full text https://arxiv.org/html/2612.19608v1)
- **Organization/researchers:** Nex AGI (Hugging Face org `nex-agi`, GitHub org `sii-nex`; 59 authors incl. Pengfei Liu, Yu Qiao, Qipeng Guo; affiliation not printed on the abstract page)
- **Category:** data
- **What changed:** A pretraining technical report whose central claim is about data curation, not architecture: researchers write quality standards per pipeline family; agents test every source-pipeline pair against them, trace failures to causes and rebuild the pipeline; every dataset a pair produces inherits the pair's verdict. Cheap training-free metrics run first, training-based checks after. Unusually, a large slice of the verified data is released with processing traces.
- **Technical summary:** (authors' numbers) 265.4B total / 13.8B active MoE (43 layers, 3 dense + 40 MoE, 256 routed experts with 6 active plus 1 shared, sparse attention, 1M max context), trained from scratch on 15.8T tokens. The authors report 264 verification experiments and 2,675 evaluations covering more than 4,000 datasets. 17-benchmark base-model average 80.63 vs Hy4-Flash-Base 80.47, DeepSeek-V4-Flash-Base 80.05, MiMo-V2.5-Base 79.17 (authors' screening; differences are within a point). Released: base and pre-anneal (Phase3) checkpoints (Apache-2.0), 514B tokens of pretraining/mid-training/decay data in 12 subsets (CC BY-NC-SA 4.0, gated; the code subset is a file-reference list without bodies), Tiny-SFT data and code. The benchmark parity claim is the report's own and is not the interesting part.
- **Why it might matter:** Module 10 asks "which data, in which mix?". A public pre-anneal vs annealed checkpoint pair plus the decay corpus and per-pipeline verdicts would let a lesson or lab measure what a curated anneal mix changes, and audit a real filtering pipeline instead of describing one. The "verdict inherited from a source-pipeline pair" design is a concrete alternative to per-document classifier filtering.
- **Evidence of adoption:** none beyond the authors' own model; released 4 days ago (model page shows 949 downloads last month).
- **Major organizations using it:** Nex AGI (company claim)
- **Open-source implementation:** https://github.com/sii-nex/Nex-N3-266B-Base (linked from the paper; GitHub not reachable from this session, not opened)
- **Paper:** https://arxiv.org/abs/2612.19608
- **Code:** https://github.com/sii-nex/Nex-N3-266B-Base ; data https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData ; model https://huggingface.co/nex-agi/Nex-N3-266B-Base
- **Relationship to existing course material:** module 10 data lessons (lessons/module-10/). `lookup "Nex"` and `"data pipeline agent"`: no topic file; cf. research/deferred/agent-training-data-synthesis-graphforge.md (agent task synthesis, a different question). New.
- **Potential course lesson:** module-10 lab: compare Phase3 vs annealed base checkpoints on a small held-out probe set and relate the gap to the released decay-subset composition; or audit one released subset against its stated standard.
- **Confidence:** low
- **Recommendation:** monitor; promote if the released data is used by an independent group (ablations, other models trained on it) or the pipeline code proves usable at small scale. Note the non-commercial data license and gating for any lab use.

### C-20261216-02 · Entropy ledger for RLVR: early entropy collapse is mostly a state-selection effect, not a within-state one (WISE controller)

- **Class:** B
- **Date discovered:** 2026-12-16
- **Date published:** 2026-12-10 (arXiv:2612.19194v1)
- **Source:** https://arxiv.org/abs/2612.19194 (full text https://arxiv.org/html/2612.19194v1)
- **Organization/researchers:** Runguo Li (single author, University of Illinois Urbana-Champaign)
- **Category:** RL/post-training
- **What changed:** Splits the change in monitored policy entropy during RLVR exactly into W (within-state: new policy scored on the old rollouts by teacher forcing) and S (selection: the shift in which states the policy visits, measured on fresh rollouts). Existing entropy theory and controls (e.g. Cui et al.'s covariance mechanism, KL-Cov, Clip-Cov) reason about W only.
- **Technical summary:** (author's numbers) Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Llama-3.2-3B-Instruct; eight recipes incl. GRPO, Clip-Higher, DAPO, KL-Cov, Clip-Cov, SCOPE-RL. Findings: S accounts for over 90% of the entropy drop in the first 100 steps; within W, a response's own update contributes under 2% (the rest is spillover through shared weights); existing controls act on W while entropy explosions come through S. WISE holds W near zero with an adaptive bonus gated by S. On 1.5B with TIS, step 700: WISE 42.9 avg@16 vs GRPO 42.0 and Clip-Cov 42.4; ungated WISE-W exploded in all three seeds. Limitations stated: 1.5B-7B, math only, 7B and per-step ledgers one seed, the per-step ledger measures trainer weights (W about 1.4x larger than on sampler weights), composition term depends on temperature-1 sampling. No code link found.
- **Why it might matter:** Lessons 12.2 and 14.2 teach entropy as a stability metric through the within-state covariance argument. The ledger is a cheap, exact decomposition a student can compute on the course RL lab, and it changes how an entropy curve is interpreted: a falling curve may mean the policy visits different states, not that per-state distributions sharpened.
- **Evidence of adoption:** none; single paper, no code, no reproduction. Accuracy gains are under 1 point.
- **Major organizations using it:** none documented
- **Open-source implementation:** none found
- **Paper:** https://arxiv.org/abs/2612.19194
- **Code:** none
- **Relationship to existing course material:** lessons/module-12/lesson-02.md (Cui et al. entropy mechanism), lessons/module-14/lesson-02.md and projects/module-14-reasoning-rl.md (entropy stability metrics). `lookup "entropy collapse"` / `"selection term"`: no topic file. New.
- **Potential course lesson:** an exercise in 14.2: compute W and S on the lab's GRPO run (teacher-force the new policy on stored rollouts vs fresh rollouts) and say which term moved.
- **Confidence:** low
- **Recommendation:** monitor; promote if code appears or a second group reports the W/S split on another model family or an RL stack logs it.

### C-20261216-03 · Rescaling removes most of the "trained-in-NVFP4" served-loss advantage: compare format-trained and round-after models only after function-preserving rescaling

- **Class:** B
- **Date discovered:** 2026-12-16
- **Date published:** 2026-12-12 (arXiv:2612.19886v1)
- **Source:** https://arxiv.org/abs/2612.19886 (full text https://arxiv.org/html/2612.19886v1)
- **Organization/researchers:** Harvey Dam, Ganesh Gopalakrishnan (University of Utah), Vinu Joseph (NVIDIA)
- **Category:** quantization
- **What changed:** A methodological result: when a model trained with NVFP4 rounding in the forward pass is compared with a 16-bit model rounded afterward, most of the former's served-loss advantage comes from how scale is distributed across coordinates (storage), not the learned function. A transformer's unrounded predictions are invariant to moving a hidden coordinate's scale between the writing and reading layer; applying the same SmoothQuant-style balancing to both models of a pair changes the comparison.
- **Technical summary:** (authors' numbers) Qwen2-architecture models of 48M, 114M and 322M trained on FineWeb-Edu at 5-20 tokens per parameter (plus 48M at 60); nine matched pairs analysed. Per-coordinate factors a_j proportional to (||W_col j||^2 / E[x_j^2])^(1/4), geometric mean one, clipped to [1e-3, 1e3], applied at five places. At 48M/20 tpp rescaling lowers the 16-bit model's served loss by 0.0146 nats and raises the format-trained model's by 0.0194. After rescaling the format-trained model has the higher served loss in 8 of 9 pairs; in the ninth (long-trained) rescaling removes ~90% of its lead. Limitations stated: depends on the chosen rescaling rule; one seed at longer training; claim limited to NVFP4 (MXFP4's power-of-two block scales barely change); small models, one architecture and corpus, AdamW, validation loss only; pairs differ in PyTorch build/GPU/micro-batch.
- **Why it might matter:** Lesson 08.3 teaches the NVFP4 recipe and the projects/module-08-precision-plan.md asks students to decide between low-precision training and rounding after training. This is a cheap, CPU-scale confound check ("did you rescale both before comparing?") that fits the course's "how do we know a change helped" thread.
- **Evidence of adoption:** none; single small-scale paper, no code.
- **Major organizations using it:** none documented
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2612.19886
- **Code:** none
- **Relationship to existing course material:** lessons/module-08/lesson-01.md and lesson-03.md (block scaling, NVFP4), lessons/module-15/lesson-04.md (SmoothQuant), projects/module-08-precision-plan.md. `lookup "NVFP4"` / `"SmoothQuant"`: no topic file on this question. New.
- **Potential course lesson:** an 08.3 exercise: take a tiny model, apply function-preserving per-coordinate rescaling, verify unrounded logits are unchanged, then show NVFP4-rounded loss moves.
- **Confidence:** low
- **Recommendation:** monitor; promote if confirmed at larger scale or by a second group, or if quantization toolkits adopt pre-rounding rescaling for FP4 comparisons.

### C-20261217-01 · Predicting reward hacking in RLVR from gradient geometry: verifier confusion-matrix statistics (Youden's J, precision) provably cannot predict it; a linearized-kernel simulation ranks verifiers better

- **Class:** B
- **Date discovered:** 2026-12-17
- **Date published:** 2026-12-15 (arXiv:2612.24033v1)
- **Source:** https://arxiv.org/abs/2612.24033 (full text https://arxiv.org/html/2612.24033v1)
- **Organization/researchers:** Tobias Steinbrecher, Florian E. Dorner, Fanny Yang (ETH Zurich; Dorner also MPI for Intelligent Systems, Tuebingen)
- **Category:** RL/post-training
- **What changed:** A theory-plus-experiment argument that the usual way to judge an imperfect verifier before RLVR (its false-positive/false-negative rates, summarized as Youden's J or precision) is not enough. Proposition 1: with a log-linear policy and at least 4 actions, two verifiers with identical initial confusion matrices (J in (1/2, 1)) can drive exact policy gradient to accuracy 1 and to accuracy 0 respectively; what decides it is how true-positive vs false-positive completions align in gradient (feature) space. Proposed predictor: sample a fixed bank of base-model completions, use their gradients as frozen features (tangent kernel K = XX^T, CountSketch-compressed), and simulate linearized policy-gradient RLVR once per verifier on that bank, scoring each simulated policy against oracle labels.
- **Technical summary:** (authors' numbers) Qwen2.5-1.5B/7B and Llama-3.1-8B on MATH; Qwen2.5-Coder-1.5B/7B on MBPP. Verifiers are real LLM judges (7 judge models 0.5B-12B x 3 prompt templates x acceptance thresholds: 126 verifiers on MATH for two models, 21 for the other pairs); 315 real RLVR runs (Dr. GRPO without IS/KL, SGD lr 0.1). Mean Spearman correlation with post-RLVR accuracy across five pairs: simulation endpoint 0.616, per-verifier peak 0.692, step-20 readout 0.708 (chosen post hoc); baselines precision 0.442, Youden's J 0.276, per-prompt precision 0.51. Wins on 4 of 5 pairs (Qwen2.5-7B/MATH endpoint 0.394). Over ten training seeds in one setting the simulation (0.45) is far above J (-0.01) but indistinguishable from precision (0.43). About 10% of oracle labels keeps correlations within ~0.05. Ablations (shuffled gradients, within-prompt kernel only, identity kernel) drop peak correlation to at most 0.44. Stated limitations: finite bank misses completions that become likely late; kernel fixed at initialization (drift); up to 8B, SGD only, LLM-judge verifiers only; rank correlations over a fixed pool, not absolute accuracy, and still far from perfect.
- **Why it might matter:** Lesson 12.1 teaches that a verifier is described by its false-positive and false-negative rates, measured on a probe set and on the policy's own samples. This paper gives a clean counterexample and a measured result that those numbers rank verifiers poorly, and says which extra quantity (gradient alignment of accepted-wrong vs accepted-right completions) matters. That sharpens the lesson's claim without replacing the probe-set method.
- **Evidence of adoption:** none; single paper, released 2 days ago; code linked.
- **Major organizations using it:** none documented
- **Open-source implementation:** https://github.com/tobistei/reward-hacking-gradients (linked from the arXiv page; GitHub of outside projects not reachable from this session, not opened)
- **Paper:** https://arxiv.org/abs/2612.24033
- **Code:** https://github.com/tobistei/reward-hacking-gradients
- **Relationship to existing course material:** lessons/module-12/lesson-01.md (verifier false-positive/false-negative rates, probe set, lab Part A); lessons/module-16/lesson-04.md (reward hacking cases); research/daily/2026-12-16.md C line on AWE verifier-truth-gap monitor (2612.20932, same question, listing-level). `lookup "reward hacking"`, `"Youden"`, `"tangent kernel"`: no topic file. New.
- **Potential course lesson:** a dated 12.1 extension or exercise: reproduce the Proposition 1 counterexample with a 4-action log-linear bandit in a few lines of NumPy (same confusion matrix, opposite outcomes), then discuss why the probe set's false-positive rate is necessary but not sufficient.
- **Confidence:** low
- **Recommendation:** monitor; the toy counterexample alone may be teachable. Promote if a second group confirms the ranking gain at larger scale or with non-SGD optimizers, or an RL stack adopts a pre-training verifier check of this kind.

### C-20261219-01 · IsoExec: bitwise-identical trainer and rollout log-probabilities in RL via numerics contracts compiled into a shared schedule (SkyRL, veRL, Slime; vLLM, SGLang, Megatron)

- **Class:** B
- **Date discovered:** 2026-12-19
- **Date published:** 2026-12-16 (arXiv:2612.27534v1)
- **Source:** https://arxiv.org/abs/2612.27534 (full text https://arxiv.org/html/2612.27534v1)
- **Organization/researchers:** Alexander Jiang, Han-Ju Chen, Jia-Wei Jiang, Charlie Ruan, Shushi Hong, Sumanth Hegde, Eric Tang, Philipp Moritz, Lingxiao Ma, Tianqi Chen, Ion Stoica (UC Berkeley, Texas A&M, U. Washington, CMU, Anyscale, Tile-AI per the HTML version)
- **Category:** RL/post-training
- **What changed:** Instead of aligning individual rounding points or using batch-invariant kernels one by one, IsoExec splits the model into regions with "numerics contracts" (fixed dtypes, outputs bitwise invariant to batching and sharding choices). Any schedule satisfying the contracts preserves every output bit, and one verified schedule is shared by trainer and inference runtime, while numerics-neutral choices (placement, pipelining) stay free per runtime.
- **Technical summary:** (authors' numbers) Zero trainer/sampler log-prob mismatch over 220 steps on Qwen3.5, Qwen3.8, GLM-5.3-Flash and DeepSeek-V4.1-Flash; bitwise-identical BF16 log-probs across Hopper and Blackwell (vLLM on H100, Megatron on B200: rollout 0.88x native, scoring 1.93x). End-to-end time per generated token 4.1-21.5% lower on five BF16 workloads (28.7% on mixed-precision DeepSeek-V4.1-Flash, not like-for-like since native SkyRL trains only in BF16). Qwen3.8-27B in SkyRL: trainer scoring -41.1%, actor update -15.4%, rollout generation +7.7%. Kernel speed vs vLLM 0.33: 0.77-1.61x decode; some prefill kernels much slower (GLM-5.3 sparse attention 0.19-0.55x, Gated DeltaNet 0.27-0.32x). Limitations from the text: no reward curves or downstream-quality comparison with vs without mismatch (the quality harm is cited from prior work); most runs 50 steps on one 8-GPU node, multi-node 10 steps; FP32 partials can double all-reduce traffic; cross-generation bitwise agreement shown for BF16 only.
- **Why it might matter:** Lessons 12.3 and 14.3/14.5 teach trainer/sampler mismatch and its corrections (truncated IS, score centering); 01.5 teaches batch invariance and the new fingerprinting workflow. A system claiming to remove mismatch by construction at near-native speed, inside three RL stacks, changes the experimental question from "how much correction" to "is mismatch zero, and does that change learning" — which the paper itself does not measure, a good exercise for students.
- **Evidence of adoption:** integration into SkyRL, veRL and Slime through their entry points is stated (authors); not stated whether merged upstream or forks. Not verified in those projects (GitHub of outside projects not reachable from this session).
- **Major organizations using it:** none documented beyond the authors' groups (Anyscale is SkyRL's maintainer; author claim)
- **Open-source implementation:** github.com/FirstLight-org/IsoExec (linked in the paper; not opened, no access)
- **Paper:** https://arxiv.org/abs/2612.27534
- **Code:** github.com/FirstLight-org/IsoExec (as linked in the paper; unverified)
- **Relationship to existing course material:** lessons/module-12/lesson-03.md (staleness and sampler mismatch), lessons/module-14/lesson-03.md and lesson-05.md (truncated IS, score centering), lessons/module-01/lesson-05.md (batch invariance); research/deferred/rl-mismatch-rounding-location-alignment.md (its bar: code plus independent reproduction, or adoption in verl/TRL/TorchTitan; IsoExec is a different mechanism with code and a claimed veRL integration, so it is new evidence for that topic's question rather than for its specific fix); research/accepted/bitwise-deterministic-training.md (Certunda, BitExact). `lookup "training-inference mismatch"`: no IsoExec record.
- **Potential course lesson:** a dated 12.3 or 14.3 note: three routes to zero mismatch (align rounding locations, certified rounding, shared verified schedule) with their costs, plus an exercise asking what experiment would show that zero mismatch improves learning (the missing reward-curve comparison).
- **Confidence:** medium
- **Recommendation:** monitor; consider attaching to research/deferred/rl-mismatch-rounding-location-alignment.md (or a sibling topic) and review for ADD if the integration is confirmed upstream in veRL/SkyRL/Slime or a training-quality comparison appears.
