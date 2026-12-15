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
