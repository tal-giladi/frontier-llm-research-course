# Staging — things worth considering

Temporary document for the current week. The daily run appends class **A** and **B**
candidates here (full records); the weekly review evaluates them, archives this content into
`weekly/YYYY-Www.md`, and resets this file. Nothing here is course material.

## Candidates

### C-20261201-01 · cuDNN Linear Attention: vendor-shipped fused Mamba-2 / GDN / GDP / KDA / GDN-2 kernels (training fwd+bwd, Blackwell)

- **Class:** B
- **Date discovered:** 2026-12-01
- **Date published:** 2026-11-26
- **Source:** https://arxiv.org/abs/2611.36424
- **Organization/researchers:** NVIDIA (J. Park, J. Cui, S. Jiang, M. Guo, A. Gopal, V. Agarwalla, T. Liu, Y.-J. Chen, Y. Xu; NVIDIA affiliation stated for at least the later authors, page formatting garbled)
- **Category:** efficiency
- **What changed:** NVIDIA ships open-source fused linear-attention kernels in cuDNN / cudnn-frontend (PyPI `nvidia-cudnn-frontend` 1.33.0, released 2026-11-18, lists "New OSS Linear Attention Kernels": GDN, KDA, Mamba-2, GDN-2, GDP forward and backward, benchmarked on GB300). The arXiv paper documents the design.
- **Technical summary:** One persistent kernel per pass (chunked forward and backward); when batch x heads cannot fill the GPU, intra-card context parallelism or a split over the value dimension (credited to prior FlashQLA work); fuses q/k L2-norm and gate transforms; recurrent state held in fp32 in tensor memory, 16-bit operands. Targets Blackwell only (SM100/SM103); no Hopper path described. Reported on GB200 (company claim): delta-rule kernels up to 7.1x fwd / 8.1x bwd over reference Triton (FLA), up to 3.2x over FlashQLA and 6.1x over FlashKDA; Mamba-2 up to 15.9x over FLA and 4.2x over mamba_ssm forward.
- **Why it might matter:** Module 5 times linear/hybrid arms with flash-linear-attention's Triton `chunk_kda` / `chunk_gated_delta_rule` and warns that kernel quality decides "when sub-quadratic attention is worth it". A vendor library kernel that is several times faster than FLA would change the measured crossover point on Blackwell, so the kernel used for the linear arm becomes a stated experimental variable. It is also an adoption signal: the gated delta rule and KDA are now first-class ops in a core NVIDIA library, not only in research Triton code.
- **Evidence of adoption:** Shipped in an official NVIDIA library release (cudnn-frontend 1.33.0 on PyPI). Speedups are the vendor's own measurements (company claim), not independently reproduced. No integration with vLLM, SGLang, Megatron or FLA is stated in the paper (a third-party mirror of cudnn-frontend 1.28.0 notes mentions a drop-in routing of FLA ops to cuDNN; not verified at a primary source).
- **Major organizations using it:** NVIDIA (vendor). Users not yet documented.
- **Open-source implementation:** https://github.com/NVIDIA/cudnn-frontend (stated in the paper; GitHub not reachable from this session); package https://pypi.org/project/nvidia-cudnn-frontend/
- **Paper:** https://arxiv.org/abs/2611.36424
- **Code:** https://pypi.org/project/nvidia-cudnn-frontend/
- **Relationship to existing course material:** lessons/module-05/lesson-01.md and lessons/module-05/lesson-03.md (fla 0.5.2 kernels as the linear-attention timing path); related deferred topics research/deferred/tlx-blackwell-attention-kernels.md (Blackwell attention kernels) and research/deferred/linear-attention-state-quantization.md.
- **Potential course lesson:** a dated note in 05.3 that the measured linear-vs-dense crossover depends on the kernel (FLA Triton vs cuDNN on Blackwell), and an optional `linear_mode="cudnn"` arm for B200 learners; no new mechanism.
- **Confidence:** medium
- **Recommendation:** monitor; re-check for independent benchmarks or adoption by vLLM/SGLang/Megatron, then review as a dated note in 05.3 (consider together with tlx-blackwell-attention-kernels).

### C-20261201-02 · MXFP8 attention can leak masked future tokens through shared block scales (causality-preserving MXFP8 attention)

- **Class:** B
- **Date discovered:** 2026-12-01
- **Date published:** 2026-11-26
- **Source:** https://arxiv.org/abs/2611.36044
- **Organization/researchers:** P. Patel, R. Jain, T. Bhalla (affiliations not listed)
- **Category:** quantization
- **What changed:** Shows that in Transformer Engine's stock MXFP8 attention, the 1x32 block scale shared across tokens lets a masked future token change how an earlier value is rounded, so earlier predictions depend on future tokens (a causality violation that a mask does not prevent). Demonstrated on released language models.
- **Technical summary:** Fix: token-local scales inside mixed value blocks, folded into the attention weights, keeping native MXFP8 for both forward matmuls; dequantized-input backward for training; MXFP8 KV cache for inference. Reported: Qwen3-4B-Base at 32K, top-1 disagreement between full-sequence and prefix predictions falls from 0.416% to 0.021% (BF16 reference 0.015%); training at 32K +4.9% throughput and -5.2% peak memory vs BF16; single-request decode +3.8% to +9.9% over vLLM FP8 attention + FP8 KV cache at 4K–32K.
- **Why it might matter:** A concrete, testable failure mode at the intersection of Module 8 (block-scaled MX formats) and the course's correctness suite (causal check): a prefix-vs-full-sequence prediction test catches it, and the mechanism (scale sharing along the token axis) is teachable by hand with tiny numbers. Also a caution for any MXFP8 long-context training comparison.
- **Evidence of adoption:** single paper, no code released, not independently reproduced; the Transformer Engine claim is the authors' and has not been confirmed by NVIDIA.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2611.36044
- **Code:** none
- **Relationship to existing course material:** lessons/module-08/lesson-02.md (MXFP8 block scaling, Transformer Engine recipes); labs/common/frontierlab/precision/linear.py (mxfp8 1x32 blocks); course correctness suite causal check (lessons/module-01/lesson-01.md). New topic in the registry.
- **Potential course lesson:** a "common mistakes" / correctness-suite item in Module 8: a scale block that spans the token axis breaks causality; test with prefix-vs-full predictions.
- **Confidence:** medium
- **Recommendation:** monitor; promote if Transformer Engine acknowledges or patches the behaviour, or code / an independent reproduction appears.

### C-20261201-03 · On-policy self-distillation does not need a correct privileged trajectory

- **Class:** B
- **Date discovered:** 2026-12-01
- **Date published:** 2026-11-26
- **Source:** https://arxiv.org/abs/2611.35936
- **Organization/researchers:** G. Radevski, K. Gashteovski, S. Saralajew, G. Solmaz, A. Shaker, C. Lawrence, G. Glavaš (affiliations not listed on the abstract page; under review at ARR)
- **Category:** RL/post-training
- **What changed:** In on-policy self-distillation (the model, conditioned on a privileged trajectory, acts as teacher on its own rollouts), the privileged expert trajectory being correct mostly does not matter on text and vision-language math reasoning; SFT on incorrect expert trajectories, by contrast, gives clearly weaker students.
- **Technical summary:** Analysis of the teacher signal: correct and incorrect privileged contexts give nearly the same per-token update directions; they differ mainly on final-answer tokens, which carry little of the loss.
- **Why it might matter:** Bears on how on-policy distillation data is filtered (verification cost) and on how a distillation experiment should be controlled: a "verified vs unverified teacher context" ablation is cheap to add to the 13.2 lab.
- **Evidence of adoption:** single paper, not reproduced, no code.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2611.35936
- **Code:** none
- **Relationship to existing course material:** lessons/module-13/lesson-02.md (off-policy vs on-policy distillation, self-distillation control); related research/deferred/agent-test-time-training-stability.md (self-distillation in deployed agents).
- **Potential course lesson:** none yet; possible ablation in the 13.2 lab.
- **Confidence:** low
- **Recommendation:** monitor

### C-20261202-01 · Draw-once (coupled) stochastic rounding when exporting trainer weights to a low-precision RL sampler

- **Class:** B
- **Date discovered:** 2026-12-02
- **Date published:** 2026-11-28
- **Source:** https://arxiv.org/abs/2611.39082
- **Organization/researchers:** Chuyue Wang, Shi Wang (equal contribution; affiliations not listed on the abstract page)
- **Category:** RL/post-training
- **What changed:** When RL trainers export weights to an FP8 sampler with stochastic rounding, drawing fresh random roundings at every export makes trainer and sampler disagree on token probabilities for the same checkpoint and forces many weights to change between exports. The paper draws one random threshold per weight once and reuses it at every export ("draw-once rounding").
- **Technical summary:** Claims the coupling keeps each export's marginal stochastic-rounding distribution (so each export stays unbiased) while minimizing, in expectation, any convex cost of how far the exported weight moves between exports. Reported (authors' runs, two Qwen3 sizes, two FP8 grids): +11.1 to +19.4 points average held-out logic-puzzle accuracy over fresh draws during training; for Qwen3-0.6B with power-of-two scales, fresh draws need 266x as many bytes to encode changed weights; on 4 GPUs, overlapping sampling and training with draw-once gives 1.26x the synchronous optimizer step rate.
- **Why it might matter:** A small, testable mechanism inside 14.3 (rollout systems and staleness): the rounding policy at weight sync is an unlisted source of trainer/sampler mismatch and of weight-sync bandwidth. A CPU demo (fresh vs coupled stochastic rounding of a slowly changing FP32 tensor to an FP8 grid; count changed elements and measure bias) fits the 08.1 rounding code already in `labs/common/frontierlab/precision/formats.py`.
- **Evidence of adoption:** single paper, no code, not reproduced; no RL stack (verl, TRL, OpenRLHF, slime) documents it.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2611.39082
- **Code:** none
- **Relationship to existing course material:** lessons/module-14/lesson-03.md (rollout systems, staleness, weight sync); lessons/module-08/lesson-01.md (stochastic rounding). Related deferred topics research/deferred/bf16-stochastic-rounding-rl.md (stochastic rounding of FP32 masters to BF16 in RLVR; this paper is a different use of SR, at export to the sampler, so it does not meet that topic's "independent confirmation" bar) and research/deferred/rl-mismatch-rounding-location-alignment.md (rounding as a source of training-inference mismatch).
- **Potential course lesson:** a "common mistakes" item or short worked example in 14.3: fresh stochastic rounding at every FP8 export changes many weights and the sampler's log-probs; coupled rounding keeps unbiasedness without the churn.
- **Confidence:** low
- **Recommendation:** monitor; consider together with bf16-stochastic-rounding-rl and rl-mismatch-rounding-location-alignment if code or adoption in an RL stack appears.

### C-20261202-02 · Ratio-Free Policy Optimization (RFPO): reward-weighted likelihood instead of importance ratios under rollout reuse and engine drift

- **Class:** B
- **Date discovered:** 2026-12-02
- **Date published:** 2026-11-28
- **Source:** https://arxiv.org/abs/2611.38446
- **Organization/researchers:** Xiaohu Xie, Shahin Boluki, Ketan Ramaneti, Apoorva Kumar, Benjamin Z. Yao (affiliations not listed on the abstract page)
- **Category:** RL/post-training
- **What changed:** Argues practical LLM RL is never strictly on-policy (rollouts reused across several optimizer steps, sampled by a separate inference engine) and that once this drift is large, importance-weighted estimators (GRPO) have higher gradient error than a ratio-free one. Proposes RFPO: reward-weighted maximum likelihood with z-score advantages, negative samples and a per-token trust region; no importance ratio, no reference model, no KL term.
- **Technical summary:** Frames GRPO and iterative rejection-sampling SFT as points in one on-policy fine-tuning loop; bias-variance analysis of ratio vs ratio-free gradients as a function of drift. Reported on Qwen3-4B (math and code): RFPO stays stable as optimizer steps per batch increase, while GRPO degrades and collapses on LiveCodeBench-v6; about 1.4x faster per step than KL-free GRPO on math (authors' runs).
- **Why it might matter:** 14.2 runs a controlled objective comparison and 14.3 measures staleness; "steps per batch" (rollout reuse) as the swept variable, with a ratio-free arm, is a cheap addition that tests whether the importance ratio helps or hurts at the course's drift levels.
- **Evidence of adoption:** single paper, no code, not reproduced.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2611.38446
- **Code:** none
- **Relationship to existing course material:** lessons/module-14/lesson-01.md (objectives derived), lessons/module-14/lesson-02.md (controlled objective comparison), lessons/module-14/lesson-03.md (staleness); related research/deferred/rl-prefix-kl-trust-region-clipping.md (trust regions under mismatch).
- **Potential course lesson:** none yet; possible extra arm in the 14.2 comparison.
- **Confidence:** low
- **Recommendation:** monitor; promote if code or an independent comparison under controlled drift appears.

### C-20261202-03 · Teacher choice in on-policy distillation: proximity (teacher log-prob on student tokens) over teacher strength

- **Class:** B
- **Date discovered:** 2026-12-02
- **Date published:** 2026-11-28
- **Source:** https://arxiv.org/abs/2611.38593
- **Organization/researchers:** Zhiyuan Ma (single author; affiliation not listed on the abstract page)
- **Category:** RL/post-training
- **What changed:** Compares choosing an on-policy-distillation teacher by benchmark strength vs by the teacher's mean log-probability on the student's own early reasoning tokens. A "future self" teacher (the same starting model after RL) scored highest on that proximity measure and gave the largest gain; two stronger teachers left the student worse.
- **Technical summary:** Code: 172 competitive-programming problems; future-self teacher raised the student's mean score from 7.10 to 13.55 (of 100); two stronger teachers left it below 4. A demonstration-then-execution-reward recipe showed no clear gain over the best distillation checkpoint. The proximity ranking was found retrospectively on code and then tested prospectively on competition math, where the future-self student finished 7.0 points ahead of a student taught by a stronger 32B teacher.
- **Why it might matter:** 13.2 teaches on-policy distillation (per-token reverse KL on the student's samples). A teacher-selection rule that costs one scoring pass is a concrete, cheap pre-experiment check, and the claim that a stronger teacher can hurt is directly testable in the 13.2 lab.
- **Evidence of adoption:** single-author paper, small evaluation set (172 problems), no code, not reproduced.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2611.38593
- **Code:** none
- **Relationship to existing course material:** lessons/module-13/lesson-02.md (on-policy distillation); related staging item C-20261201-03 (correctness of the privileged context in on-policy self-distillation; a different question about the same method).
- **Potential course lesson:** none yet; possible "teacher proximity" pre-check in the 13.2 lab.
- **Confidence:** low
- **Recommendation:** monitor; review together with C-20261201-03 if a second source on teacher selection for on-policy distillation appears.

### C-20261203-01 · Generative Curation (GC-LLM / GC-Cascade): an LLM curator for HTML extraction and filtering of pretraining data, distilled into a cheap cascade (Atlantic-CC)

- **Class:** B
- **Date discovered:** 2026-12-03
- **Date published:** 2026-12-01
- **Source:** https://arxiv.org/abs/2612.02061
- **Organization/researchers:** Michael J. Ryan, William Held, Suhas Kotha, Yejin Choi, Diyi Yang, Percy Liang (affiliations not listed on the abstract page)
- **Category:** data
- **What changed:** Replaces the usual rule-based HTML extraction plus a fastText/classifier quality filter with one LLM that is given a natural-language description of useful training data and does both extraction and filtering; then distills it into a FastText -> 26M transformer -> 68M BERT cascade so it runs at web scale.
- **Technical summary:** On a fixed Common Crawl pool the LLM curator keeps 13.5x the tokens of DCLM and 1.3x those of Nemotron-CC; 157M/1B/2.9B models trained on its output reach up to 12.9% lower bits per byte than both baselines on two evaluation suites (authors' runs). The cascade agrees with the LLM curator on 94.6% of filtering decisions and lowers bits per byte by a further 5.3-9.1% at 1B and 2.9B. Used to build Atlantic-CC, a 17.1T-token dataset; the abstract says code and models are released (no repository or dataset URL on the abstract page).
- **Why it might matter:** 10.2 teaches the FineWeb-Edu / DCLM / Nemotron-CC classifiers and the trade-off between quality and kept tokens. A curator that both keeps more tokens and lowers loss challenges the "filtering throws away most of the web" framing, and the cascade-distillation step is a cheap, reproducible pattern (agreement rate with the expensive judge as the acceptance metric) that fits the 10.2 lab.
- **Evidence of adoption:** single paper from a major academic group; small-model results only (<=2.9B); not independently reproduced; released dataset not yet located or used by others.
- **Major organizations using it:** none documented.
- **Open-source implementation:** stated in the abstract; URL not given on the abstract page
- **Paper:** https://arxiv.org/abs/2612.02061
- **Code:** none located (abstract says released)
- **Relationship to existing course material:** lessons/module-10/lesson-02.md (quality classifiers: FineWeb-Edu, DCLM, Nemotron-CC); lessons/module-10/lesson-03.md (rephrasing / synthetic data); labs/common/frontierlab/datax/quality.py (DCLM-style fastText filter).
- **Potential course lesson:** a dated extension in 10.2: LLM-as-curator distilled into a classifier cascade, measured by agreement with the curator and by kept-token yield vs loss.
- **Confidence:** medium
- **Recommendation:** monitor; promote to A if the Atlantic-CC dataset/code is public and a second group trains on it or compares against it at larger scale.

### C-20261203-02 · Budget forcing re-measured: forced "Wait" extensions add little beyond the token cap and run-to-run noise

- **Class:** B
- **Date discovered:** 2026-12-03
- **Date published:** 2026-12-01
- **Source:** https://arxiv.org/abs/2612.02436
- **Organization/researchers:** Luis Leal (single author; affiliation not listed on the abstract page)
- **Category:** reasoning
- **What changed:** Re-measures the s1 budget-forcing claim (forced "Wait" extensions raised s1-32B AIME24 from 50.0% to 56.7%) with about 410,000 answers from ten open models plus a re-analysis of the s1 authors' released outputs.
- **Technical summary:** On s1-32B over 150 competition problems, four forced extensions changed accuracy by +0.67 points (inside a pre-registered +/-5 point equivalence margin) at 28% more thinking tokens; capping thinking at 2,000 tokens cost about 10.8 points, so the "scaling curve" is mostly truncation. In the s1 files the headline gain comes from 2 of 30 problems and none of 42 forcing comparisons is significant. Across six reasoning models at an 8,192-token budget the effect is small, driven by two models, and its sign depends on how capped traces are scored. Identical greedy requests changed the grade of 3-7% of answers. A small distilled model forced to continue looped to the cap. The author notes the pipeline does not reproduce the published s1-32B baseline. Code/data stated on the arXiv page: github.com/llealgt/budget-forcing-fails (not opened from this session).
- **Why it might matter:** 13.4 implements budget forcing (truncation with Qwen3's stop-thinking sentence) and labels it PROMISING on the Qwen3 report alone; this paper separates the truncation effect from the extension effect and quantifies greedy-decoding grade noise, both of which change how the 13.4 budget curve and any extension arm should be measured and reported (seeds, equivalence margins).
- **Evidence of adoption:** single-author replication/critique with released code (as stated); not peer reviewed; does not reproduce the s1 baseline, which weakens the comparison.
- **Major organizations using it:** none documented.
- **Open-source implementation:** https://github.com/llealgt/budget-forcing-fails (as stated on the arXiv page; not opened)
- **Paper:** https://arxiv.org/abs/2612.02436
- **Code:** https://github.com/llealgt/budget-forcing-fails (as stated on the arXiv page)
- **Relationship to existing course material:** lessons/module-13/lesson-04.md (budget forcing, thinking budgets); lessons/module-15/lesson-01.md (test-time compute comparisons); related research/deferred/reasoning-wait-marker-provenance.md (a different question about the "wait" marker; not new evidence for that topic).
- **Potential course lesson:** a "common mistakes" / evidence note in 13.4: distinguish truncation from extension, report run-to-run grade noise, use an equivalence margin.
- **Confidence:** medium
- **Recommendation:** monitor; consider for a dated evidence note in 13.4 if a second source confirms or the s1 authors respond.

### C-20261203-03 · Stale-sample rejection rules hurt asynchronous RL: correct with the behaviour ratio, keep all samples, put lag on short responses

- **Class:** B
- **Date discovered:** 2026-12-03
- **Date published:** 2026-11-30
- **Source:** https://arxiv.org/abs/2612.00091
- **Organization/researchers:** Xinyu Zhang (single author; affiliation not listed on the abstract page)
- **Category:** RL/post-training
- **What changed:** Tests Gradient-Aware Scheduling (tighten allowed staleness exponentially with task difficulty) with exact per-sample lag control, held-out evaluation, multiple seeds and 348 runs on 8 H200s, and finds the proposed remedy (and other stale-sample rejection rules) harmful.
- **Technical summary:** Without the behaviour-policy ratio, 7 of 26 runs at lag 2-16 collapsed to zero pass rate; with a clipped ratio, lag up to 8 cost nothing and lag 16-32 cost 2.5-7.7 points. At lag 32 staleness on hard levels cost 5.8 points vs 0.6 on easy ones, but via response length and lag, not curvature (Fisher spectrum roughly flat, against the claimed 39x rise). Lag 4 was free on code but cost 17 points on GSM8K. In an emulated 8-actor system every rejection rule (GAS, version cap, divergence threshold) cut pass rate by 1.3-10.5 points because it drops the long responses that drive learning; keeping all samples matched synchronous training per update at 1.9x the update rate; a 7B model showed the same pattern (authors' runs).
- **Why it might matter:** 14.3 sets a staleness bound and asks "when does a larger bound buy nothing"; this gives a testable design rule for the bounded-staleness sampler (do not reject stale samples, record behaviour log-probs, clip, schedule lag onto short responses) and a falsifiable claim about length-dependent staleness cost that the course lab could measure.
- **Evidence of adoption:** single-author paper, no code, not reproduced; consistent with the course's own 14.3 measurement (corrected stale arms at bound 8 within noise; ignoring staleness collapsed a seed).
- **Major organizations using it:** none documented.
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2612.00091
- **Code:** none
- **Relationship to existing course material:** lessons/module-14/lesson-03.md (rollout systems and staleness); staging C-20261202-02 (RFPO, rollout reuse and drift) and C-20261202-01 (weight export rounding) are in the same lesson's area.
- **Potential course lesson:** a possible extra arm in the 14.3 lab: per-sample lag by response length vs a rejection rule at equal throughput.
- **Confidence:** low
- **Recommendation:** monitor; review together with C-20261202-02 as "14.3 staleness evidence" if code or a second group's result appears.

### C-20261204-01 · Long-context speculative decoding is limited by distance, not length: the "proximity law" and FreeLong (target-selected working set for the drafter)

- **Class:** B
- **Date discovered:** 2026-12-04
- **Date published:** 2026-12-02
- **Source:** https://arxiv.org/abs/2612.03576
- **Organization/researchers:** Xiaolin Lin, Kai-Chiang Wu, Freddy Gabbay, Shaoyi Huang, Bing Li, Grace Li Zhang (affiliations not listed on the abstract page)
- **Category:** inference
- **What changed:** Explains why drafter acceptance collapses on long inputs: acceptance stays high while the text the next tokens depend on lies within the drafter's effective range (the longest distance it saw in training, or its attention window) and falls when that text is farther back; input length alone matters less.
- **Technical summary:** The effect is reported for EAGLE-3, DFlash and DSpark drafters on several targets. FreeLong (training-free, lossless) uses the target's own attention to pick the needed sentences and gives the drafter only those plus the most recent tokens (a 2K-token working set). Across ten released drafters at 32K and 128K tokens: acceptance 1.8-2.6x the original drafters on RULER, 1.2-2.6x on AgentLongBench; in SGLang 1.6-6.6x faster than the target alone and 1.2-2.3x faster than the original drafters (authors' runs).
- **Why it might matter:** 15.2 measures acceptance by draft position and predicts speed-up from it, but only on short contexts. A drafter that silently loses acceptance at 32K+ turns a reported speed-up into a context-length-dependent one; the proximity law is a falsifiable, cheap-to-test design rule (bucket acceptance by distance to the needed span, not by input length).
- **Evidence of adoption:** single paper; implemented on SGLang per the abstract; not reproduced; no code link on the abstract page.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none located
- **Paper:** https://arxiv.org/abs/2612.03576
- **Code:** none located
- **Relationship to existing course material:** lessons/module-15/lesson-02.md (speculative decoding, EAGLE-3 acceptance, batch-size caveat); research/deferred/speculative-decoding.md (cluster on relaxed verification and drafts; long-context acceptance is not in it, so this is a new sub-question, not new evidence for the deferred items).
- **Potential course lesson:** a dated extension in 15.2: acceptance vs distance-to-evidence at fixed input length, with the drafter's training length as the predicted break point.
- **Confidence:** medium
- **Recommendation:** monitor; promote if code appears or an engine (SGLang/vLLM) adopts a distance-aware drafter context, or a second group reports the same break point.

### C-20261204-02 · DR Tulu 2 / DR-Anything: RL for deep-research agents in simulated local-search environments, with no reported sim-to-real gap

- **Class:** B
- **Date discovered:** 2026-12-04
- **Date published:** 2026-12-01
- **Source:** https://arxiv.org/abs/2612.02821
- **Organization/researchers:** Zijian Chen, Gonçalo Faria, Jingming Zhuo, Rulin Shao, Shashank Gupta, Dongfu Jiang, Luke Zettlemoyer, Pang Wei Koh, Noah A. Smith, Faeze Brahman, Pradeep Dasigi, Akari Asai (affiliations not listed on the abstract page; author list matches the AI2 / UW DR Tulu line)
- **Category:** agents
- **What changed:** Replaces live web search during agent RL with a simulated environment built per task: from a document collection and a few seed examples, an agent generates grounded questions with verifiers and expands the local corpus with pages it is likely to query (general web, finance, science).
- **Technical summary:** Local retrieval cuts search wait per rollout about 233x and removes per-query API cost. Authors report agents trained in simulation perform on par with agents trained on live search. DR-Tulu2-4B, trained only in simulation, is reported best among open deep-research agents on 9 of 10 benchmarks (authors' runs).
- **Why it might matter:** 16.3 states that multi-turn agent RL cost is rollout-bound and includes environment latency in its cost formula; a controlled sim-vs-live comparison is exactly the kind of experiment that decides whether a cheap environment is a valid proxy. The "no sim-to-real gap" claim is testable and would change how agent-RL experiments are budgeted.
- **Evidence of adoption:** single paper from a major academic group with a prior open release (DR Tulu); code/data/model not linked on the abstract page yet; not reproduced.
- **Major organizations using it:** none documented beyond the authors.
- **Open-source implementation:** none located on the abstract page
- **Paper:** https://arxiv.org/abs/2612.02821
- **Code:** none located
- **Relationship to existing course material:** lessons/module-16/lesson-03.md (multi-turn agent RL, Search-R1 masking, rollout cost); research/deferred/agent-training-data-synthesis-graphforge.md (synthetic agent-training data via simulation; different question: task synthesis rather than a simulated retrieval environment).
- **Potential course lesson:** a dated note in 16.3 on environment fidelity: how to measure a sim-to-real gap (same policy, same tasks, live vs local retrieval) before trusting simulated rollouts.
- **Confidence:** medium
- **Recommendation:** monitor; promote if the environments/model are released and a second group trains on them or measures the sim-to-real gap independently.

### C-20261204-03 · Learning-rate transfer for GRPO post-training under CompleteP (width and depth)

- **Class:** B
- **Date discovered:** 2026-12-04
- **Date published:** 2026-12-01
- **Source:** https://arxiv.org/abs/2612.02728
- **Organization/researchers:** Yihe Dong, Gage DeZoort, Mufan Li (affiliations not listed on the abstract page)
- **Category:** RL/post-training
- **What changed:** Shows the GRPO objective is compatible with the CompleteP parameterization (feature-learning scaling across width and depth) and tests whether learning rates tuned on a small model transfer to wider/deeper ones during RLVR.
- **Technical summary:** On verifiable-reward tasks with models up to 3.6B parameters, CompleteP transfers learning rates more reliably than standard parameterization, with a broader shared range of good learning rates across widths (authors' runs; abstract gives no numbers).
- **Why it might matter:** 07.3 teaches µP transfer for pretraining across width only and notes depth/duration are only empirically validated; RL post-training is usually tuned at full size. A transfer result for the RL objective, including depth, would change how a 12.x/14.x learning-rate sweep is designed (tune small, then confirm at one size).
- **Evidence of adoption:** single paper; small scale (<=3.6B); requires training under CompleteP from the start (most open checkpoints are SP), which limits practical use; no code linked.
- **Major organizations using it:** none documented.
- **Open-source implementation:** none located
- **Paper:** https://arxiv.org/abs/2612.02728
- **Code:** none located
- **Relationship to existing course material:** lessons/module-07/lesson-03.md (µP hyperparameter transfer, width ladder); lessons/module-11/lesson-03.md (transfer checks along a ladder); lessons/module-12/ (GRPO).
- **Potential course lesson:** an extension note in 07.3: transfer beyond pretraining (RL objective) and across depth, with the caveat that the base model must use the parameterization.
- **Confidence:** low
- **Recommendation:** monitor; promote if numbers hold up in the full paper and a second group or an RL stack (verl/TRL) supports µP/CompleteP-aware LR scaling for post-training.
