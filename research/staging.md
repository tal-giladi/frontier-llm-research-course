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
