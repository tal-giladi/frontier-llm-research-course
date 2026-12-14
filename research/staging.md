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
