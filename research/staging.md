# Staging — things worth considering

Temporary document for the current week. The daily run appends class **A** and **B**
candidates here (full records); the weekly review evaluates them, archives this content into
`weekly/YYYY-Www.md`, and resets this file. Nothing here is course material.

## Candidates

### C-20261222-01 · Round-to-nearest BF16 recurrent state stalls hybrid reasoning models at serving time ("Cannot Forget, Cannot Stop")

- **Class:** B
- **Date discovered:** 2026-12-22
- **Date published:** 2026-12-17
- **Source:** https://arxiv.org/abs/2612.29580
- **Organization/researchers:** Yingzhe Qin, Ming Shao (affiliations not shown on the abstract page)
- **Category:** serving
- **What changed:** A measured failure of the serving-side default: storing the recurrent state of hybrid (linear-attention / SSM + attention) reasoning models in BF16 with round-to-nearest makes them hit the token limit more often and lose accuracy on recent math-competition problems.
- **Technical summary:** All ten hybrid reasoning models tested hit the generation limit more often with a BF16 state than with FP32; at budgets up to 32K tokens accuracy drops by up to 9.2 points under vLLM's BF16 default and up to 20 points when BF16 is chosen manually or via deployment recipes (authors' claim). Mechanism: round-to-nearest discards per-step updates smaller than half a BF16 ulp, so Gated DeltaNet's slowest heads lose their decay ("cannot forget") and Nemotron's Mamba-2 layers lose small writes. BF16 with stochastic rounding matches FP32, as does a deterministic FP32-scale format on Gated DeltaNet. The same swallowed-small-update mechanism as the deferred "weight sticking" topic, but in the decode-time state rather than in the weights.
- **Why it might matter:** Changes how a serving or evaluation experiment on a hybrid model must be set up: state precision is a hidden variable that can shift long-reasoning accuracy by several points, so it belongs on the run card, and it is a clean, hand-checkable example of rounding error compounding through a recurrence (fits the from-scratch Gated DeltaNet code and the rounding material already in the course).
- **Evidence of adoption:** none; single paper, days old. The vLLM BF16 default it criticizes is the authors' description, not verified against vLLM docs in this run.
- **Major organizations using it:** none
- **Open-source implementation:** none
- **Paper:** https://arxiv.org/abs/2612.29580
- **Code:** none
- **Relationship to existing course material:** research/deferred/linear-attention-state-quantization.md (recurrent-state precision for serving; this is new evidence that even BF16 is lossy); research/deferred/bf16-stochastic-rounding-rl.md (same round-to-nearest mechanism in RLVR weights); lessons/module-05/lesson-01.md (Gated DeltaNet recurrence); lessons/module-08/lesson-01.md (rounding to nearest vs stochastically); lessons/module-15/lesson-04.md (quantisation for serving)
- **Potential course lesson:** a short exercise in 05.1 or 15.4: run the from-scratch delta-rule recurrence with an FP32 vs BF16-RTN vs BF16-SR state and measure state drift for slow-decay heads
- **Confidence:** medium
- **Recommendation:** monitor; attach as evidence to linear-attention-state-quantization at its next review; strengthen if an independent reproduction or a vLLM/SGLang change of default (FP32 state or stochastic rounding) appears
