# Curriculum changelog

How the course evolves. Changes happen at most once a week through the weekly review
([protocol](PROTOCOL-weekly.md)). New material extends existing lessons; it never replaces them.
"No curriculum changes this week" is a normal entry.

## 2026-W51 (2026-12-20, weekly review)

- **New extension lesson 09.6 · Low-communication training across sites: DiLoCo.** Why per-step all-reduce breaks across sites; DiLoCo's outer gradient and Nesterov outer optimizer, and why one SGD step with an outer learning rate of 1 is exactly data parallelism; streaming DiLoCo (fragments, overlap, 4-bit outer gradients) and Decoupled DiLoCo (company claim); the bytes and compute utilisation of each scheme on a 10 Gbit/s link; the evidence from DiLoCo, the scaling-law study's tuned baseline, OpenDiLoCo, INTELLECT-1 and the nanochat downstream caveat. New shared code `labs/common/frontierlab/dist/lowcomm.py` with `labs/common/tests/test_dist_lowcomm.py` (9 tests), lab `labs/module-09/lesson-06/` (CPU, measured 4 min 13 s, with a baseline retune that shrinks the apparent DiLoCo advantage), 4-question quiz, glossary entry. Lessons after 47 are renumbered by one in the sidebar (paths unchanged). [Weekly report](weekly/2026-W51.md)

## 2026-W50 (2026-12-13, weekly review)

- **01.5 · Reproducibility and the experiment record** — dated section "Update (2026-12-13): finding where two runs diverge" in *The idea*: the fingerprint-diff-narrow workflow for locating the first operation where two supposedly bit-identical runs diverge (Megatron-LM `mcore-determinism-debug` skill, NVIDIA Megatron-Core post), why whole-tensor XOR hashes miss permutations, why summation order matters only when a partial sum rounds (CertiSum, Certunda; worked in float32), and the reported determinism costs labelled as company/author claims. New lab step 6 (CPU, forward-hook fingerprints, solution in the lesson), two common mistakes, quiz question q5. [Weekly report](weekly/2026-W50.md)

## 2026-12-07 (Tal's request, outside the weekly cycle)

- **New lesson 14.5 · Score centering: removing the pull toward the sampler**, moved from the parent course, where it was an extension of its lesson 16.4 (added there 2026-11-09). Drift and signal, why group centering leaves drift at each prefix, top-k tail model, combination with importance weights, which correction when. Updated for TRL v1.19.0 (tail-ratio fix, processed log-probabilities); the same tail-ratio bug is fixed in our code. New shared code `labs/common/frontierlab/rlscale/score_centering.py` (15 tests), lab `labs/module-14/lesson-05/`, 5-question quiz. 12.3 and 14.3 link to it; the glossary entry is corrected. Lessons after 68 are renumbered by one in the sidebar (paths unchanged).
- **Moved the parent course's two frontier updates here** (its F.1 and F.2). Most of their content was already taught in Modules 12, 14 and 16; only the missing parts were added. **14.1** gains GVPO as design-space reading, with `gvpo_loss` in `labs/common/frontierlab/rlscale/objectives.py` and 3 tests; the anchor is now described as the sampling policy, as in the paper's Algorithm 1. **14.3** gains the MLPerf Training v6.1 post-training benchmark, updated with the published results. One new quiz question and one glossary entry each.

## 2026-W49 (2026-12-06, weekly review)

- **17.6 · Editing weights directly** — dated update in *What the evidence says*: a preregistered re-test (Cochran, arXiv 2612.05890) reproduces the MIT edit's MATH-500 numbers and runs the missing non-thinking baseline: switching thinking off recovers about 82% of the gain with no weight change; the edit keeps a 7.85-point edge in thinking mode at 5.9x the tokens. New quiz question q5 on mode-matched baselines. [Weekly report](weekly/2026-W49.md)

## 2026-12-05 (Tal's request, outside the weekly cycle)

- **New lesson 07.6 · Sharding Muon: who owns which matrix**, moved from the parent course, where it was an extension of its lesson 09.2 (added there 2026-11-29 by its weekly review). Why Newton–Schulz on FSDP row shards is not Muon's update; the gather-and-scatter cost; Shard, Owned and BlockShard; LPT owner assignment and Graham's bound; block-aligned FP8 shards; the EUROPA 1T run's memory arithmetic. New shared code `labs/common/frontierlab/optim/sharding.py` with `labs/common/tests/test_optim_sharding.py` (8 tests), lab `labs/module-07/lesson-06/`, 5-question lesson quiz. Lessons after 37 are renumbered by one in the sidebar (paths unchanged).

## 2026-W49 (2026-11-30, full currency audit requested by Tal, outside the weekly cycle)

Every module was re-checked against primary sources (model cards and configs, tech reports, PyPI,
release notes). Additions are dated "Update (Nov 2026)" notes that extend the lessons; nothing was
removed except wrong facts. Main changes:

- **Fixes:** 05.4 now gives DeepSeek-V4's CSA/HCA values (m = 4, m' = 128, n_win = 128, top-k 512/1,024) from report section 4.2.1 and the configs (it said they were unstated; quiz question replaced); 08.2 torchao does have a prototype 1×128/128×128 FP8 recipe; 12.3 TRL's importance-sampling default is `sequence_mask` (whole sequences), not token truncation; 13.2 TRL has a stable `DistillationTrainer`; 13.3 quotes the 2026-10-29 OpenAI Model Spec; 18.3 SWE-bench Pro is now audited (~30% broken) and ARC-AGI-2 saturated (lesson, quiz, module quiz and the lifecycle registry); 20.1 one preprint now compares QK-norm and QK-Clip; broken LaTeX control characters fixed in 05.1, 05.2, 12.4.
- **New evidence on the module questions:** GLM-5 (MLA vs GQA, DSA by continued pre-training, on-policy cross-stage distillation), MiMo-V2-Flash and Gemma 4 (local/global and sinks), Kimi K3/K3.1 (KDA hybrids, Per-Head Muon, MXFP4 QAT), Nemotron 3 Ultra (NVFP4 at 550B, divergences), Qwen3.5 (hybrid attention, switchable thinking), DeepSeek-V4/V4.1 (effort modes, Engram in V4.1-Flash), Olmo 3 data mixing, compute-data scaling laws, TRL/vLLM/TorchTitan/PyTorch 2.15 changes, OSWorld 2.0, METR time horizons and eval-awareness, GPT-6.2 system card, interpretability follow-ups.
- **References:** `references/frontier-models-2026-10.md` gains 16 open-weight releases from October–November 2026; `references/versions.md` gains a "latest as of 2026-11-30" table (course pins unchanged).
- **Research upkeep** moved here from the parent course (see `research/README.md`).
