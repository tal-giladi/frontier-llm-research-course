# Residual-stream expansion and learned residual mixing (mHC, Attention Residuals, gated multi-branch residuals, HiRes, SimpleHC)

- **Topic ID:** residual-stream-expansion-hyper-connections
- **Status:** WAIT
- **Next review:** 2027-01-24
- **Course change:** none
- **Candidates:** C-20261110-01, C-20261127-02

## Summary

Replacing the plain residual x + f(x) of 05.4 by a widened residual stream mixed by learned matrices (Hyper-Connections; mHC projects the mixing onto doubly stochastic matrices with Sinkhorn-Knopp), by a learned softmax over earlier layer outputs (Kimi Attention Residuals), or by gated multi-branch residuals (Qwen3.8-Next). Independent groups (HiRes, SimpleHC) compare against mHC and question which ingredient matters.

## Evidence

- https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro — "We incorporate mHC to strengthen conventional residual connections" (company claim on effect).
- https://arxiv.org/abs/2512.24880 — mHC (DeepSeek-AI).
- https://arxiv.org/abs/2603.15031 — Attention Residuals (Kimi Team), pretrained at 48B/1.4T (company paper).
- https://arxiv.org/abs/2608.30320 — Qwen3.8-Next report, 4-branch gated residual (company report).
- https://arxiv.org/abs/2610.41711 — HiRes (independent; authors' numbers, no code).
- https://arxiv.org/abs/2611.05984 — SimpleHC (independent; read/write gating or unconstrained mixing alone match mHC; code promised, not released).
- https://arxiv.org/abs/2611.34529 — Yandex AliceAI-Foundation-80B-A3B (Apache-2.0 weights https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base): 3:1 KDA:full attention, Block Attention Residuals (blocks of 8 layers), Muon, 17.5T tokens; Block AttnRes on 5-15B models cut loss by ~0.017 and added ~3 MMLU-Pro and 4.9 GSM8K points (company claim; no separate plain-residual table at full scale). Also: a z-loss on MoE output activations fixed a loss spike that router z-loss did not; held-out training-document loss agreed with benchmark rank only 42% vs 87-94% for curated validation sets (company claims; C-20261127-02).
- https://huggingface.co/Qwen/Qwen4-35B-A3B — 4 residual streams of width 2,048 mixed by learned gates, per-stream output gate (company claim, model card; no ablation). Recorded with C-20261206-01 (2026-12-06).

## What would change the decision

ADD a short architecture extension after 05.4 / in Module 12 when (a) the author confirms this area belongs in the course (question in weekly/2026-W46.md), and (b) the mechanism converges: a released reference training implementation (mHC or SimpleHC code) or an independent reproduction of the gain, so the lesson can say which ingredient (widening, mixing, Sinkhorn constraint, gating) actually matters.

## History

- 2026-11-15 — WAIT — adopted in DeepSeek-V4 and explored by Moonshot and Qwen, with two independent comparisons, but three different production variants and an ablation (SimpleHC) that disputes what is essential; no training code; scope question to the author — weekly/2026-W46.md — candidates C-20261110-01
- 2026-11-29 — WAIT — evidence added, date unchanged: Yandex's AliceAI-80B-A3B report is a second lab training with Block Attention Residuals and publishing its own with/without numbers at 5-15B (company claim, no full table); condition (a), the author's scope confirmation, is still open — candidates C-20261127-02 — weekly/2026-W48.md
- 2026-11-30 — WAIT — carried over from the parent course (LLM Research Engineer, repo llm-research-engineer-course) when research upkeep moved to this course; lesson numbers above refer to the parent course; re-judge against this course's lessons at the next review — parent research/deferred/ — candidates as above
- 2026-12-06 — WAIT (evidence added, review date unchanged) — Qwen4-35B-A3B ships a 4-stream gated residual in an open-weight model; no ablation; candidate filed under ngram-count-embeddings-host-memory — weekly/2026-W49.md — candidates none new
- 2026-12-13 — WAIT — re-judged against this course: 06.2 already teaches hyper-connections and mHC, so the parent course's scope question is settled here; the remaining delta (which ingredient matters, gated multi-stream residuals) waits for a released training implementation or an independent ablation — weekly/2026-W50.md
