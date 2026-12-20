# Training nGPT: hypersphere-normalized Transformers and their token-efficiency claim

- **Topic ID:** ngpt-hypersphere-normalization
- **Status:** WAIT
- **Next review:** 2027-02-14
- **Course change:** none
- **Candidates:** C-20261214-01

## Summary

nGPT keeps every hidden vector and weight row on the unit hypersphere and replaces weight decay and most normalisation layers with learned scaling and an explicit angular learning rate. NVIDIA's v4 paper applies the recipe to 1B-30B hybrid Mamba-2/Transformer MoE models and reports about 2x token efficiency against AdamW.

## Evidence

- https://arxiv.org/abs/2608.01284 — Training nGPT v4 (NVIDIA, 2026-12-09): ~2x token efficiency vs AdamW at 1B-30B (company claim); no code.
- https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 — Dory1.0-4B is built on an nGPT backbone (adoption inside NVIDIA only; see looped-recurrent-depth-lms.md).

## What would change the decision

Code or a Megatron-Core/NeMo integration, or a second group reproducing the gain against a jointly tuned AdamW (or Muon) baseline at equal tokens and unique data; then a dated 07.3 extension framed as 'what would you need to believe a 2x claim'.

## History

- 2026-12-20 — WAIT — single-company paper with no code and no independent reproduction of the 2x figure; home 07.3 (hyperparameter transfer) / 07.5 — weekly/2026-W51.md — candidates C-20261214-01
