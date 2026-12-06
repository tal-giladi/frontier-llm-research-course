# Vendor fused linear-attention kernels (cuDNN: GDN, KDA, Mamba-2, GDN-2, GDP; Blackwell)

- **Topic ID:** cudnn-linear-attention-kernels
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261201-01

## Summary

NVIDIA ships open-source persistent fused forward/backward kernels for gated-delta-rule and Mamba-2 style linear attention in cudnn-frontend (1.33.0, 2026-11-18), documented in an arXiv paper. If the reported speed-ups hold, the kernel used for the linear arm becomes a stated variable in Module 5's linear-vs-dense crossover measurements on Blackwell.

## Evidence

- https://arxiv.org/abs/2611.36424 — design paper; up to 7–8x over FLA Triton on GB200 (company claim).
- https://pypi.org/project/nvidia-cudnn-frontend/ — shipped in 1.33.0; 1.34.0 released 2026-12-04.

## What would change the decision

An independent benchmark, or adoption by FLA, vLLM, SGLang or Megatron as the default linear-attention path; then a dated note in 05.3 that the measured crossover depends on the kernel.

## History

- 2026-12-06 — WAIT — vendor release with vendor-only benchmarks, Blackwell-only, no third-party adoption; the course point (kernel choice is an experimental variable) is already made in 05.3 — weekly/2026-W49.md — candidates C-20261201-01
