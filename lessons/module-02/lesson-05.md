---
id: "02.5"
module: 2
minutes: 40
practice_minutes: 60
prerequisites: ["02.1", "02.2", "02.4"]
objectives:
  - Explain what FlashAttention-2 changes over FlashAttention (loop order, deferred normalisation, logsumexp, sequence-length parallelism, split-Q warps) and implement its forward loop exactly.
  - Explain what FlashAttention-3 adds on Hopper (warp specialisation, ping-pong scheduling, intra-warpgroup overlap, FP8 with block scaling and a random Hadamard rotation) and what FlashAttention-4 changes on Blackwell (software exponentials, conditional rescaling, tensor memory and the 2-CTA backward).
  - Compute, for a named GPU, the HBM bytes of each variant, the ratio of exponential time to matmul time, and a published throughput as a percentage of the dense peak, and say which FLOP-counting convention it uses.
  - Choose an attention kernel for A100, H100, B200 and consumer GPUs from what PyTorch 2.14/2.15, vLLM, TorchTitan and Megatron actually run, and validate a claimed attention speed-up with the method of lesson 02.4.
volatility: implementation
sources:
  - title: "Dao — FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (arXiv 2307.08691v1, 17 Jul 2023)"
    url: https://arxiv.org/abs/2307.08691
  - title: "Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao — FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (arXiv 2407.08608v2, 12 Jul 2024)"
    url: https://arxiv.org/abs/2407.08608
  - title: "Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao — FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (arXiv 2603.05451v1, 5 Mar 2026)"
    url: https://arxiv.org/abs/2603.05451
  - title: "Dao-AILab/flash-attention repository (README, hopper/, flash_attn/cute/; main at commit dceb374, 2026-11-11)"
    url: https://github.com/Dao-AILab/flash-attention
  - title: "PyPI — flash-attn 2.8.3.post2 (2026-10-14) and flash-attn-4 4.0.0b39 (2026-11-11, pre-release)"
    url: https://pypi.org/project/flash-attn-4/
  - title: "PyTorch v2.15.0 source — SDPA backend selection (sdp_utils.cpp) and torch/nn/attention (FA3/FA4 registry, FlexAttention BACKEND)"
    url: https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp
  - title: "vLLM v0.33.0 source — vllm/v1/attention/backends/fa_utils.py and vllm/platforms/cuda.py"
    url: https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/backends/fa_utils.py
  - title: "TorchTitan v0.4.0 source — torchtitan/tools/utils.py (get_cuda_flash_attention_impl)"
    url: https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/tools/utils.py
  - title: "Megatron-LM core_v0.20.0 — megatron/core/transformer/transformer_config.py (attention_backend, flash_attention_version)"
    url: https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.0/megatron/core/transformer/transformer_config.py
  - title: "NVIDIA H100 specifications (dense = half the 'with sparsity' figures; FP8 3,958 TFLOPS with sparsity)"
    url: https://www.nvidia.com/en-us/data-center/h100/
  - title: "NVIDIA DGX B200 specifications (8 GPUs, 64 TB/s HBM3e, FP8 72 PFLOPS with sparsity)"
    url: https://www.nvidia.com/en-us/data-center/dgx-b200/
  - title: "vLLM v0.34.0 source (2026-11-16) — fa_utils.py and platforms/cuda.py, re-checked 2026-11-30"
    url: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/fa_utils.py
last_verified: "2026-11-30"
---

# 02.5 · FlashAttention-2, 3 and 4

The original FlashAttention made attention exact and memory-linear by never writing the score matrix to HBM; you built its tiling and online softmax in the parent course (lesson 08.4). Its three successors keep that algorithm and change what limits it: FlashAttention-2 fixes how work is split across thread blocks and warps on an A100, FlashAttention-3 uses Hopper's asynchronous tensor cores and FP8, and FlashAttention-4 is rebuilt for Blackwell, where the tensor cores outran the exponential unit. This lesson explains each change with its arithmetic, says which kernel actually runs on which GPU in the current stacks, and shows how to check an attention speed claim. The lab rebuilds the algorithmic ideas on a CPU and benchmarks PyTorch's attention backends on a GPU.

## Why this matters at a frontier lab

Attention is the one large operation of a transformer step whose cost grows with the square of the sequence length, so at 8K–128K tokens its kernel decides a large share of the step time. Every Stage B comparison in this course (MLA against GQA, sparse against dense attention, sliding windows) is a comparison against "dense FlashAttention", and the answer changes with which FlashAttention: the same layer can be tensor-core-bound on one GPU and exponential-bound on the next. Labs therefore need three skills: knowing which kernel their framework picked on their GPU (often not the one they think), knowing what limits that kernel on that GPU (tensor cores, the exponential unit, shared memory or HBM), and reading a paper or vendor speed-up for what it measured. Getting the first wrong costs throughput silently; getting the third wrong ends up in a budget.

## The idea

### What FlashAttention left on the table

FlashAttention (Dao et al., 2022) splits Q, K and V into blocks that fit in on-chip SRAM, keeps a running max $m$ and running sum $\ell$ per query row, and rescales the partial output whenever the max grows, so the $N \times N$ score matrix never reaches HBM (parent course lessons 05.2 and 08.4). It is exact and its memory is linear in $N$. But it reached only 25–40% of the A100's peak FLOP/s (FlashAttention-2 paper, abstract), far below a GEMM. The FlashAttention-2 paper names the cause: suboptimal work partitioning between thread blocks and warps, causing low occupancy or unnecessary shared-memory reads and writes. Each later version answers the same question — what limits the kernel on this GPU? — for a new GPU.

### FlashAttention-2: fewer non-matmul FLOPs, more parallelism, no split-K (A100, 2023)

1. **Fewer non-matmul FLOPs.** An A100 does 312 TFLOP/s of FP16/BF16 matmul but only 19.5 TFLOP/s of non-matmul FP32, so "each non-matmul FLOP is 16× more expensive than a matmul FLOP" (section 3.1). Two tweaks: keep the output **un-normalised** while looping and divide by $\ell$ once at the end (deferred normalisation), and save only the **logsumexp** $L = m + \log \ell$ per row for the backward pass instead of both $m$ and $\ell$.
2. **Swap the loops and parallelise over the sequence.** FlashAttention's outer loop ran over K/V blocks, so every outer step re-read and re-wrote the whole output. FlashAttention-2's outer loop runs over **query blocks**; each query block is independent, so it becomes its own thread block, and the kernel parallelises over batch × heads × query blocks. This matters when batch × heads is small (long sequences): an A100 has 108 SMs, and the scheduling is efficient when the number of thread blocks is large, "say ≥ 80" (section 3.2). The paper credits the loop swap and sequence parallelism to Phil Tillet's Triton implementation.
3. **Split Q across warps, not K.** Inside a thread block, FlashAttention gave each of 4 warps a slice of K and V ("split-K"), so the warps had to write partial results to shared memory, synchronise and add them up. FlashAttention-2 gives each warp a slice of Q; each warp then owns its output rows and needs no inter-warp reduction (section 3.3).
4. **Causal masking skips work.** Blocks entirely above the diagonal are never computed, and only blocks that cross the diagonal apply the mask (section 3.1).

In the backward pass FlashAttention-2 parallelises over **K/V column blocks**: each thread block owns $dK_j$ and $dV_j$, recomputes $S$ and $P$ from the saved $L$, and adds its contribution to the shared $dQ$ with **atomic adds** (section 3.2). The backward does five matmuls to the forward's two, hence the papers' convention that backward = 2.5 × forward FLOPs.

### FlashAttention-3: asynchrony and FP8 (Hopper, 2024)

Run unchanged on an H100, FlashAttention-2 reached up to 335 TFLOP/s (FlashAttention-2 paper, section 4.1), 34% of the H100 SXM's 989 dense BF16 TFLOP/s; the FlashAttention-3 abstract puts it at 35%. Hopper's tensor cores are driven by asynchronous instructions (WGMMA for the matmul, TMA for copies between HBM and shared memory), and a kernel written in the synchronous style leaves them idle. FlashAttention-3 (sections 3.1–3.3) adds:

- **Warp specialisation.** Producer warps only issue TMA loads; consumer warpgroups only compute. `setmaxnreg` moves registers from producers to consumers, which need them for large tiles.
- **Ping-pong scheduling between two warpgroups.** Exponentials run on a separate unit, the multi-function unit (MUFU). An H100 SXM has 989 TFLOP/s of FP16 matmul but only 3.9 TFLOP/s of special functions such as exp; at head dimension 128 there are 512× more matmul FLOPs than exponentials, but the exponential is 256× slower, "so exponential can take 50% of the cycle compared to matmul" (section 3.1). With barriers, warpgroup 1's softmax runs while warpgroup 2's GEMMs run, then the roles swap. The paper reports 570 → 620–640 TFLOP/s for the FP16 forward at head dimension 128 from this.
- **Intra-warpgroup overlap.** Within one warpgroup, the softmax of iteration $j$ overlaps the $QK^\top$ GEMM of iteration $j+1$ (a two-stage pipeline), at the cost of registers for an extra score tile. Ablation (Table 2; batch 4, sequence 8,448, 16 heads, $d = 128$, non-causal FP16): 661 TFLOP/s with both techniques, 582 without the GEMM–softmax pipelining, 570 without warp specialisation.
- **FP8.** FP8 WGMMA doubles the tensor-core rate but needs a "k-major" operand layout, so V is transposed inside the kernel and the FP32 accumulator of the first GEMM is permuted into the FP8 operand layout of the second. For accuracy it uses **block quantisation** (one scale per block of Q, K or V instead of one per tensor) and **incoherent processing**: multiply Q and K by a random orthogonal $M$ (random ±1 signs times a Hadamard matrix, $O(d \log d)$, fusable with RoPE). Since $MM^\top = I$, $(QM)(KM)^\top = QK^\top$, but each entry of $QM$ is a random mix of entries of $Q$, so outliers are spread out before rounding (section 3.3).

### FlashAttention-4: when the exponential becomes the bottleneck (Blackwell, 2026)

The FlashAttention-4 paper calls Blackwell's change **asymmetric hardware scaling**: B200 tensor cores do 8,192 BF16 ops per clock per SM, twice Hopper's 4,096 (2.25 PFLOP/s ÷ 1,850 MHz ÷ 148 SMs), while the MUFU still does 16 exponentials per clock per SM and shared memory still reads 128 bytes per clock per SM (section 2). Its forward roofline per tile, in cycles, with $M$ query rows, $N$ key rows and head dimension $d$:

$$T_{\text{MMA}} = \frac{4MNd}{8192}, \qquad T_{\text{smem}} = \frac{3MNd}{8192}, \qquad T_{\text{exp}} = \frac{MN}{16}$$

At $M = N = d = 128$: MMA 1,024, shared memory 768, exponential 1,024 cycles (Table 1). The exponential now costs as much as the matmuls. The answers (section 3):

- **Software exponentials on the FMA units.** Compute $2^x$ by Cody–Waite range reduction ($x = \lfloor x \rfloor + f$; the integer part goes into the exponent bits) and a polynomial for $2^f$ evaluated with FMAs by Horner's rule, in parallel with the MUFU. Only 10–25% of each softmax row is emulated, because the polynomial costs registers. Accuracy (Table 2): the degree-3 polynomial's FP32 max relative error is $8.77 \times 10^{-5}$ against $1.41 \times 10^{-7}$ for the hardware, but after rounding to BF16 it matches the hardware to within 1 BF16 ULP on 99% of inputs.
- **Conditional softmax rescaling.** Rescale the accumulator only when a row's max grew by more than $\tau = \log_2 256 = 8$; otherwise keep the old max. Values then reach at most $2^8 = 256$, which FP32 holds easily, and the final division by the matching $\ell$ gives the right output.
- **New pipeline.** Two softmax warpgroups ping-pong over two 128-row Q tiles, a separate correction warpgroup does the (now rare) rescaling off the critical path, and the asynchronous MMAs write into **tensor memory** (TMEM, 256 KB per SM) instead of registers.
- **Backward.** The backward is limited by shared memory, not MMA: 3,328 shared-memory cycles against 2,560 MMA cycles at $M = N = d = 128$, about 30% over (Table 3). The **2-CTA MMA mode** pairs two thread blocks on one 256-row tile, which cuts shared-memory traffic to 2,688 cycles and halves the global atomic adds for $dQ$. A deterministic mode serialises the $dQ$ reductions in a fixed order and runs at up to 75% of the speed of the non-deterministic 1-CTA backward (section 5.2).
- **CuTe DSL.** The kernels are written in Python (CuTe DSL) instead of C++ templates; Table 4 reports 2.5 s forward and 1.4 s backward compile time against 55 s and 45 s for FlashAttention-3.

### Which kernel runs where (checked 2026-11-11)

| What you call | A100 (SM 8.0) | H100 (SM 9.0) | B200 (SM 10.0) | Consumer and free GPUs |
|---|---|---|---|---|
| PyTorch `F.scaled_dot_product_attention`, default (2.14.1 and 2.15.0 PyPI wheels: CUDA 13, cuDNN 9.24 / 9.26) | built-in flash = FlashAttention-2 | **cuDNN attention** first, then flash | **cuDNN attention** first, then flash | flash (FA-2) on SM 8.6–12.1; T4 (SM 7.5): memory-efficient |
| PyTorch after `torch.nn.attention.activate_flash_attention_impl("FA3")` or `("FA4")` (prototype) | — | FA-3 or FA-4 | FA-4 | — (PyTorch's FA-4 hook accepts only SM 9.x and 10.x) |
| `flash-attn` 2.8.3.post2 (FA-2) | yes | yes | — | RTX 30/40 yes; Turing only via a separate repo |
| FA-3 (`hopper/` in the repo, built from source, beta) | — | FP16/BF16 forward and backward, FP8 forward | does not run (FA-4 paper, footnote 1) | — |
| `flash-attn-4` 4.0.0b39 (pre-release) | forward only | forward and backward | forward and backward | SM 12.x forward and backward |
| vLLM 0.33.0, standard attention | FLASH_ATTN → FA-2 | FLASH_ATTN first → FA-3 | FlashInfer first, then FLASH_ATTN → FA-4 | RTX 30/40/50: FLASH_ATTN → FA-2 |
| TorchTitan 0.4.0, `varlen` (the Llama 3 default) | no FA-3/FA-4 activated | FA-3 | FA-4 | requests FA-4 on SM 12.x |

Where each row comes from. PyTorch's priority order (`sdp_utils.cpp` at v2.15.0, the same logic in v2.14.1) is flash → memory-efficient → math → cuDNN, except that on compute capability 9.x or 10.x with a runtime cuDNN newer than 9.15 cuDNN moves to the front; `TORCH_CUDNN_SDPA_DEPRIORITIZED=1` turns that off. The built-in flash backend reports FlashAttention version "2.5.7" (`torch.nn.attention._get_flash_version`). FlexAttention has an experimental `kernel_options={"BACKEND": "FLASH"}` that runs a CuTe DSL FlashAttention kernel. vLLM picks the FlashAttention generation in `fa_utils.get_flash_attn_version` and the backend order in `platforms/cuda.py`. TorchTitan's `get_cuda_flash_attention_impl` keeps Hopper on FA-3 because, its comment says, FA-4 hangs under `torch.compile` there. Megatron-core 0.20.0 defaults to `attention_backend=auto`, which lets Transformer Engine choose between FlashAttention, its cuDNN "fused" attention and an unfused path, and offers `flash_attention_version` (2, 3 or 4) to pin a generation. FA-4's forward in the main branch accepts FP8 inputs, but its backward raises "FA4 CuTe FP8 backward is not supported yet (forward-only)" (`flash_attn/cute/interface.py`, commit dceb374).

### Choosing

- **A100:** FlashAttention-2, which is what PyTorch already runs. FA-3 is Hopper-only and FA-4 has no A100 backward.
- **H100 training:** benchmark the PyTorch default (cuDNN) against FA-3 at your shapes. FA-3 is what TorchTitan and vLLM pick; cuDNN is what you get without doing anything.
- **B200 training:** cuDNN (the default) against FA-4. The FA-4 paper itself notes that newer cuDNN versions incorporated many of its techniques, "yielding similar performance to FA4" (Figure 4 caption).
- **Consumer GPUs:** FA-2 through PyTorch. On SM 8.6–8.9 and 12.0–12.1, PyTorch's flash backend refuses training with head dimension in (192, 224] (`sdp_utils.cpp`).
- **FP8 attention:** forward-only in both FA-3 and FA-4, so today it is an inference and prefill option. DeepSeek-V3's FP8 training recipe keeps attention operators in BF16 or FP32 ([lesson 08.2](../module-08/lesson-02.md)), and the FA-3 paper lists the effect of low-precision attention on large-scale training as future work.

Whatever you pick, confirm it in a profile: the kernel names say which backend ran.

> [!NOTE]
> **Re-checked 2026-11-30.** vLLM v0.34.0 (2026-11-16) keeps the same choices as v0.33.0 in the table: `get_flash_attn_version` gives FA-3 on SM 9.x, FA-4 on SM 10.x and FA-2 elsewhere, and `_get_backend_priorities` still puts FlashInfer first for causal attention on SM 10.x and FLASH_ATTN first otherwise. `flash-attn-4` is now at 4.0.0b41 (2026-11-25, still a pre-release); its main branch still rejects an FP8 backward and accepts the backward only on SM 9.x–12.x. PyTorch 2.15.0 and TorchTitan 0.4.0 are still the latest releases; Megatron-core has a patch release, 0.20.1 (2026-11-19). The lab keeps its pins (`flash-attn-4==4.0.0b39`).

## Worked example

### Exponentials against matmuls, by hand

Each score costs $4d$ matmul FLOPs ($2d$ for $QK^\top$, $2d$ for $PV$) and one exponential. The time ratio is

$$\frac{t_{\exp}}{t_{\text{MMA}}} = \frac{P_{\text{MMA}}}{4d \cdot P_{\exp}}$$

- **H100 SXM**, $d = 128$: $P_{\exp} = 16 \cdot 132 \cdot 1.83 \times 10^{9} = 3.9 \times 10^{12}$ per second. Ratio $= 989 / (512 \cdot 3.9) = 0.50$, the FA-3 paper's "50%". Ping-pong can hide it behind the GEMMs.
- **B200**, $d = 128$: $P_{\exp} = 16 \cdot 148 \cdot 1.85 \times 10^{9} = 4.4 \times 10^{12}$ per second. Ratio $= 2250 / (512 \cdot 4.4) = 1.00$, FA-4's Table 1. At $d = 64$ it is 2.0: the exponential unit, not the tensor cores, sets the speed. Overlap cannot fix that; only more exponential throughput (emulation on the FMA units) or fewer non-matmul operations can.
- **A100:** the FA-2 paper frames the same problem as 312 against 19.5 TFLOP/s, a factor of 16 per non-matmul FLOP.

### Conditional rescaling on four numbers

One query row, base-2 scores, values $v = (1, 2, 3, 4)$, two key blocks: block 1 scores $(1, 3)$, block 2 scores $(4, 2)$.

- After block 1: $m = 3$, $\ell = 2^{-2} + 2^{0} = 1.25$, $\tilde o = 0.25 \cdot 1 + 1 \cdot 2 = 2.25$.
- **FlashAttention-2** at block 2: the max grows to 4, $\alpha = 2^{3-4} = 0.5$. $\ell = 0.5 \cdot 1.25 + 2^0 + 2^{-2} = 1.875$; $\tilde o = 0.5 \cdot 2.25 + 1 \cdot 3 + 0.25 \cdot 4 = 5.125$. Output $5.125 / 1.875 = 2.7333$.
- **FlashAttention-4**, $\tau = 8$: the max grew by $1 \le 8$, so keep $m = 3$ and skip the multiply. $p = (2^{1}, 2^{-1}) = (2, 0.5)$; $\ell = 1.25 + 2.5 = 3.75$; $\tilde o = 2.25 + 2 \cdot 3 + 0.5 \cdot 4 = 10.25$. Output $10.25 / 3.75 = 2.7333$.

Same answer, one vector multiply saved. The un-normalised numbers can now be up to $2^8$ times larger, which is why the threshold is bounded.

### HBM bytes per head (lab part 2: one head, $d = 128$, BF16, 128 × 128 blocks)

| $N$ | standard (writes $S$ and $P$) | FA-1 (outer loop over K/V) | FA-2 (outer loop over Q) | floor (Q, K, V read once; O, L written once) |
|---|---|---|---|---|
| 4,096 | 138.4 MB | 104.9 MB | 69.2 MB | 4.2 MB |
| 16,384 | 2,164 MB | 1,653 MB | 1,082 MB | 16.8 MB |

Two lessons. With no cache reuse at all, both FlashAttention variants still move $O(N^2 d / B)$ bytes, and FA-2 moves only about two-thirds of FA-1's: the loop swap is not where FA-2's 2× comes from (that is occupancy, warp partitioning and non-matmul FLOPs). And the real kernel sits much nearer the floor, because query blocks of the same head run at the same time and read the same K/V blocks, which the L2 cache serves (INFERENCE from the access pattern; measure it with a profiler's DRAM counters). At $N = 4{,}096$ the forward does $4N^2 d = 8.6$ GFLOP per head, an intensity between 124 (no reuse) and 2,040 (floor) FLOP/B against ridge points of 153 (A100), 295 (H100) and 281 (B200): attention at this length is not HBM-bound, and its limit is inside the chip — tensor cores, MUFU, shared memory.

### Utilisation, and which FLOPs were counted

The FA-2 paper's end-to-end figure, 225 TFLOP/s per A100 for GPT3-2.7B at 8K context (72% MFU), counts FLOPs as $6 \cdot \text{seqlen} \cdot \text{params} + 12 \cdot \text{layers} \cdot \text{hidden} \cdot \text{seqlen}^2$ and states that it does not halve the attention term for the causal mask (section 4.2). With 2.7B parameters, 32 layers, hidden size 2,560 and sequence 8,192, halving that term turns the same step time into 188 TFLOP/s, 60% MFU. Neither is wrong; they answer different questions, and a 72% from one convention compared with a 60% from the other compares nothing. The kernel benchmarks in all three papers use $4 \cdot N^2 \cdot d \cdot H$ for the forward, halved when causal, and 2.5× that for the backward.

## Shapes and cost

| Tensor (one layer, B = 4, H = 16, N = 4,096, d = 128) | Shape | dtype | Where it lives | Bytes |
|---|---|---|---|---|
| Q, K, V, O | (4, 16, 4096, 128) | bf16 | HBM | 67.1 MB each |
| logsumexp L (saved for backward) | (4, 16, 4096) | fp32 | HBM | 1.05 MB |
| score tile S / P | (128, 128) per Q tile | fp32 | registers (FA-2/3), TMEM (FA-4) | 64 KB |
| output accumulator | (128, 128) per Q tile | fp32 | registers (FA-2/3), TMEM (FA-4) | 64 KB |
| standard attention's S and P (what FlashAttention never stores) | (4, 16, 4096, 4096) | bf16 | HBM | 2.15 GB each |
| dQ accumulator (backward) | (4, 16, 4096, 128) | fp32 | HBM, atomic adds | 134 MB |

Cost of this layer, causal: forward $4 \cdot 4 \cdot 16 \cdot 4096^2 \cdot 128 / 2 = 0.275$ TFLOP, backward 0.687 TFLOP, and $4 \cdot 16 \cdot 4096^2 / 2 = 537$ million exponentials in the forward. At the FA-3 paper's 740 TFLOP/s the forward would take 0.37 ms on an H100; at FA-4's 1,613 TFLOP/s, 0.17 ms on a B200 (PROJECTED from the published peak throughputs; your shapes and mask will give less).

## Build it

The lab's `fa2_forward` is the FlashAttention-2 forward for one head in plain PyTorch, with FlashAttention-4's conditional rescaling as an option:

```python
import torch
from solution import fa2_forward, hbm_bytes, exp_to_mma_ratio   # run inside labs/module-02/lesson-05/

q, k, v = (torch.randn(1024, 64, dtype=torch.float64) for _ in range(3))
o, lse, st = fa2_forward(q, k, v, block_q=128, block_k=128, causal=True)               # FA-2
o4, _, st4 = fa2_forward(q * 3, k, v, block_q=128, block_k=128, causal=True, tau=8.0)  # FA-4 rescaling
print(st["tiles"], st["rescales"], st4["rescales"])     # 36 tiles; FA-4 skips almost every rescale
print(hbm_bytes("fa2", 4096, 128, 128, 128) / 1e6)      # 69.2 MB
print(exp_to_mma_ratio(2.25e15, 16 * 148 * 1.85e9, 128))   # 1.00 on a B200
```

The outer loop runs over query blocks; per row it keeps `m`, `l` and an un-normalised accumulator; scores are scaled by $\log_2 e / \sqrt d$ and exponentiated with `exp2`, as the CUDA kernels do; the division by `l` happens once; causal attention stops the inner loop at the diagonal and masks only the blocks that cross it. It models the algorithm, not the speed: the CPU runs it as Python loops.

For the GPU, `sdpa_backends.py` forces each PyTorch backend with `torch.nn.attention.sdpa_kernel`, checks it against a float32 math reference, profiles the default call so you can read the backend from the kernel names, and times every correct backend with `frontierlab.perf.timing.interleaved` (lesson 02.4). With `--fa4` it calls `activate_flash_attention_impl("FA4")` (needs `pip install flash-attn-4==4.0.0b39`) and restores the built-in kernel afterwards.

## What the evidence says

- **ESTABLISHED.** The FlashAttention-2 algorithm (exact; deferred normalisation, logsumexp, sequence parallelism, split-Q) is PyTorch's built-in flash kernel and the default on A100-class GPUs. Reported on an A100 80GB SXM4 (sequence 512–16K at 16K tokens per batch, hidden 2,048, head dimension 64 or 128): about 2× FlashAttention, up to 230 TFLOP/s (73% of peak), and up to 225 TFLOP/s per GPU end to end for GPT-style training (72% MFU, attention FLOPs not halved) (sections 4.1–4.2; authors' measurements).
- **ESTABLISHED on Hopper.** FlashAttention-3 on an H100 80GB SXM5, same benchmark layout: 1.5–2.0× over FlashAttention-2 in the forward, 1.5–1.75× in the backward, up to 740 TFLOP/s FP16 (75%), FP8 close to 1.2 PFLOP/s (about 61% of the 1,979 TFLOP/s dense FP8 peak; the percentage is this lesson's arithmetic, the paper gives none) (abstract, section 1; authors' measurements).
- **PROMISING, for FP8 attention.** FA-3's RMSE against an FP64 reference on $N(0,1) + N(0,100) \cdot \text{Bernoulli}(0.001)$ inputs (Table 3): FP16 baseline $3.2 \times 10^{-4}$, FA-2 and FA-3 FP16 $1.9 \times 10^{-4}$; FP8 baseline with per-tensor scaling $2.4 \times 10^{-2}$, FA-3 FP8 $9.1 \times 10^{-3}$, without block quantisation $9.3 \times 10^{-3}$, without incoherent processing $2.4 \times 10^{-2}$. So the 2.6× comes almost entirely from the Hadamard rotation. The inputs are synthetic, FP8 is forward-only, and its effect on training is not tested in the paper.
- **PROMISING, recent.** FlashAttention-4 on a B200 in BF16 (sequence 1K–32K at 32K tokens, hidden 2,048, head dimension 64, 128 and (192, 128)): forward 1.1–1.3× over cuDNN 9.13 and 2.1–2.7× over Triton, up to 1,613 TFLOP/s (71%) (abstract, section 5). Read it with lesson 02.4 in mind: the method is 5 warm-up runs, then the mean of 10 (Appendix A.1), with no interval; that appendix names the machine "B100 180GB SXM6 (1000W)" while the text says B200; the paper reports no backward speed-up numbers in its text; it says newer cuDNN versions now perform similarly; and the package is a pre-release (4.0.0b39 on 2026-11-11, weekly betas).
- **PUBLICLY DOCUMENTED (code).** The backend table above, read from each project's source at the stated tag; it will change with the next release of each.
- **Measured here, CPU only.** The lab's correctness, byte, rescale, exponential and FP8-emulation numbers below. No GPU number in this lesson was measured in this build.

## Lab

### Experiment contract

- **Question:** (A, CPU) do the FlashAttention-2 loop, FlashAttention-4's conditional rescaling and a software $2^x$ reproduce naive attention, and how much work do they save; does FP8 with block scales and a Hadamard rotation reduce error as reported? (B, GPU) which SDPA backend does PyTorch pick on this GPU, and is it the fastest correct one at Baseline-0's and at a long-context shape?
- **Hypothesis and status:** (A) exact to float64 rounding (established); conditional rescaling skips most rescales once the running max settles (reported); the rotation, not block scaling, reduces FP8 error (reported, FA-3 Table 3). (B) on an H100 or B200 the default is cuDNN, and no other backend beats it by the decision rule (to be measured).
- **Baseline:** (A) naive attention in float64, and float64 `exp2` for the polynomial; (B) the PyTorch default call.
- **Changed variable:** (A) the algorithm variant; (B) the backend. **Controlled:** inputs (fixed seeds, the same tensors for every arm), shapes, dtype, causal mask, device, torch version.
- **Comparison axis:** equal work (same attention, same shapes).
- **Budget:** free CPU, about 2 seconds of compute for `fa_lab.py`; main path 1× H100 SXM or B200, about 10 GPU-minutes.
- **Metrics and decision rule:** (A) max absolute difference from the reference; rescale counts; RMSE. (B) correctness first: a backend counts only if its output and gradients are within $2 \times 10^{-2}$ of the float32 math reference (bf16 inputs); then the forward+backward median over 20 interleaved rounds and the paired speed-up over the default with a 95% bootstrap interval. Rule, stated before running: switch away from the default only if the interval's lower end is above 1.05; otherwise keep the default.
- **Correctness checks:** `pytest labs/module-02/lesson-05` passes; part 2 of `sdpa_backends.py` before any timing.
- **Fallback evidence:** the published numbers in "What the evidence says", labelled as authors' measurements.
- **Limits:** CPU results say nothing about kernel speed; part 6 emulates rounding, not the FA-3 kernel; one GPU and one shape per run.

**Folder:** [`labs/module-02/lesson-05/`](../../labs/module-02/) · **Time:** about 60 minutes · **Pass check:** `pytest labs/module-02/lesson-05` passes, and your notes state, for one GPU you name, which backend PyTorch picks and why.

| Variant | Hardware | What you run |
|---|---|---|
| Main path | 1× H100 SXM or B200, about 10 GPU-minutes | `sdpa_backends.py --device cuda --dtype bf16 --batch 4 --heads 16 --seq 4096 --head-dim 128 --hw H100-SXM --rounds 20 --fa4` (`--hw B200` on a B200), then again with `--batch 8 --heads 12 --seq 1024 --head-dim 64` (Baseline-0's attention shape, queries only); not run in this build, part of the Module 2 pilot |
| Free GPU (Colab/Kaggle T4) | T4 (SM 7.5) | `sdpa_backends.py --device cuda --dtype fp16 --batch 4 --heads 12 --seq 1024 --head-dim 64 --hw T4`; flash is refused (it needs SM 8.0 to 12.1) and the default falls through to memory-efficient; no FA-3 or FA-4 |
| Free CPU | laptop; `fa_lab.py` measured at 1.3 s on a 16-thread laptop (2026-11-11) | `fa_lab.py` as written; `sdpa_backends.py` with no arguments only checks the harness |

1. **The FA-2 loop (TODO 1).** Implement `fa2_forward` in `lab.py`: outer loop over query blocks, running max and sum, un-normalised accumulator, one division at the end, logsumexp, causal block skipping. Then add `tau`. The tests compare against naive attention to $10^{-12}$ in float64 and check that causal attention computes 10 of 16 tiles at $N = 256$ with 64 × 64 blocks.
2. **Counts (TODOs 2–4).** `hbm_bytes`, `attention_flops`, `exp_count`, `exp_to_mma_ratio`, `utilisation`.
3. **Software 2^x (TODO 5).** Fit the polynomial and implement `exp2_poly` (clamp, floor, fraction, Horner in float32, `np.ldexp`).
4. **FP8 (TODO 6).** `quantize_fp8` with per-tensor or per-block scales through `torch.float8_e4m3fn`, and `random_hadamard`.
5. **Run.**

   ```bash
   python labs/module-02/lesson-05/fa_lab.py
   ```

6. **Predict before the GPU run.** Write down which backend you expect PyTorch to pick on your GPU (from "Which kernel runs where") and the TFLOP/s you would see at 50–70% of its dense peak.
7. **Main path.** Run `sdpa_backends.py` as in the table. Read part 2 (correctness) first, then part 3 (the default call's kernel names), then apply the decision rule to part 4. Report which backend ran, its utilisation, and whether any other backend beat it by the rule.

Measured in this build (free CPU, Windows 11, 16 threads, torch 2.14.1+cpu, NumPy 2.5.3, reference solution; 1.3 s in total):

- Part 1: FA-2 loop against naive attention, $N = 1{,}024$, $d = 64$: max |O diff| $2.8 \times 10^{-16}$ (non-causal) and $7.8 \times 10^{-16}$ (causal); 64 tiles non-causal, 36 causal.
- Part 3 (causal, $N = 1{,}024$, queries scaled by 3 to spread the scores): FA-2 rescaled 3,584 of 3,584 row updates; rescaling only when the max grew, 956 (26.7%); $\tau = 8$, 6 (0.2%); all three exact to $5.3 \times 10^{-15}$.
- Part 5: least-squares polynomials, FP32 max relative error $1.65 \times 10^{-4}$ (degree 3), $6.2 \times 10^{-6}$ (4), $2.5 \times 10^{-7}$ (5); after BF16 rounding the degree-3 result equals float32 `exp2`'s on 99.1% of inputs and is within 1 ULP on all of them. (The paper's minimax degree-3 polynomial reaches $8.8 \times 10^{-5}$.)
- Part 6 (4 heads, $N = 1{,}024$, $d = 128$, the FA-3 outlier distribution; Q, K, V rounded to e4m3, everything else in float64): RMSE per-tensor $1.16 \times 10^{-2}$, block $1.11 \times 10^{-2}$, per-tensor + Hadamard $6.95 \times 10^{-3}$, block + Hadamard $7.41 \times 10^{-3}$: 1.56× from the rotation and almost nothing from block scaling, the paper's pattern at a smaller ratio. Rounding P to e4m3 as well raises every arm to about $2 \times 10^{-2}$ in this emulation; the kernel's handling of P is not reproduced here, so do not read the absolute values as the kernel's.

<details>
<summary>Hint for TODO 1</summary>

Per key block: `s = (qi @ kj.T) * log2(e) / sqrt(d)`; mask with `-inf` where column > row if the block crosses the diagonal; `m_new = max(m, rowmax(s))`; `alpha = exp2(m - m_new)` (use 0 for a row's first block, where `m` is `-inf`); `p = exp2(s - m_new)`; `l = alpha * l + p.sum(1)`; `acc = alpha * acc + p @ vj`. With `tau`, only rows whose max grew by more than `tau` take `m_new`; the others keep `m`. After the loop: `o = acc / l` and `lse = (m + log2(l)) * ln(2)`.

</details>

<details>
<summary>Hint for TODO 5</summary>

Fit $2^f - 1$ with the basis $f, f^2, \dots, f^n$ by least squares weighted by $1/2^f$ (relative error), then put 1.0 in front. In `exp2_poly` keep every intermediate in `np.float32`: the point is to see FP32 error.

</details>

<details>
<summary>Reference solution</summary>

`labs/module-02/lesson-05/solution.py`. Check it with `LAB_TARGET=solution pytest labs/module-02/lesson-05`.

</details>

## Common mistakes

- **Assuming `F.scaled_dot_product_attention` runs FlashAttention.** On H100 and B200 with a current PyPI wheel it runs cuDNN attention by default; on a T4 it runs the memory-efficient kernel. Look at the kernel names in a profile.
- **Installing `flash-attn` and expecting FA-3 or FA-4.** `flash-attn` is FlashAttention-2. FA-3 is built from `hopper/` (the `flash-attn-3` name on PyPI holds only a 0.0.0 placeholder); FA-4 is `flash-attn-4`, a pre-release.
- **Comparing TFLOP/s across FLOP conventions.** Causal halved or not, backward counted as 2.5× or measured, attention included in MFU or not: the same step can be 72% or 60% MFU. State the formula.
- **Taking a kernel speed-up as a step speed-up.** Attention is one part of the step; apply Amdahl (lesson 02.4) at your sequence length. At Baseline-0's $T = 1{,}024$ attention is a small share of the FLOPs.
- **Reading a paper's "×" against the wrong baseline.** FA-3 is compared with FA-2 on an H100, where FA-2 runs at 35%; FA-4 with cuDNN 9.13 and Triton on a B200. Neither says anything about the other GPU or about a newer cuDNN.
- **Using FP8 attention for training because the forward is faster.** Neither FA-3 nor FA-4 ships an FP8 backward, and the accuracy evidence is on synthetic inputs.
- **Treating conditional rescaling as an approximation.** It gives the same output: the stale max is used consistently for the accumulator and the sum, and the final division cancels it. What the threshold bounds is the size of the intermediate values.

## References

- T. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, arXiv 2307.08691v1 (2023), sections 3.1–3.3, 4.1–4.2, Table 1. https://arxiv.org/abs/2307.08691
- J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, T. Dao, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, arXiv 2407.08608v2 (2024), sections 3.1–3.3, 4.2–4.3, Tables 2–3. https://arxiv.org/abs/2407.08608
- T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, T. Dao, *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*, arXiv 2603.05451v1 (2026), sections 2–3 and 5, Tables 1–4, Appendix A.1. https://arxiv.org/abs/2603.05451
- T. Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022). https://arxiv.org/abs/2205.14135
- Dao-AILab/flash-attention: README, `hopper/`, `flash_attn/cute/interface.py` at commit dceb374 (2026-11-11). https://github.com/Dao-AILab/flash-attention ; PyPI [flash-attn](https://pypi.org/project/flash-attn/) 2.8.3.post2 and [flash-attn-4](https://pypi.org/project/flash-attn-4/) 4.0.0b39, checked 2026-11-11.
- PyTorch v2.15.0 (2026-10-28) and v2.14.1 source: [sdp_utils.cpp](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp), [torch/nn/attention](https://github.com/pytorch/pytorch/tree/v2.15.0/torch/nn/attention) (`_registry.py`, `_fa4.py`, `flex_attention.py`).
- vLLM v0.33.0: [fa_utils.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/attention/backends/fa_utils.py), [platforms/cuda.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/platforms/cuda.py). Re-checked at vLLM v0.34.0: [fa_utils.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/fa_utils.py), [platforms/cuda.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/platforms/cuda.py). TorchTitan v0.4.0: [tools/utils.py](https://github.com/pytorch/torchtitan/blob/v0.4.0/torchtitan/tools/utils.py). Megatron-LM core_v0.20.0: [transformer_config.py](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.20.0/megatron/core/transformer/transformer_config.py).
- NVIDIA [H100](https://www.nvidia.com/en-us/data-center/h100/) and [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/) specifications, checked 2026-11-11. Per B200: 2.25 PFLOP/s dense BF16 (half of the DGX's 72 PFLOPS sparse FP8 ÷ 8, halved again for BF16; the FA-4 paper states the same 2.25) and 8 TB/s.
- Lesson [02.4](lesson-04.md) for the benchmarking method; versions in [references/versions.md](../../references/versions.md).

## Next

The module project: [Performance report on Baseline-0](../../projects/module-02-performance-report.md). Module 21 then teaches you to read, change and measure the Triton kernels behind these numbers ([21.1](../module-21/lesson-01.md)), and Module 3 asks how attention should spend KV memory, and Module 5 profiles dense FlashAttention against sparse and linear attention at long context.
