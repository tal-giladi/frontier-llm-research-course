# Module 21 labs — Can you read and change a Triton kernel?

Each lesson folder has `lab.py` (yours, with TODOs that raise `NotImplementedError("TODO n: ...")`),
`solution.py` (the reference), `test_lab.py` and one script. Kernel TODOs live inside a `@triton.jit`
function, which cannot raise; there the launcher below it raises until you delete the marked line.
Shared code is in `labs/common/frontierlab/kernels/` (tests: `labs/common/tests/test_kernels.py`).

```bash
pip install -r labs/common/requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e labs/common
pip install -r labs/module-21/requirements.txt          # Triton 3.8 (Linux) / triton-windows 3.8.0.post29
pytest labs/module-21/lesson-01                          # checks your lab.py (fails until the TODOs are done)
LAB_TARGET=solution pytest labs/module-21                # all reference solutions
```

**Without a GPU everything runs through the Triton interpreter.** `import frontierlab.kernels` sets
`TRITON_INTERPRET=1` when no CUDA device is present, before `triton` is imported; keep that import first
in your own scripts, or set the variable in the shell. The interpreter checks correctness; its timings
mean nothing. Compiled Triton needs an NVIDIA GPU of compute capability 8.0+ (A100, L4, H100, B200);
the free Colab/Kaggle T4 is not supported by current Triton, so the free-GPU variant of every lab is the
CPU variant. macOS has no Triton wheel: use Linux, WSL2 or Colab.

| Folder | Lesson | Script | What it does |
|---|---|---|---|
| `lesson-01/` | 21.1 The Triton programming model | `explore.py` | prints each program's offsets and mask from inside a vector-add kernel; softmax and fused RMSNorm vs float64; fused vs unfused RMSNorm bytes |
| `lesson-02/` | 21.2 Reading Liger's cross-entropy | `read_kernel.py` | traces m, d, lse and the in-place gradient on the worked example; the harness on the course kernel; bytes and Liger's chunk size at Baseline-0's shape |
| `lesson-03/` | 21.3 Changing a kernel and proving it | `run_harness.py`, `buggy.py` | the harness on your z-loss kernel at three scales; `--buggy`: the five planted bugs |
| `lesson-04/` | 21.4 Measuring and integrating | `bench_kernels.py` | float64 gate for eager / compiled / course kernel / registered op / Liger; on GPU interleaved timing, paired speed-ups, achieved bandwidth, do_bench for contrast |
| `project/` | Module project | `run_project.py`, `pr_softcap.py` | soft-capping: harness at c = 30 and 5; `--review`: the PR debugging task; `--measure`: the GPU comparison |

## Hardware and time per variant

All main-path commands were **not run in this build**; they are part of the Module 21 pilot. Free CPU
times were measured on 2026-12-05 on a 16-thread Windows 11 laptop (torch 2.14.1+cpu, triton-windows
3.8.0.post29) that had other processes running; importing torch alone took 15 s of most runs.

| Lab | Main path (Ampere+ GPU) | Free CPU (measured) |
|---|---|---|
| 21.1 | any Ampere+ GPU, a few minutes: run the tests with `TRITON_INTERPRET=0` and CUDA tensors | `explore.py` ~19 s; tests ~21 s |
| 21.2 | same | `read_kernel.py` ~19 s; tests ~21 s |
| 21.3 | 1× GPU, ~10 GPU-min: the harness compiled; a large-shape run with BT · V > 2^31; `compute-sanitizer python labs/module-21/lesson-03/run_harness.py --buggy` | tests ~22 s; `run_harness.py` ~28 s; `--buggy` ~51 s |
| 21.4 | 1× H100 SXM or A100, ~15 GPU-min: `bench_kernels.py --device cuda --rows 8192 --vocab 32768 --dtype bf16 --rounds 30 --hw H100-SXM --out runs/l214/result.json`; then `TORCH_LOGS="output_code" ... --only compiled --rounds 3` | `bench_kernels.py` ~25 s (gate only); tests ~22 s |
| project | 1× H100 SXM or A100, ~30 GPU-min: `run_project.py --measure --device cuda --rows 8192 --vocab 32768 --dtype bf16 --rounds 30 --hw H100-SXM --out runs/m21/result.json` (optional `pip install liger-kernel==0.8.6`) | tests ~34 s; `run_project.py` ~30 s; `--review` ~32 s |

Outputs go to `runs/` (gitignored); keep the printed tables with your run cards.
