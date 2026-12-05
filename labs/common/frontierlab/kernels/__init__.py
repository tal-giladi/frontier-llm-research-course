"""Triton kernels a research engineer reads, tests, changes and measures (Module 21).

Import this package before ``triton``: :mod:`~frontierlab.kernels._env` sets ``TRITON_INTERPRET=1``
when there is no CUDA device, so every kernel here also runs on a laptop CPU through Triton's
interpreter (correctness only; interpreter timings mean nothing).

Modules that need Triton (import them explicitly; they fail with ImportError if it is missing):

* :mod:`~frontierlab.kernels.basics` — vector add, row-wise softmax (21.1).
* :mod:`~frontierlab.kernels.rmsnorm` — fused RMSNorm forward (21.1).
* :mod:`~frontierlab.kernels.cross_entropy` — the course cross-entropy kernel in Liger's shape, its
  autograd wrapper and a chunked fused-linear version (21.2-21.4).
* :mod:`~frontierlab.kernels.torchop` — the kernel registered with ``torch.library.triton_op`` so it
  composes with ``torch.compile`` (21.4).

Modules that do not need Triton:

* :mod:`~frontierlab.kernels.reference` — float64 PyTorch references.
* :mod:`~frontierlab.kernels.cost` — bytes moved, achieved bandwidth, Liger's chunk size, int32
  offset overflow (21.1, 21.2, 21.4).
* :mod:`~frontierlab.kernels.harness` — the correctness harness: cases, per-dtype tolerances,
  a report (21.3).

Install: ``pip install -r labs/module-21/requirements.txt`` (Triton 3.8 on Linux, the community
``triton-windows`` build on Windows). Compiled Triton needs an NVIDIA GPU of compute capability 8.0+
(A100, L4, H100, ...); a T4 is not supported by current Triton.
"""

from frontierlab.kernels._env import DEVICE, HAS_TRITON, INTERPRET

__all__ = ["DEVICE", "HAS_TRITON", "INTERPRET"]
