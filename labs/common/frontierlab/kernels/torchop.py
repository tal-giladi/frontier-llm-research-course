"""The course cross-entropy kernel as a PyTorch custom op that ``torch.compile`` can trace (21.4).

``torch.library.triton_op`` (PyTorch 2.6+) registers a Python function that launches Triton kernels
as an operator ``frontierlab::course_ce``. Inside it, every kernel launch goes through
``torch.library.wrap_triton(kernel)[grid](...)``; that is what lets ``torch.compile`` see the kernel
and its arguments instead of an opaque Python call (a plain ``kernel[grid](...)`` inside the op is not
traceable). ``register_autograd`` attaches the backward. Tutorial: "Using User-Defined Triton Kernels
with torch.compile" (docs.pytorch.org, recipes).

Two design choices that matter for a custom op:

* The op must declare every tensor it mutates (``mutates_args``). Liger overwrites the logits with
  the gradient; doing that inside an op would mean declaring the input as mutated and surprising the
  caller. Here the op copies the logits into a fresh buffer, the kernel overwrites the buffer, and the
  op returns ``(loss, grad)`` and mutates nothing: one extra (N, V) buffer, no surprises.
* Under ``torch.compile`` only some ``triton.autotune`` features are supported (configs, keys,
  restore_value, reset_to_zero, per the tutorial); this kernel uses no autotuning.

Eager calls run the kernel the normal way (compiled on a GPU, interpreted on a CPU).
"""

from __future__ import annotations

from frontierlab.kernels import _env  # noqa: F401

import torch
from torch.library import triton_op, wrap_triton

from frontierlab.kernels.cross_entropy import block_size, ce_kernel


@triton_op("frontierlab::course_ce", mutates_args={})
def course_ce(logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean cross-entropy of (N, V) logits; returns (loss as a 0-d fp32 tensor, dLoss/dlogits)."""
    grad = logits.contiguous().clone()
    n, v = grad.shape
    per_row = torch.zeros(n, dtype=torch.float32, device=logits.device)
    # The count stays a 1-element tensor on the device and the kernel loads it (COUNT_PTR=True).
    # ``.item()`` here would force a device-to-host sync in eager and break tracing under compile.
    n_valid = torch.clamp((target != ignore_index).sum(), min=1).to(torch.float32).reshape(1)
    wrap_triton(ce_kernel)[(n,)](grad, grad.stride(0), target, per_row, v, n_valid, ignore_index,
                                 MEAN=True, HAS_GRAD=True, BLOCK=block_size(v), COUNT_PTR=True)
    return per_row.sum(), grad


def _setup_context(ctx, inputs, output):
    _, grad = output
    ctx.save_for_backward(grad)


def _backward(ctx, grad_loss, grad_grad):
    (grad,) = ctx.saved_tensors
    return grad * grad_loss.to(grad.dtype), None, None


course_ce.register_autograd(_backward, setup_context=_setup_context)


def cross_entropy_op(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Mean cross-entropy through the registered op (differentiable, composes with torch.compile)."""
    loss, _ = torch.ops.frontierlab.course_ce(logits, target, ignore_index)
    return loss
