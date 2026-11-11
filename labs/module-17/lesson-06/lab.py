"""Lab 17.6 — editing weights directly. Fill in the TODOs; run `pytest labs/module-17/lesson-06`.

``wedit_lab.py`` checks your functions against the course's (``frontierlab.interp.weightedit``), then finds a
"repetition" direction in Qwen3-0.6B, edits two MLP ``down_proj`` matrices with it and tests the edit.

Conventions: ``W`` is a (C, K) matrix that writes into a C-dimensional residual stream (``down_proj.weight``:
C = 1,024 model width, K = 3,072 MLP neurons in Qwen3-0.6B); column j is what neuron j writes. ``u`` is a
direction in the stream, shape (C,), not necessarily of unit length: normalise it first.
"""

from __future__ import annotations

import torch


def ablate_direction(W: torch.Tensor, u: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Return W − α û (ûᵀ W) with û = u / ‖u‖, as a new tensor in W's dtype (compute in float64).
    α = 1 removes every column's component along û (weight orthogonalisation). Must not modify W."""
    raise NotImplementedError("TODO 1: rank-one directional edit")


def ablate_columns(W: torch.Tensor, u: torch.Tensor, cols, alpha: float = 1.0) -> torch.Tensor:
    """The same edit applied to the columns listed in ``cols`` only; all other columns bit-for-bit unchanged.
    Must not modify W."""
    raise NotImplementedError("TODO 2: column-sparse edit")


def writer_scores(W: torch.Tensor, u: torch.Tensor, act_diff: torch.Tensor) -> torch.Tensor:
    """Per neuron j (shape (K,), float64): (ûᵀ W[:, j]) · act_diff[j], where act_diff[j] is the neuron's mean
    activation on repetitive text minus on productive text."""
    raise NotImplementedError("TODO 3: writer scores")


def matched_alpha(W: torch.Tensor, u: torch.Tensor, r: torch.Tensor, cols, alpha: float) -> float:
    """The strength α_r for direction ``r`` on the same columns such that the Frobenius norm of the change
    ‖ΔW‖ equals that of the edit along ``u`` at ``alpha``. Hint: a rank-one change −α û (ûᵀ W_J) has norm
    |α| · ‖ûᵀ W_J‖."""
    raise NotImplementedError("TODO 4: norm-matched control strength")
