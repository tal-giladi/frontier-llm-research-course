"""Lesson 23.5 lab: the pieces of DeepSeek-V4.1-Flash's pre-training recipe.

Run: pytest labs/module-23/lesson-05, then python labs/module-23/lesson-05/recipe.py
"""

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)                  # the eight magnitudes of the format


def lr_at(tokens, batch=100.6e6, warm_steps=2000, peak=2.6e-4, floor=2.6e-5, hold=28e12, end=40e12):
    """Learning rate after ``tokens`` tokens: linear warm-up, constant to hold, cosine to floor at end, constant."""
    raise NotImplementedError("TODO 1: the schedule")


def sinkhorn_balance(u, steps=11, mask_below=1e-3, eps=1e-20):
    """Algorithm 1, lines 4-16. u: [rows, d], one row per token or n-gram.

    Zero the rows whose L2 norm is <= mask_below; then ``steps`` (odd) alternating L2 normalisations, rows
    first, columns second, ...; finally multiply by sqrt(d) so that each live row has RMS 1.
    """
    raise NotImplementedError("TODO 2: balance the update")


def balanced_step(p, grad, m, lr, mu=0.95, alpha=0.18, **kw):
    """One step: momentum, Nesterov look-ahead, balance, p - alpha * lr * update. Return (new p, new m)."""
    raise NotImplementedError("TODO 3: the whole step (kw goes to sinkhorn_balance)")


def update_bias(bias, counts, speed=1e-3):
    """Auxiliary-loss-free balancing, one row per modality: +speed below that modality's mean load, -speed above."""
    raise NotImplementedError("TODO 4: per-modality balancing")


def quantize_e2m1(x, group=16):
    """Fake-quantise the last dimension: scale = max|group| / 6, each value to the nearest E2M1 level."""
    raise NotImplementedError("TODO 5: the FP4 main-cache format (keep the scale in full precision)")


def ste(x, quantize):
    """quantize(x) in the forward pass, identity gradient in the backward pass."""
    raise NotImplementedError("TODO 6: straight-through estimator")
