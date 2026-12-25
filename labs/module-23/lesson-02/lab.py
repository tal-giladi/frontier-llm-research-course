"""Lesson 23.2 lab: turn a pre-trained stack into a looped one, and stage a sparse-attention conversion.

Run: pytest labs/module-23/lesson-02, then python labs/module-23/lesson-02/convert.py
"""


def loop_region(x, core, gates, overwrite=False, trace=None):
    """Apply ``core`` once per gate. Each pass: h = core(x); x = x + beta (h - x).

    beta = gate(x), read BEFORE the pass; overwrite=True uses beta = 1 and ignores the gates.
    If ``trace`` is a list, append (mean L2 norm of the new x, mean beta) after each pass.
    """
    raise NotImplementedError("TODO 1: the looped region")


def iso_compute_steps(loop_steps, layers, core_layers, cycles):
    """Steps an unlooped model may take for the same number of layer applications (rounded)."""
    raise NotImplementedError("TODO 2: the fair baseline's step count")


def trainable(name, stage):
    """Whether parameter ``name`` is trained in 'dsa_warmup', 'dsa_joint' or 'rl'. Indexer names hold '.indexer.'."""
    raise NotImplementedError("TODO 3: which parameters move in each stage")


def indexer_source(layer, lead_full, every):
    """The layer whose top-k indices ``layer`` uses: itself if it owns an indexer, else the last owner before it."""
    raise NotImplementedError("TODO 4: IndexShare")


def conversion_tokens(warm_steps, seqs, seq_len, joint_tokens):
    """(warm-up tokens, total tokens) of a two-stage sparse-attention conversion."""
    raise NotImplementedError("TODO 5: the budget")
