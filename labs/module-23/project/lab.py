"""Module 23 project: the two-model dossier. Run: pytest labs/module-23/project, then run_dossier.py"""


def shared_context(kv_a, kv_b, budget_bytes):
    """Longest whole-token context each cache can hold in ``budget_bytes`` (kv_* = bytes per token)."""
    raise NotImplementedError("TODO 1: equal memory, not equal context")


def claim_status(published, computed, tolerance):
    """'reproduced' within the relative tolerance, 'contradicted' outside it, 'not checkable' if computed is None."""
    raise NotImplementedError("TODO 2: grade one published number")


def coverage(rows):
    """{stage: share of its rows that have a published value}. rows: (stage, item, value or None)."""
    raise NotImplementedError("TODO 3: how much of each stage is public")
