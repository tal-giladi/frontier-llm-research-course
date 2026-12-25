"""Module 23 project reference: the two-model dossier."""



def shared_context(kv_a, kv_b, budget_bytes):
    """Longest context (tokens) each cache can hold in the same memory."""
    return int(budget_bytes // kv_a), int(budget_bytes // kv_b)


def claim_status(published, computed, tolerance):
    """'reproduced' within the relative tolerance, else 'contradicted'; 'not checkable' without a computed value."""
    if computed is None:
        return "not checkable"
    return "reproduced" if abs(computed - published) <= tolerance * abs(published) else "contradicted"


def coverage(rows):
    """{stage: share of its rows with a published value}. rows: (stage, item, value or None)."""
    out = {}
    for stage, _, value in rows:
        n, k = out.get(stage, (0, 0))
        out[stage] = (n + 1, k + (value is not None))
    return {s: k / n for s, (n, k) in out.items()}
