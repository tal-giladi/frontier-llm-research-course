"""Lesson 23.2 reference: loop region, fair step counts, staged training, indexer sharing."""


def loop_region(x, core, gates, overwrite=False, trace=None):
    for gate in gates:
        h = core(x)
        beta = 1.0 if overwrite else gate(x)
        x = x + beta * (h - x)
        if trace is not None:
            trace.append((float(x.detach().norm(dim=-1).mean()),
                          1.0 if overwrite else float(beta.detach().mean())))
    return x


def iso_compute_steps(loop_steps, layers, core_layers, cycles):
    return round(loop_steps * (layers + (cycles - 1) * core_layers) / layers)


def trainable(name, stage):
    is_indexer = ".indexer." in name
    return {"dsa_warmup": is_indexer, "dsa_joint": True, "rl": not is_indexer}[stage]


def indexer_source(layer, lead_full, every):
    """The layer whose top-k indices ``layer`` uses."""
    if layer < lead_full:
        return layer
    last = lead_full + (layer - lead_full + 1) // every * every - 1
    return max(last, lead_full - 1)


def conversion_tokens(warm_steps, seqs, seq_len, joint_tokens):
    warm = warm_steps * seqs * seq_len
    return warm, warm + joint_tokens
