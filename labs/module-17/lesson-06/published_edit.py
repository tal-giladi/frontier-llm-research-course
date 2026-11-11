"""Optional extension of lab 17.6: inspect the published Qwen3.5-0.8B edit, and (GPU only) evaluate it on a MATH-500
subset with a token cap.

Part A (CPU, needs the 1.75 GB base file and the two tensors rebuilt by the logs' apply_edit.py; see
``wedit_lab.py --print``): recover the edit's form from the tensors alone - which columns changed, whether the change
is rank one, the direction u, and alpha from how each column's component along u changed.

    python labs/module-17/lesson-06/published_edit.py --base qwen35/model.safetensors-00001-of-00001.safetensors --edited edited_npy

Part B (GPU, not run in this build): base vs edited on the first N MATH-500 problems, thinking on, the evaluation's
sampling, ``--max-tokens`` cap, 1 sample per problem, paired by problem.

    python labs/module-17/lesson-06/published_edit.py --math500 64 --max-tokens 16384 --run

The cap decides what you measure. In the published evaluation (cap 32,768) the unedited model averaged 30,868 tokens
per MATH-500 answer and 93% hit the cap; the edited model averaged 22,037 and 33% hit it; the edited model's correct
practice answers had a median of 9,172 tokens. A cap of 8,192 therefore cuts off most of the edited model's correct
answers too: both scores fall, and the difference measures "finishes within the cap", not the published gain.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

TENSORS = [f"model.language_model.layers.{L}.mlp.down_proj.weight" for L in (15, 19)]
BASE = ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
EDITED = ("RikiyaT/Qwen3.5-0.8B-weight-space-programming", "d1671a178705bcab7644806d23c535517f35723b")
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5)     # the published evaluation's
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def analyse(W0: np.ndarray, W1: np.ndarray) -> dict:
    """Recover the form of a column-sparse rank-one edit from the base and edited matrices (C, K)."""
    W0, W1 = W0.astype(np.float64), W1.astype(np.float64)
    D = W1 - W0
    cols = np.where(np.abs(D).sum(0) > 0)[0]
    U, S, _ = np.linalg.svd(D[:, cols], full_matrices=False)
    u = U[:, 0]
    rank1_residual = float(np.sqrt((S[1:] ** 2).sum() / (S ** 2).sum()))
    c0, c1 = u @ W0[:, cols], u @ W1[:, cols]
    slope = float((c0 @ c1) / (c0 @ c0))          # c1 = (1 - alpha) c0
    off = D[:, cols] - np.outer(u, u @ D[:, cols])
    return {"changed_columns": int(len(cols)), "changed_entries": int((D != 0).sum()),
            "rank1_residual": rank1_residual, "alpha": 1.0 - slope, "u": u,
            "off_direction_change": float(np.linalg.norm(off) / np.linalg.norm(D)),
            "relative_change": float(np.linalg.norm(D) / np.linalg.norm(W0))}


def part_a(base: str, edited: str):
    from safetensors import safe_open
    us = []
    with safe_open(base, framework="pt") as f:
        for name in TENSORS:
            W0 = f.get_tensor(name).float().numpy()
            W1 = np.load(Path(edited) / f"{name}.npy")
            r = analyse(W0, W1)
            us.append(r.pop("u"))
            print(f"{name}: shape {W0.shape}; " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                                             for k, v in r.items()))
    print(f"cosine between the two layers' directions: {abs(float(us[0] @ us[1])):.3f}")


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1].strip() if depth == 0 else None


def same(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        from math_verify import parse, verify          # the published evaluation's grader
        return bool(verify(parse(f"${b}$"), parse(f"${a}$")))
    except ImportError:
        norm = lambda s: re.sub(r"\s|\\left|\\right|\\!|\$", "", s)
        return norm(a) == norm(b)


def part_b(n: int, max_tokens: int, out: Path):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    probs = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(n))
    rows = {}
    for tag, (repo, rev) in (("base", BASE), ("edited", EDITED)):
        llm = LLM(model=repo, revision=rev, dtype="bfloat16", max_model_len=max_tokens + 2048, seed=0)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template([{"role": "user", "content": f"{p['problem']}\n{SUFFIX}"}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for p in probs]
        outs = llm.generate(prompts, SamplingParams(max_tokens=max_tokens, seed=0, **SAMPLING))
        rows[tag] = [{"correct": same(last_boxed(o.outputs[0].text), p["answer"]),
                      "cut": o.outputs[0].finish_reason == "length", "tokens": len(o.outputs[0].token_ids)}
                     for o, p in zip(outs, probs)]
        del llm
    b = np.array([r["correct"] for r in rows["base"]], float)
    e = np.array([r["correct"] for r in rows["edited"]], float)
    d = e - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    for tag in ("base", "edited"):
        r = rows[tag]
        print(f"{tag:6s} accuracy {np.mean([x['correct'] for x in r]):.3f}, hit the {max_tokens}-token cap "
              f"{np.mean([x['cut'] for x in r]):.2f}, mean tokens {np.mean([x['tokens'] for x in r]):.0f}")
    print(f"paired gain {d.mean():+.3f} +/- {1.96 * se:.3f} (95%, normal); rescues {(d > 0).sum()}, "
          f"regressions {(d < 0).sum()}; n = {n}, 1 sample each, cap {max_tokens}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base")
    ap.add_argument("--edited")
    ap.add_argument("--math500", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--run", action="store_true", help="part B: run the MATH-500 subset (GPU, vLLM)")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/m17/published-edit-math500.json"))
    a = ap.parse_args()
    if a.base and a.edited:
        part_a(a.base, a.edited)
    elif a.run:
        part_b(a.math500, a.max_tokens, a.out)
    else:
        print(__doc__)
        print(f"# Part B needs: pip install vllm datasets math-verify (a GPU with >= 16 GB). Models: {BASE[0]}@{BASE[1][:8]}, "
              f"{EDITED[0]}@{EDITED[1][:8]}. Cost: {a.math500} problems x 2 models x up to {a.max_tokens} tokens.")


if __name__ == "__main__":
    main()
