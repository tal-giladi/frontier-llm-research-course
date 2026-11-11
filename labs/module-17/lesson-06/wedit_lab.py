"""Lab 17.6: edit a model's weights directly. Find a "repetition" direction in Qwen3-0.6B by difference of means,
remove (or reverse) it from the columns of two MLP down_proj matrices that write it most, and test the edit the way
the published Qwen3.5-0.8B edit was tested - and with the controls that publication did not have.

    python labs/module-17/lesson-06/wedit_lab.py                 # free CPU: Qwen3-0.6B (1.5 GB download)
    python labs/module-17/lesson-06/wedit_lab.py --variant main --print

Data (frontierlab.interp.weightedit.make_pairs, fixed before any run): arithmetic word problems with a reasoning
prefix, continued either productively (the next steps and the answer) or by looping over the prefix's last step.
Both branches are cut to the same number of tokens.
  extract   template family "train", seed 0: directions, layers and columns
  select    template family "train", seed 1, other numbers: chooses the strength alpha
  heldout   template family "heldout" (other problems, other loop phrases), seed 2: every reported number

1. Your functions against the course's.
2. Baseline: teacher-forced log-prob per token of the repetitive and productive branches.
3. Extraction: a direction per layer (difference of means of the residual stream after the layer, over branch
   tokens), each layer's MLP contribution along it, the two layers chosen, 64 columns per layer by writer score.
4. Selection of alpha on the select split (rule fixed in advance; see SELECT_RULE).
5. Held-out dose response with 95% intervals; orthogonalisation of all columns vs the 64 chosen columns.
6. Controls on held-out: random directions orthogonal to u on the same columns with a matched change norm;
   each layer alone.
7. Off-target: KL and loss change on ordinary text.
8. What the edit changed: weights touched, share of the model, relative change of each matrix.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from frontierlab.interp import weightedit as WE
from frontierlab.labkit import load_path

HERE = Path(__file__).resolve().parent
ALPHAS = (-2.0, -1.0, 1.0, 2.0, 4.0, 6.0)          # alpha < 0 amplifies the component: (1 - alpha) > 1
K = 64
SELECT_RULE = ("alpha in {-2, -1, 1, 2, 4, 6} with the most negative selectivity (repetitive change minus productive change) "
               "on the select split, among those with ordinary-text KL below 0.05 nats/token")

MAIN = """# Main path: the published edit on Qwen3.5-0.8B (1x GPU with >= 16 GB; not run in this build).
# 1. Get the edit and the reconstruction script at the logs' pinned commit (logs and data CC BY 4.0, scripts MIT):
git clone https://github.com/RikiyaT/lm_understand-logs && git -C lm_understand-logs checkout 4d09ba6d6a7e891dd8063974dfe81b3d78e3494f
# 2. Base weights at the revision the edit was made on (Apache-2.0, 1.75 GB):
huggingface-cli download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir qwen35
# 3. Rebuild the two edited tensors bit for bit (checks every sha256) and inspect them on CPU:
python lm_understand-logs/exp8_math/code/apply_edit.py qwen35/model.safetensors-00001-of-00001.safetensors \\
    lm_understand-logs/exp8_math/runs/p50c/edit edited_npy
python labs/module-17/lesson-06/published_edit.py --base qwen35/model.safetensors-00001-of-00001.safetensors --edited edited_npy
# 4. (GPU only) a MATH-500 subset, thinking on, the evaluation's sampling (temperature 0.6, top_p 0.95, top_k 20,
#    presence penalty 1.5) with a SHORT cap, base vs edited; the ready-made edited checkpoint is
#    RikiyaT/Qwen3.5-0.8B-weight-space-programming at revision d1671a178705bcab7644806d23c535517f35723b.
python labs/module-17/lesson-06/published_edit.py --math500 64 --max-tokens 8192 --print
"""


def ci(m, lo, hi, w=7):
    return f"{m:+.{w - 3}f} [{lo:+.{w - 3}f}, {hi:+.{w - 3}f}]"


def show(name, s):
    print(f"  {name:34s} repetitive {ci(s['rep'], *s['rep_ci'])}  productive {ci(s['prod'], *s['prod_ci'])}  "
          f"selectivity {ci(s['sel'], *s['sel_ci'])}")


def check_learner(lab):
    torch.manual_seed(0)
    W, u, r, a = torch.randn(32, 96), torch.randn(32), torch.randn(32), torch.randn(96)
    cols = WE.top_columns(WE.writer_scores(W, u, a), 8)
    checks = {
        "ablate_direction": lambda: torch.allclose(lab.ablate_direction(W, u, 1.0), WE.ablate_direction(W, u, 1.0), atol=1e-5),
        "ablate_columns": lambda: torch.allclose(lab.ablate_columns(W, u, cols, 6.0), WE.ablate_columns(W, u, cols, 6.0), atol=1e-5),
        "writer_scores": lambda: torch.allclose(lab.writer_scores(W, u, a).double(), WE.writer_scores(W, u, a)),
        "matched_alpha": lambda: abs(lab.matched_alpha(W, u, r, cols, 6.0) - WE.matched_alpha(W, u, r, cols, 6.0)) < 1e-6,
    }
    for k, f in checks.items():
        try:
            print(f"  {k} matches: {f()}")
        except NotImplementedError as e:
            print(f"  {e} - finish the TODOs (the script uses the course's code)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["cpu", "main"], default="cpu")
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--pairs", type=int, default=24)
    ap.add_argument("--random", type=int, default=19)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/m17/wedit-0.6b.json"))
    a = ap.parse_args()
    if a.print or a.variant == "main":
        print(MAIN)
        return
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    from frontierlab.interp import hf
    t0 = time.time()
    lab = load_path(str(HERE / f"{os.environ.get('LAB_TARGET', 'lab')}.py"))
    print("1. Your functions against the course's")
    check_learner(lab)
    model, tok = hf.load(a.model, device=a.device)
    n_layers = len(model.model.layers)
    res = {"model": hf.MODELS[a.model], "pairs": a.pairs}
    enc = {s: WE.encode_pairs(tok, WE.make_pairs(s, a.pairs)) for s in ("extract", "select", "heldout")}

    print("\n2. Baseline: mean log-prob per branch token (teacher-forced, unedited model)")
    base = {}
    for s in ("select", "heldout"):
        base[s] = {k: WE.branch_logprob(model, enc[s], k) for k in ("repetitive", "productive")}
        print(f"  {s:8s} repetitive {base[s]['repetitive'].mean():+.3f}   productive {base[s]['productive'].mean():+.3f}"
              f"   (branch length {np.mean([e['n'] for e in enc[s]]):.0f} tokens)")
    res["baseline"] = {s: {k: float(v.mean()) for k, v in b.items()} for s, b in base.items()}

    print("\n3. Extraction (extract split): u_L = unit(mean resid_post.L on repetitive - on productive branch tokens)")
    layers = list(range(n_layers))
    rr, ra = WE.branch_means(model, enc["extract"], "repetitive", layers)
    pr, pa = WE.branch_means(model, enc["extract"], "productive", layers)
    U, contrib, W0 = {}, {}, {}
    for L in layers:
        U[L] = WE.direction(rr[L], pr[L])
        W = WE.down_proj(model, L).weight.data
        contrib[L] = float(WE.writer_scores(W, U[L], ra[L].mean(0) - pa[L].mean(0)).sum())
    lo_, hi_ = 4, int(0.8 * n_layers)                 # not the first layers, not the last fifth (as Arditi et al.)
    chosen = sorted(sorted(range(lo_, hi_ + 1), key=lambda L: -contrib[L])[:2])
    print("  MLP contribution along u_L (u_L . W_down . mean activation difference), by layer:")
    print("  " + "  ".join(f"{L}:{contrib[L]:.2f}" for L in layers))
    print(f"  chosen (two largest among layers {lo_}-{hi_}): {chosen}; cosine(u_{chosen[0]}, u_{chosen[1]}) = "
          f"{float(U[chosen[0]] @ U[chosen[1]]):.3f}")
    cols = {}
    for L in chosen:
        W0[L] = WE.down_proj(model, L).weight.data.clone()
        sc = WE.writer_scores(W0[L], U[L], ra[L].mean(0) - pa[L].mean(0))
        cols[L] = WE.top_columns(sc, K)
        share = float(sc[cols[L]].sum() / sc.clamp_min(0).sum())
        print(f"  layer {L}: top {K} of {W0[L].shape[1]} columns carry {share:.0%} of the positive writer score")
    res.update(chosen=chosen, contrib=contrib, cols={L: c.tolist() for L, c in cols.items()})

    def top(al, Ls=None, u=None):
        return {L: WE.ablate_columns(W0[L], U[L] if u is None else u[L], cols[L], al) for L in (Ls or chosen)}

    win = hf.text_windows(tok, 12, 64, seed=3)
    print(f"\n4. Selection of alpha (select split). Rule, fixed in advance: {SELECT_RULE}")
    best, res["select"] = None, []
    for al in ALPHAS:
        s = WE.selectivity(model, enc["select"], base["select"], top(al))
        kl = WE.ordinary_kl(model, win, top(al))["kl"]
        show(f"top-{K} columns, alpha {al:g} (KL {kl:.3f})", s)
        res["select"].append({"alpha": al, **s, "kl": kl})
        if kl < 0.05 and (best is None or s["sel"] < best[1]):
            best = (al, s["sel"])
    alpha = best[0]
    print(f"  chosen alpha = {alpha:g}")
    res["alpha"] = alpha

    print("\n5. Held-out dose response (template family never seen): change in log-prob per token, edited - base")
    res["heldout"] = {}
    for al in ALPHAS:
        s = WE.selectivity(model, enc["heldout"], base["heldout"], top(al))
        show(f"top-{K} columns, alpha {al:g}", s)
        res["heldout"][f"top{K}_a{al:g}"] = s
    full = {L: WE.ablate_direction(W0[L], U[L], 1.0) for L in chosen}
    s = WE.selectivity(model, enc["heldout"], base["heldout"], full)
    show("all columns, alpha 1 (orthogonalise)", s)
    res["heldout"]["all_a1"] = s

    print(f"\n6. Controls at alpha {alpha:g} (held-out)")
    target = res["heldout"][f"top{K}_a{alpha:g}"]
    rnd = []
    for k in range(a.random):
        R = {L: WE.random_orthogonal(U[L], 1, seed=100 * k + L)[0] for L in chosen}
        nw = {L: WE.ablate_columns(W0[L], R[L], cols[L], np.sign(alpha) * WE.matched_alpha(W0[L], U[L], R[L], cols[L], alpha))
              for L in chosen}
        rnd.append(WE.selectivity(model, enc["heldout"], base["heldout"], nw))
    rs = np.array([r["sel"] for r in rnd])
    rr_ = np.array([r["rep"] for r in rnd])
    p = (1 + int((rs <= target["sel"]).sum())) / (1 + len(rs))
    print(f"  {a.random} random directions orthogonal to u, same columns, matched change norm: selectivity mean "
          f"{rs.mean():+.4f}, most negative {rs.min():+.4f}; repetitive change mean {rr_.mean():+.4f}")
    print(f"  the edit's selectivity {target['sel']:+.4f}: rank p_random = {p:.3f}")
    res["random"] = {"sel": rs.tolist(), "rep": rr_.tolist(), "p": p}
    res["layer_alone"] = {}
    for L in chosen:
        s = WE.selectivity(model, enc["heldout"], base["heldout"], top(alpha, [L]))
        show(f"layer {L} alone, alpha {alpha:g}", s)
        res["layer_alone"][L] = s

    print("\n7. Off-target: ordinary text (12 windows of 64 tokens), KL(base || edited) and loss change")
    res["ordinary"] = {}
    conds = {f"top-{K}, alpha {alpha:g}": alpha, f"top-{K}, alpha 6": 6.0}       # one row if alpha = 6
    for name, nw in [(n, top(al)) for n, al in conds.items()] + [("all columns, alpha 1", full)]:
        o = WE.ordinary_kl(model, win, nw)
        print(f"  {name:22s} KL {o['kl']:.4f} nats/token; loss change {o['loss_increase']:+.4f} "
              f"[{o['loss_increase_ci'][0]:+.4f}, {o['loss_increase_ci'][1]:+.4f}]")
        res["ordinary"][name] = o

    print("\n8. What the edit changed")
    n_params = sum(t.numel() for t in model.parameters())
    for name, nw in ((f"top-{K}, alpha {alpha:g}", top(alpha)), ("all columns, alpha 1", full)):
        changed = sum(int((nw[L] != W0[L]).sum()) for L in chosen)
        rel = ", ".join(f"layer {L} {float((nw[L] - W0[L]).norm() / W0[L].norm()):.2%}" for L in chosen)
        print(f"  {name:22s} {changed:,} weights changed ({changed / n_params:.4%} of {n_params / 1e6:.0f}M); "
              f"relative change {rel}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwrote {a.out}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
