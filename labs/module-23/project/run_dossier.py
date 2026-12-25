"""Side-by-side dossier of GLM-5.4 and DeepSeek-V4.1-Flash-1214, from your ledgers of lessons 23.1 and 23.4."""

from pathlib import Path

from frontierlab.dossier import DSV41, GLM54
from frontierlab.labkit import load_target

HERE = Path(__file__).parent
lab = load_target(str(HERE / "test_lab.py"))
glm = load_target(str(HERE.parent / "lesson-01" / "test_lab.py"))
ds = load_target(str(HERE.parent / "lesson-04" / "test_lab.py"))

g, d = glm.ledger(GLM54), ds.ledger(DSV41)
kv_g, kv_d = glm.kv_bytes(GLM54, 1000)[0] / 1000, ds.kv_bytes_per_token(DSV41)

print(f"{'':38s}{'GLM-5.4':>16s}{'V4.1-Flash-1214':>18s}")
for name, a, b in (
    ("layers stored / applied (decode)", f"{g['layers']} / {g['applied_layers']}", "40 / 40"),
    ("backbone parameters", f"{g['stored']/1e9:.0f}B", f"{d['backbone']/1e9:.0f}B"),
    ("n-gram memory parameters", "0", f"{d['engram']/1e9:.0f}B"),
    ("applied per prompt token", f"{g['applied']/1e9:.0f}B", f"{d['prefill']/1e9:.0f}B"),
    ("applied per generated token", f"{g['applied']/1e9:.0f}B", f"{d['decode']/1e9:.0f}B"),
    ("global cache, bytes per token", f"{kv_g:,.0f}", f"{kv_d:,.0f}"),
    ("cache at 1,048,576 tokens", f"{kv_g*2**20/1e9:.1f} GB", f"{kv_d*2**20/1e9:.2f} GB"),
):
    print(f"{name:38s}{a:>16s}{b:>18s}")
print("(GLM cache at 1 byte per value; DeepSeek at its shipped FP4 formats: the two differ in precision)")
a, b = lab.shared_context(kv_g, kv_d, 80e9)
print(f"80 GB of cache holds {a/1e6:.1f}M GLM tokens or {b/1e6:.1f}M DeepSeek tokens\n")

print("published figure vs your ledger (tolerance 3%)")
for name, pub, got in (
    ("GLM-5.4 stored, B (cookbook)", 744, g["stored"] / 1e9),
    ("GLM-5 active w/o embeddings, B", 40, (g["active"] - 2 * GLM54["vocab"] * GLM54["hidden"]) / 1e9),
    ("loop extra train compute (30B)", 1.10, None),
    ("V4.1 backbone, B", 552, d["backbone"] / 1e9), ("V4.1 Engram, B", 196, d["engram"] / 1e9),
    ("V4.1 prefill, B", 8, d["prefill"] / 1e9), ("V4.1 decode, B", 16, d["decode"] / 1e9),
    ("V4.1 cache, bytes/token", 890, kv_d),
):
    print(f"  {name:32s}{pub:>8}  {'-' if got is None else f'{got:.1f}':>8}  {lab.claim_status(pub, got, 0.03)}")

ROWS = [
    ("GLM architecture", "layer layout, loop, gates, attention, experts", "config, weights, blog"),
    ("GLM base pre-training", "token total, mid-training stages, sparse-attention budget", "GLM-5 report"),
    ("GLM base pre-training", "learning rates of each stage", "GLM-5 report, appendix A"),
    ("GLM base pre-training", "corpus shares by source", None),
    ("GLM loop conversion", "that it is continued training; about 10% extra compute at 30B", "announcement"),
    ("GLM loop conversion", "token count", None), ("GLM loop conversion", "schedule and data mix", None),
    ("GLM post-training", "GLM-5 stage order, losses, constants", "GLM-5 report"),
    ("GLM post-training", "GLM-5.2 and 5.3 changes", "blogs"), ("GLM post-training", "GLM-5.4's own recipe", None),
    ("V4.1 architecture", "all structural constants", "config, weights, report"),
    ("V4.1 pre-training", "tokens, batch, schedule, optimizers", "report"), ("V4.1 pre-training", "corpus composition by source", None),
    ("V4.1 post-training", "stage order, effort control, dispatch, distillation", "report"),
    ("V4.1 post-training", "RL group size, penalty constants", None), ("V4.1 post-training", "what changed in 1214", None),
]
print("\nshare of the listed items that are public")
for stage, share in lab.coverage(ROWS).items():
    print(f"  {stage:24s}{share:4.0%}")
