# Module 23 project · A two-model dossier

This project turns the module into the document a team would want before choosing, fine-tuning or imitating one of two frontier models: a side-by-side dossier of GLM-5.4 and DeepSeek-V4.1-Flash-1214 in which every number is either rebuilt from the released files, graded against the lab's published figure, or marked as not public. It uses the ledgers you wrote in lessons 23.1 and 23.4 and the evidence labels of the whole module.

**Time:** 3–4 attended hours plus under a minute of CPU runs. **Folder:** [`labs/module-23/project/`](../labs/module-23/) (`lab.py`, `solution.py`, `test_lab.py`, `run_dossier.py`). **Assessment:** self-check against the checklist below; the [module quiz](../assessments/module-23-quiz.md) covers the same material.

## Variants and cost

| Variant | What runs | Hardware | Cost |
|---|---|---|---|
| Main path | as free CPU | none needed | none |
| Free GPU | not needed | — | — |
| Free CPU | `pytest labs/module-23/project`, then `python labs/module-23/project/run_dossier.py` | laptop | tests about 25 s; the script a few seconds. It needs your `lab.py` from lessons 23.1 and 23.4 (or `LAB_TARGET=solution`) |

## Steps

1. **Implement** the three TODOs in `labs/module-23/project/lab.py`: `shared_context` (how many tokens each cache holds in the same memory), `claim_status` (grade one published number against your computed one) and `coverage` (the share of a stage's items that are public).
2. **Test:** `pytest labs/module-23/project`.
3. **Run:** `python labs/module-23/project/run_dossier.py`. It prints the side-by-side table, the graded figures and the coverage of each training stage.
4. **Write the dossier** (deliverables below).

## Deliverables

1. **The side-by-side table** from the script, with one sentence under it saying why the two cache figures are not directly comparable (GLM's is counted at one byte per value, DeepSeek's at its shipped FP4 formats) and what each would be at the other's precision.
2. **The graded figures:** for every published number, its source, your computed value and its status (reproduced, contradicted or not checkable). For each "not checkable" row, one sentence on what would make it checkable.
3. **One page per model** with four short sections: architecture, base training, post-training, and what was released. Label every claim PUBLICLY DOCUMENTED, REASONABLE INDUSTRY PRACTICE or INFERENCE / SPECULATION, as the course does. At least these must appear:
   - GLM-5.4: the loop's cost per token (+35%) against its reported training cost (about +10%, measured at 30B), and the gate formula as inferred, not documented.
   - DeepSeek-V4.1-Flash-1214: prompt against generation compute (8B against 16B), and which parts of the bounded replay are exact.
4. **The coverage table** from the script, and one paragraph: which missing item you would most want each lab to publish, and why it blocks a reproduction.
5. **A recommendation** of at most 200 words to a team that must serve one of the two models for agents with 500K-token contexts on 8 GPUs of 80 GB: which model, the cache arithmetic behind it, and the one measurement you would run before committing.

## Checklist

- [ ] `pytest labs/module-23/project` passes on your `lab.py`.
- [ ] Every number in the dossier has a source or a formula.
- [ ] No company claim (benchmark wins, "no quality loss", "comparable to 2T–3T models") is presented as a measured fact.
- [ ] Precision is stated wherever two cache sizes are compared.
- [ ] Each model page says plainly what was not published.

<details>
<summary>What the build's run gave (compare after your own report)</summary>

The ledger reproduces GLM-5.4's 744B stored parameters (743.4B), GLM-5's 40B active without embeddings (39.3B), and all five DeepSeek figures (551.5B, 196.6B, 8.2B, 16.4B and 890 bytes per token). The loop's "about 10% extra training compute" is not checkable from the files. At one byte per value GLM-5.4's global cache is 47,616 bytes per token, so 80 GB holds 1.7M tokens; DeepSeek's FP4 cache holds 89.9M. Coverage of the listed items: GLM architecture 100%, base pre-training 67%, loop conversion 33%, post-training 67%; DeepSeek architecture 100%, pre-training 50%, post-training 33%.

</details>
