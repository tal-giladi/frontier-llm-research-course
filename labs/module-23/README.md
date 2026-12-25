# Module 23 labs — Two frontier models, start to end

Each folder has `lab.py` (yours, with TODOs that raise `NotImplementedError("TODO n: ...")`), `solution.py`
(the reference), `test_lab.py` and a script. The models' released facts are in
`labs/common/frontierlab/dossier.py`. Everything runs on a CPU.

```bash
pytest labs/module-23/lesson-04                     # checks your lab.py
LAB_TARGET=solution pytest labs/module-23           # all reference solutions
```

| Folder | Lesson | Script | What it does |
|---|---|---|---|
| `lesson-01/` | [23.1 GLM-5.4 architecture](../../lessons/module-23/lesson-01.md) | `glm_ledger.py` | parameter and cache ledger; the released loop gates |
| `lesson-02/` | [23.2 GLM-5.4 from base to looped model](../../lessons/module-23/lesson-02.md) | `convert.py` | turns a pre-trained toy into a looped one at equal compute, over paired seeds |
| `lesson-03/` | [23.3 GLM-5.4 post-training](../../lessons/module-23/lesson-03.md) | `mismatch.py` | top-k tie-breaking and policy drift against the two correction rules |
| `lesson-04/` | [23.4 DeepSeek-V4.1-Flash-1214 architecture](../../lessons/module-23/lesson-04.md) | `replay.py` | bounded-replay error by layer; the two-level index |
| `lesson-05/` | [23.5 DeepSeek-V4.1-Flash pre-training](../../lessons/module-23/lesson-05.md) | `recipe.py` | schedule; Sinkhorn balancing; per-modality biases; cache formats |
| `lesson-06/` | [23.6 DeepSeek-V4.1-Flash-1214 post-training](../../lessons/module-23/lesson-06.md) | `async_rollouts.py` | refill rules, short-sample bias, effort penalty |
| `project/` | [Module project](../../projects/module-23-two-model-dossier.md) | `run_dossier.py` | the two models side by side, published figures graded |

Measured 2026-12-25 on a 16-thread Windows laptop (torch 2.14.1+cpu): each test folder about 25 s;
`convert.py --seeds 8` 3 to 5 minutes; every other script under a minute.
