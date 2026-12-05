# Module 21 — proposed changes to shared files (for the main session)

Module 21 ("Can you read and change a Triton kernel?") adds the subpackage
`labs/common/frontierlab/kernels/` and `labs/common/tests/test_kernels.py`, and edits no other shared
file. These are the changes it needs elsewhere.

## 1. `_sidebar.md` (right after Module 2)

```markdown
- **Module 21 — Can you read and change a Triton kernel?**
  - [NN · The Triton programming model, read first](lessons/module-21/lesson-01.md)
  - [NN · Reading a production kernel: Liger's cross-entropy](lessons/module-21/lesson-02.md)
  - [NN · Changing a kernel and proving it is still right](lessons/module-21/lesson-03.md)
  - [NN · Is it worth it? Measuring and integrating a kernel](lessons/module-21/lesson-04.md)
  - [Module 21 quiz](assessments/module-21-quiz.md)
```

## 2. `plan.md` conflict

Plan section 5 reserves "Module 21" for the multimodal elective (and decision 8, section 15). This
module now uses the folder id 21. Either renumber the multimodal elective (e.g. Module 22) in the plan
and BUILD_PROGRESS.md, or tell me to move this module. Plan section 6's dependency table could add:
`| 21 | 1, 2 | kernel reading, harness, kernel decision |`.

## 3. `labs/common/requirements-cpu.txt` (optional)

Triton is kept in `labs/module-21/requirements.txt` so the rest of the course does not need it. If you
want it in the common file, add:

```text
triton==3.8.*; sys_platform == "linux"
triton-windows==3.8.0.post29; sys_platform == "win32"
```

`frontierlab.kernels` imports without Triton; `test_kernels.py` skips its kernel tests with
`pytest.importorskip("triton", ...)` and still runs the Triton-free tests (cost, reference, harness).

## 4. `references/versions.md` rows

```markdown
| triton (Linux) | 3.8.x | 2026-12-05 | Module 21 — required by torch 2.14.1 (`triton~=3.8.0`); 3.9.0 exists (2026-10-27, needed by torch 2.15.0) |
| triton-windows | 3.8.0.post29 | 2026-12-05 | Module 21, Windows CPU interpreter only (community fork, github.com/triton-lang/triton-windows) |
| liger-kernel | 0.8.6 | 2026-12-04 | Module 21 read at this tag; optional GPU arm in 21.4 and the project |
```

## 5. Environment note

`triton-windows==3.8.0.post29` was installed into the course `.venv` before this module was written
(by the main session); nothing else was installed.
