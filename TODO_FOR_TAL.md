# TODO for Tal

Plan only so far (`plan.md`, 2026-10-03). Nothing built, no git repo yet.

Decisions needed before building (details in `plan.md` section 13):
1. DONE (2026-10-03): name "Frontier LLM Research Engineering", repo `frontier-llm-research-course`, slug `frontier-llm-research`.
2. DONE (2026-10-03): free.
3. DONE (2026-10-03): every lab has free CPU and free Colab GPU options; the main path runs on rented GPUs (production grade).
4. DONE (2026-10-03): one course.
5. DONE (2026-10-03): yes, `PUBLISHING_WARNING.md` added.

Plan revision 2 (2026-10-03, after the external review) — new decisions needed (`plan.md` section 15):
6. DONE (2026-10-03): accepted the per-learner main-path budget (~650–1,150 H100-hours, ~USD 1,300–3,500).
7. DONE (2026-10-03): no funding; pilots run as scaled pilots on the paid Colab account, projected to the main path.
7b. DONE (2026-10-03): host pilot traces and checkpoints on a free Hugging Face account.
8. DONE (2026-10-03): multimodal elective (Module 21) comes after the first release.

## To run the pilots (2026-10-04)

1. DONE (2026-10-04): public repo https://github.com/tal-giladi/frontier-llm-research-course created and pushed.
2. (Changed 2026-10-08, after the single notebook ran out of compute units.) The pilots are now 21 short notebooks in `curriculum/pilots/notebooks/`, numbered in priority order, one per Colab session. Open the next unfinished one (runtime type in its first heading: A100, except 12 and 13 on T4 and 18 on L4) and run all cells. Rerunning a notebook, or running it again after a disconnect or in a new month, skips every command that already finished, including what your first run left in Drive (the `p1/` runs resume where they stopped). Start with `01_P1.ipynb` (about 4.5 A100-hours in total; it can be spread over several sessions).
   `00_status.ipynb` runs on a free CPU runtime: it shows which pilots are complete and writes `frontier-llm-pilots-results.zip` to Drive.
3. After each session (or once a month), run `00_status.ipynb`, download `frontier-llm-pilots-results.zip` and put it in `curriculum/pilots/incoming/`, so I can fill `curriculum/pilots/RESULTS.md` and replace PROJECTED figures.

## Decision (2026-10-07)

9. DONE (2026-10-07): Stage D base model for Modules 12–16: proposed Qwen3-1.7B-Base (revision `ea980cb`, Apache-2.0, same layout as Baseline-0); alternative OLMo-2-0425-1B (fully open data). Rejected Qwen3.5-2B-Base (hybrid attention + vision). Tal confirmed Qwen3 main, OLMo-2 documented alternative for contamination-sensitive lessons.
10. DONE (2026-10-07, main session, change if you disagree): Module 16 reward-hacking material describes the published harness exploits (AlwaysEqual, sys.exit(0), conftest report rewriting, editing/reading tests) in prose only; runnable code covers only toy loopholes in the course's own verifiers (visible-test hardcoding, format/length rewards). A safety classifier stopped the first draft that shipped working harness bypasses, and fired again on the resume; Module 16 was relaunched with a narrower brief: no exploit code at all, published hacks as reading only, hands-on work on deliberately misspecified toy rewards (format, length, visible-pairs-only verifier).

## Later (2026-10-09)

11. DONE (2026-11-11): lesson 02.5 · FlashAttention-2, 3 and 4 written (lesson, quiz, CPU lab; Module 2 quiz now 10 questions). Not committed. Its GPU part (`labs/module-02/lesson-05/sdpa_backends.py`, H100 or B200) is not run; it belongs in the Module 2 pilot notebook.

## 2026-11-11 — lesson 17.6 "Editing weights directly" added

- Source: MIT CSAIL "Sparks of Weight-Space Programming" (2 Nov 2026), its logs (commit 4d09ba6) and an unreviewed aiXiv replication draft; prior work Arditi et al., ROME, MEMIT, task arithmetic.
- Correction to the chat summary: the final edit does not just remove the loop direction; it is W0 - 6*u(u^T W0) on 64 columns per layer, which reverses and amplifies it (component becomes -5x).
- 17.6 is a required lesson (required count 72 -> 73); Module 17 quiz now 10 questions; sidebar running numbers 78-86 -> 79-87.
- Lab runs on CPU with Qwen3-0.6B (~29 min). Optional Part B (MATH-500 subset on vLLM) needs a GPU and was not run.
- Academy dry run: 1 problem, pre-existing (02.5 FlashAttention placeholder has no quiz).
- 02.5 FlashAttention-2/3/4 written 2026-11-11 (CPU lab tested). GPU part `labs/module-02/lesson-05/sdpa_backends.py` not run yet: needs ~10 GPU-minutes on an H100 or B200 (commands in the lab README).

## 2026-11-30 — currency audit and research upkeep moved here

- The daily/weekly cloud routines now research and update this course instead of the LLM Research Engineer course (tals-academy `docs/course-upkeep/`). The parent course's 64 open WAIT topics were copied to `research/deferred/`.
- Audit done for all 20 modules (details in `research/CHANGELOG.md`, 2026-W49). Not re-verified line by line, only link-checked: 06.3, 06.5, 07.3, 08.4, 13.1, 14.2, 14.4, 15.1 (paper-based, judged stable).
- DONE (2026-11-30): MLA is now ESTABLISHED in both 01.2 and 03.1 (four labs, ablations in two reports), with the note that it does not settle MLA vs GQA.
- Course pins (torch 2.14.1, transformers 5.18.0, vLLM 0.30.0, TRL 1.14.1, TorchTitan 0.3.0, circuit-tracer 0.5.0, SAELens 6.53.0) are behind current releases; re-pin at the next pilot round, not before (needs re-runs). Note: torch 2.15 DCP checkpoints do not load in 2.14.
- DONE (2026-11-30): 22 glossary terms from the audit added.

## Module 21 — Triton (added 2026-12-05)

Listed right after Module 2; the multimodal elective is now Module 22. All labs run on CPU via Triton's interpreter. GPU pilot (needs Ampere or newer, e.g. Colab L4/A100; T4 is not supported by current Triton), not run yet:
- 21.1–21.3: run `labs/module-21` tests with `TRITON_INTERPRET=0` on CUDA (a few minutes).
- 21.3 (~10 GPU-min): course kernel at >2^31 elements (BT=70000, V=32768, bf16) vs chunked reference; `compute-sanitizer python labs/module-21/lesson-03/run_harness.py --buggy`.
- 21.4 (~15 GPU-min): `python labs/module-21/lesson-04/bench_kernels.py --device cuda --rows 8192 --vocab 32768 --dtype bf16 --rounds 30 --hw H100-SXM --out runs/l214/result.json`, then the same with `TORCH_LOGS="output_code" --only compiled --rounds 3`.
- Project (~30 GPU-min): `pip install liger-kernel==0.8.6`; `python labs/module-21/project/run_project.py --measure --device cuda --rows 8192 --vocab 32768 --dtype bf16 --rounds 30 --hw H100-SXM --out runs/m21/result.json`.
Unverified: the PaLM section number for z-loss (cited by paragraph).

## Module 23 — GLM-5.4 and DeepSeek-V4.1-Flash-1214 (2026-12-25)

- Done: labs for all six lessons and the project (tests pass on CPU); lessons 23.4–23.6 (DeepSeek) with quizzes, in the sidebar after Module 16.
- Done (2026-12-25, second pass): lessons 23.1-23.3 (GLM-5.4) with quizzes, the project page `projects/module-23-two-model-dossier.md` and the Module 23 quiz (10 questions). Sidebar renumbered (+3 from Module 17 on). Dry-run import: 100 lessons, 0 problems.
- Sources: GLM-5.4 HF card/config/LICENSE, docs.z.ai GLM-5.4 page, SGLang cookbook, vLLM recipe, GLM-5 report, GLM-5.2 blog, GLM-5.3 card. z.ai/blog pages render empty to fetchers; the Transformers `glm_loop` source was not reachable (404) on 2026-12-25, so the damp-gate formula and the single softmax over both banks are labelled as inferred in 23.1. Re-check when the code is public.
- 2026-12-25, at Tal's request (live production, not mini labs): 23.1-23.3 extended with full-size content: exact forward pass, every config field, prompt format, training memory/compute, serving plan (vLLM/SGLang, cache capacity, warm-up, licence); stage-by-stage full-size build plan with GLM-5/GLM-4.5/GLM-5.2/DeepSeek-V3.2 settings and labelled course defaults, checks between stages; production post-training runbook (slime, placement, environments, defaults for unpublished constants, monitoring, release). One production question added to each lesson quiz. GLM-4.5 post-training details (sections 3.2-3.5) were read from a fetch summary, not verbatim: re-check the curriculum/temperature/64K claims in 23.3.
- Fixed: the project script listed 42B active and 56B compute-equivalent as published GLM-5.4 figures; no source states them. It now grades 744B (SGLang cookbook) and GLM-5's 40B active without embeddings; 55.5B applied is shown as our derivation. GLM-5.4's exact release date is not stated in any source read (research log: announced 2026-11-23).
- Loop toy result (convert.py, 8 seeds): at equal compute, the gated loop scores 0.016 ± 0.005 below simply training the plain model longer; gated vs overwrite ties. A negative result for lesson 23.2.
