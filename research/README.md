# Curriculum modernization system

The course is a **curriculum, not a news feed**. This folder is how it stays current without
churning: many discoveries go in, very few serious candidates come out, and the course changes
at most once a week, only when something clears a high bar. **A week with zero course changes is
a successful week.**

Since 2026-11-30 this is the only course of the pair that is researched: the parent course
(LLM Research Engineer, repo `llm-research-engineer-course`) is frozen, and every new development
lands here. Its open WAIT topics were copied into `deferred/` on that date (their lesson numbers
refer to the parent course until the weekly review re-judges them).

```text
DAILY  (research only — never touches the course)
  web research ─▶ classify A/B/C/D/E ─▶ daily/YYYY-MM-DD.md (all items)
                                     └▶ staging.md (A and B only, full candidate record)

WEEKLY (the only process allowed to change the course)
  staging.md + registry + stale lessons ─▶ six questions per candidate ─▶ ADD / FIX / WAIT / REJECT
     ADD    ─▶ dated section or new lesson (+ quiz, lab) ─▶ sidebar ─▶ CHANGELOG.md
     FIX    ─▶ corrected fact in place, with source ─▶ CHANGELOG.md
     WAIT   ─▶ deferred/<topic>.md   (re-reviewed when new evidence appears)
     REJECT ─▶ rejected/<topic>.md   (not reconsidered without materially new evidence)
  ─▶ weekly/YYYY-Www.md report ─▶ staging.md reset
```

## Layout

| Path | What it holds | Written by |
|---|---|---|
| `PROTOCOL-daily.md` | Instructions for the daily research run | human |
| `PROTOCOL-weekly.md` | Instructions for the weekly curriculum review | human |
| `SCOPE-DECISIONS.md` | Tal's decisions on which areas the course covers | human |
| `templates/` | Candidate, topic and weekly-report templates | human |
| `daily/YYYY-MM-DD.md` | Everything found that day, classified A–E | daily run |
| `staging.md` | This week's A/B candidates in full | daily run; reset weekly |
| `weekly/YYYY-Www.md` | Weekly review report + archived staging content | weekly run |
| `accepted/` `deferred/` `rejected/` | Topic files by decision, with history | weekly run |
| `REGISTRY.md` | Generated index of every topic and its status | `tools/research.py index` |
| `CHANGELOG.md` | Learner-facing log of curriculum changes | weekly run |
| `tools/research.py` | Stdlib helper: scaffold, validate, index, dedup lookup, scope guard | human |

## Tool

```bash
python research/tools/research.py new-day            # create today's daily file if missing
python research/tools/research.py lookup "GRPO"      # has the course or registry seen this?
python research/tools/research.py check              # validate candidates + topic files
python research/tools/research.py index              # regenerate REGISTRY.md
python research/tools/research.py scope --daily      # fail if staged changes leave research/
```

## Automation

Two shared cloud routines run this for several courses at once ("Courses — daily research" and
"Courses — weekly curriculum review"); their instructions live in the tals-academy repo,
`docs/course-upkeep/`. Both follow the protocols in this folder; to change behaviour, edit the
protocol, not the routine.
