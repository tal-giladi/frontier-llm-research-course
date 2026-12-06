# Rollout reuse and staleness in asynchronous RL: ratio-free objectives and keeping stale samples

- **Topic ID:** async-rl-staleness-correction
- **Status:** WAIT
- **Next review:** 2027-01-03
- **Course change:** none
- **Candidates:** C-20261202-02, C-20261203-03

## Summary

Two single papers on the drift between behaviour and current policy in practical RL: RFPO replaces importance ratios with reward-weighted likelihood under rollout reuse; a 348-run study finds stale-sample rejection rules hurt, and that correcting with the clipped behaviour ratio while keeping all samples matches synchronous training.

## Evidence

- https://arxiv.org/abs/2611.38446 — RFPO on Qwen3-4B; GRPO degrades with more steps per batch (authors).
- https://arxiv.org/abs/2612.00091 — single author; rejection rules cost 1.3–10.5 points; staleness cost tracks response length (authors). Consistent with the course's own 14.3 measurement.

## What would change the decision

Code, or a second group's controlled comparison under measured drift; then a 14.3 evidence note and possibly a ratio-free or length-scheduled arm in the 14.2/14.3 labs.

## History

- 2026-12-06 — WAIT — both single papers without code; the second agrees with what 14.3 already teaches (correct, do not ignore, staleness) — weekly/2026-W49.md — candidates C-20261202-02, C-20261203-03
