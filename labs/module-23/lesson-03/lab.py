"""Lesson 23.3 lab: the rules that keep GLM's RL stages stable. All log-probabilities are natural logs.

Run: pytest labs/module-23/lesson-03, then python labs/module-23/lesson-03/mismatch.py
"""


def pop_mask(train_old_lp, infer_old_lp, beta=2.0):
    """True where rho = pi_train_old / pi_infer_old lies in [1/beta, beta]."""
    raise NotImplementedError("TODO 1: IcePop's pop operator")


def reasoning_loss(train_lp, train_old_lp, infer_old_lp, adv, lengths, beta=2.0, eps_low=0.2, eps_high=0.28):
    """Reasoning RL loss (equation 1): clipped GRPO term x pop, averaged per response, then over the group.

    Log-probs [G, T], right-padded; lengths [G]; adv [G] (one per response) or [G, T].
    """
    raise NotImplementedError("TODO 2: note WHICH two policies each ratio compares")


def double_sided_weight(train_lp, rollout_lp, eps_low, eps_high):
    """Agentic RL weight (equations 4-5): r where 1 - eps_low < r < 1 + eps_high, else 0. No gradient."""
    raise NotImplementedError("TODO 3: mask on both sides, do not clip")


def clean_group(rewards, env_ok, versions, current, tau):
    """Drop stale samples (current - oldest version > tau) and environment crashes.

    Return the kept indices, repeated in order from the first to refill the group if MORE than half
    survive; otherwise None (drop the group). versions[i] lists the policy versions that wrote sample i.
    """
    raise NotImplementedError("TODO 4: clean one group")


def distill_advantage(teacher_lp, train_lp):
    """Cross-stage distillation (equation 2): stop-gradient log(pi_teacher / pi_train) per token."""
    raise NotImplementedError("TODO 5: the advantage that replaces the reward")


def guard(call, rule_flags, judge_confirms, execute):
    """Return (observation, blocked). Judge only what the rule flags; a block returns a dummy text result."""
    raise NotImplementedError("TODO 6: the two-stage reward-hacking guard")
