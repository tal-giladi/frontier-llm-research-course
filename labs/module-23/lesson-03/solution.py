"""Lesson 23.3 reference: the stability rules in GLM's post-training stages."""

import torch


def pop_mask(train_old_lp, infer_old_lp, beta=2.0):
    rho = (train_old_lp - infer_old_lp).exp()
    return (rho >= 1 / beta) & (rho <= beta)


def reasoning_loss(train_lp, train_old_lp, infer_old_lp, adv, lengths, beta=2.0, eps_low=0.2, eps_high=0.28):
    """Equation 1 of the GLM-5 report. Tensors [G, T] right-padded; adv [G] or [G, T]; lengths [G]."""
    G, T = train_lp.shape
    adv = adv[:, None].expand(G, T) if adv.dim() == 1 else adv
    r = (train_lp - train_old_lp).exp()
    gain = torch.minimum(r * adv, r.clamp(1 - eps_low, 1 + eps_high) * adv)
    real = torch.arange(T)[None] < lengths[:, None]
    gain = gain * pop_mask(train_old_lp, infer_old_lp, beta) * real
    return -(gain.sum(1) / lengths).mean()


def double_sided_weight(train_lp, rollout_lp, eps_low, eps_high):
    r = (train_lp - rollout_lp).exp().detach()
    return r * ((r > 1 - eps_low) & (r < 1 + eps_high))


def clean_group(rewards, env_ok, versions, current, tau):
    """Sample indices to train on (padded back to the group size), or None to drop the group."""
    G = len(rewards)
    good = [i for i in range(G) if env_ok[i] and current - min(versions[i]) <= tau]
    if len(good) == G:
        return good
    if len(good) <= G / 2:
        return None
    return good + [good[j % len(good)] for j in range(G - len(good))]


def distill_advantage(teacher_lp, train_lp):
    return (teacher_lp - train_lp).detach()


def guard(call, rule_flags, judge_confirms, execute):
    """GLM-5.2's online guard: a cheap high-recall rule, then a precise judge, then block and carry on."""
    if rule_flags(call) and judge_confirms(call):
        return "[blocked] this action is not available", True
    return execute(call), False
