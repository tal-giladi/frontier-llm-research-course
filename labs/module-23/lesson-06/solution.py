"""Lesson 23.6 reference: effort-conditioned RL, asynchronous dispatch, multi-teacher distillation, agent teams."""

import math

import torch


def penalty_coefficient(effort, efforts, lam0, tau):
    lo, spacing = min(efforts), (max(efforts) - min(efforts)) / (len(efforts) - 1)
    return lam0 * math.exp(-(effort - lo) / (tau * spacing))


def length_reward(tokens, effort, efforts, lam0, tau, norm, r_max):
    return -min(r_max, penalty_coefficient(effort, efforts, lam0, tau) * tokens / norm)


def subgroup_advantages(rewards, efforts):
    """Mean-centre inside each effort level of one prompt; levels are never compared with each other."""
    rewards, efforts = torch.as_tensor(rewards, dtype=torch.float64), torch.as_tensor(efforts)
    out = torch.empty_like(rewards)
    for e in efforts.unique():
        out[efforts == e] = rewards[efforts == e] - rewards[efforts == e].mean()
    return out


class SampleDispatcher:
    """Launch the next prompt (``group`` samples) each time ``group`` samples have finished, from ANY prompt."""

    def __init__(self, group):
        self.group, self.credit = group, 0

    def finished(self, n):
        self.credit += n
        prompts, self.credit = divmod(self.credit, self.group)
        return prompts


def stale_mask(token_versions, current, max_lag):
    return current - token_versions <= max_lag


def distill_loss(student_logits, teacher_logits, domain, mask):
    """Full-vocabulary reverse KL(student || the teacher of each sample's domain), averaged over masked tokens."""
    s = student_logits.log_softmax(-1)
    t = torch.stack([teacher_logits[d][i] for i, d in enumerate(domain)]).log_softmax(-1).detach()
    kl = (s.exp() * (s - t)).sum(-1)
    return (kl * mask).sum() / mask.sum()


def critical_path(duration, needs):
    done = {}

    def finish(j):
        if j not in done:
            done[j] = duration[j] + max((finish(d) for d in needs.get(j, ())), default=0)
        return done[j]
    return max(finish(j) for j in duration)
