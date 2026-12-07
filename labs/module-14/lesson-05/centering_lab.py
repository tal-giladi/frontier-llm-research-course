"""Lab 14.5, step 2: what does score centering fix, and what does it leave?

    python labs/module-14/lesson-05/centering_lab.py               # uses your lab.py
    LAB_TARGET=solution python labs/module-14/lesson-05/centering_lab.py

A. A constant reward: how far the policy moves toward the sampler.
B. A four-action bandit with a known optimum: where each estimator ends up.
C. Growing mismatch: the cosine between each expected update and the true gradient at one point.
D. Top-k logging: the error of the modelled tail against k, for flat and peaked distributions.

A-C enumerate every action, so there is no sampling noise. CPU only, seconds.
"""

import torch

from frontierlab.labkit import load_path, target_path
from frontierlab.rlscale.score_centering import (bandit_gradient, kl_regularized_optimum, kl_regularized_value,
                                                 train_bandit)

lab = load_path(target_path(__file__))
D = torch.float64
R = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D)
REF = torch.log_softmax(torch.zeros(4, dtype=D), -1)
BETA = 0.5
BIAS = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=D)


def kl(lp, other):
    return abs(float((lp.exp() * (lp - other)).sum()))


def probs(lp):
    return "[" + " ".join(f"{x:.3f}" for x in lp.exp().tolist()) + "]"


def part_a():
    print("A. constant reward +1, fixed sampler, 500 exact steps")
    sampler = torch.log_softmax(BIAS, -1)
    print(f"   {'sampler':17s} q  = {probs(sampler)}")
    for name, grad in (("no correction", bandit_gradient), ("score centering", lab.centered_bandit_gradient)):
        theta = REF.clone()
        for _ in range(500):
            theta = theta + 0.5 * grad(theta, torch.ones(4, dtype=D), REF, 0.0, sampler)
        lp = torch.log_softmax(theta, -1)
        print(f"   {name:17s} pi = {probs(lp)}  KL(pi||sampler) = {kl(lp, sampler):.3f}")


def part_b():
    print("B. KL-regularised bandit, 2000 exact steps")
    opt = kl_regularized_optimum(R, REF, BETA)
    print(f"   {'optimum':17s} pi = {probs(opt)}")
    for name, grad, cap in (("no correction", bandit_gradient, None), ("TIS cap 1", bandit_gradient, 1.0),
                            ("centering", lab.centered_bandit_gradient, None),
                            ("centering + TIS 1", lab.centered_bandit_gradient, 1.0)):
        lp = train_bandit(grad, R, REF, BETA, BIAS, cap)
        print(f"   {name:17s} pi = {probs(lp)}  KL(pi||optimum) = {kl(lp, opt):.3f}")


def part_c():
    print("C. cosine with the true gradient at one point")
    theta = torch.tensor([0.0, 0.5, 0.2, -0.2], dtype=D)
    th = theta.clone().requires_grad_(True)
    kl_regularized_value(th, R, REF, BETA).backward()
    print("   bias  no correction  TIS cap 2  centering  centering + TIS 2")
    for scale in (1.0, 3.0, 5.0):
        q = torch.log_softmax(theta + scale * BIAS, -1)
        c = [float(torch.cosine_similarity(g(theta, R, REF, BETA, q, cap), th.grad, dim=0))
             for g, cap in ((bandit_gradient, None), (bandit_gradient, 2.0),
                            (lab.centered_bandit_gradient, None), (lab.centered_bandit_gradient, 2.0))]
        print(f"   x{scale:.0f}    {c[0]:13.3f}  {c[1]:9.3f}  {c[2]:9.3f}  {c[3]:17.3f}")


def part_d():
    print("D. top-k tail model, V = 1000, sampler = trainer logits + 0.3 * noise; error = sum_v |q_hat - q|")
    g = torch.Generator().manual_seed(0)
    base, noise = torch.randn(256, 1000, generator=g, dtype=D), torch.randn(256, 1000, generator=g, dtype=D)
    print("      k   flat: error  head mass   peaked (logits x5): error  head mass")
    for k in (1, 2, 8, 32, 128, 1000):
        (e1, m1), (e5, m5) = (lab.tail_model_error(s * base, s * base + 0.3 * noise, k) for s in (1.0, 5.0))
        print(f"   {k:4d}   {e1:11.3f}  {m1:9.3f}   {e5:26.4f}  {m5:9.4f}")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
