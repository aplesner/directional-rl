"""Paired CPU controls for the linear policy. One seed per invocation."""
import argparse
from copy import copy
import json
import math
from statistics import mean
import sys

import torch

from study import Layer, Policy, SEEDS, STEPS, disturb, methods
from rolling import modes, project

LR = .03
# "shared" shares the noise draw, never the action samples.
CONDITIONS = (("independent", 0), ("independent", 1), ("independent", 4),
              ("shared", 1), ("shared", 4), ("sparse", 0))
ARMS = ("pooled", "shadow", "trust", "uniform", "rank")
ONLINE = ("online_trust", "online_rank")
STRESS = (("independent", 4), ("shared", 4), ("sparse", 0))


def gradients(policy, kind, mask_rng):
    if kind != "sparse":
        return policy.gradients()[0]
    # Keep one success in 16 on average, with inverse probability weighting.
    # This changes the feedback, not the clean held-out evaluation.
    x = policy._normal(policy.batch, policy.dim)
    p = policy._forward(x)[0]
    a = (p / torch.empty_like(p).exponential_(generator=policy.rng)).argmax(1, keepdim=True)
    valid = torch.rand(a.shape, generator=mask_rng) < 1 / 16
    reward = 16. * ((a == policy._labels(x)) & valid).float()
    score = (-p).scatter_add_(1, a, torch.ones_like(reward))
    return x.T @ (score * (reward - 1 / policy.actions)) / policy.batch


def noisy_pair(a, b, level, kind, rng_a, rng_b):
    # With matching generator states the standard Gaussian draws coincide.
    # Each stream always sets the scale using its own gradient norm.
    if kind == "shared":
        rng_b.set_state(rng_a.get_state())
    return disturb(a, level, rng_a), disturb(b, level, rng_b)


def turn(step, target):
    """Unit vectors along Adam and perpendicular to it, and the turn in radians."""
    axis = step.double() / step.double().norm()
    vector = target.double()
    parallel = (axis * vector).sum()
    transverse = vector - parallel * axis
    size = transverse.norm()
    assert parallel > 0
    if size <= 1e-12 * vector.norm():
        return axis, torch.zeros_like(axis), 0.
    return axis, transverse / size, math.atan2(size.item(), parallel.item())


def rotate(axis, transverse, angle, radius):
    if angle and not transverse.any():
        raise ValueError("Cannot replay a nonzero angle without a transverse direction")
    return ((math.cos(angle) * axis + math.sin(angle) * transverse) * radius).float()


def spectral_target(step, basis, method):
    u, v = basis
    weights = torch.ones(8) if method == "uniform" else torch.arange(8, 0, -1) / 8.
    # Offline, only the transverse direction matters. Online, use a 4x cap.
    gain = 3. if method == "online_rank" else 1.
    return step + (u * (gain * weights * project(step, u, v))) @ v.T


@torch.no_grad()
def train(seed, kind, level, period, arm, lengths, angles):
    """Run Adam first, then trust, then the two controls with paired step geometry."""
    assert arm in ARMS + ONLINE and (kind, level) in CONDITIONS
    a = Policy(seed, 0, "cpu")
    b = copy(a)
    b.rng = torch.Generator().manual_seed(seed + 2_000_000)
    rand_a, rand_b, teachers, mask_a, mask_b = [
        torch.Generator().manual_seed(seed + offset * 1_000_000) for offset in range(3, 8)
    ]
    w = a.weights[0]
    adam = Layer(w, None)
    if arm in ("shadow", "trust", "online_trust"):
        rule = Layer(w, methods["rolling" if arm == "shadow" else "cap400"])
    history, norms, turns, local_errors = [], [], [], []
    for t in range(1, STEPS + 1):
        if period and t > 1 and (t - 1) % period == 0:
            a.teacher = b.teacher = torch.randn(96, 8, generator=teachers) @ torch.randn(8, 16, generator=teachers)
            a.labels = a._labels(a.valid)
        x, y = noisy_pair(gradients(a, kind, mask_a), gradients(b, kind, mask_b),
                          level, kind, rand_a, rand_b)
        if arm == "shadow":
            # As in study.run, score the previous auxiliary batches only.
            pos = rule.pos
            step, _ = rule.update(t, x)
            rule.hist[pos].copy_(y)
        else:
            g = (x + y) * .5
            if arm in ("uniform", "rank", "online_rank") and t > 32:
                basis = modes(adam.m)
            plain, _ = adam.update(t, g)
            if arm in ("trust", "online_trust"):
                target, _ = rule.update(t, g)
            if arm == "pooled" or t <= 32:
                step = plain
            else:
                if arm in ("uniform", "rank", "online_rank"):
                    target = spectral_target(plain, basis, arm)
                axis, tangent, angle = turn(plain, target)
                if arm in ("uniform", "rank"):
                    angle = angles[t - 33]
                radius = plain.double().norm().item() if arm in ONLINE else lengths[t - 1]
                step = rotate(axis, tangent, angle, radius)
                if arm in ONLINE:
                    local_errors.append(abs(step.double().norm().item() / radius - 1))
                # Measure the realized angle after float32 rounding.
                turns.append(turn(plain, step)[2])
        norms.append(step.double().norm().item())
        w.add_(step, alpha=LR)
        if t % 32 == 0:
            history.append(a.reward().item())
    locked = arm in ("trust", "uniform", "rank")
    norm_error = max(abs(n / r - 1) for n, r in zip(norms, lengths, strict=True)) if locked else None
    if arm in ONLINE:
        norm_error = max(local_errors)
    angle_error = (max(abs(x - y) for x, y in zip(turns, angles, strict=True))
                   if arm in ("uniform", "rank") else None)
    record = dict(seed=seed, kind=kind, noise=level, period=period, method=arm, lr=LR,
                  samples=512 * STEPS, device="cpu", torch=str(torch.__version__), history=history,
                  mean_turn_deg=math.degrees(mean(turns)) if turns else None,
                  max_relative_norm_error=norm_error, max_angle_error_rad=angle_error)
    return record, norms, turns


def experiment(seed, kind, level, period):
    lengths, angles = None, None
    for arm in ARMS:
        row, norms, turns = train(seed, kind, level, period, arm, lengths, angles)
        if arm == "pooled":
            lengths = norms
        if arm == "trust":
            angles = turns
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--online", action="store_true", help="Run the separate online sensitivity check")
    args = parser.parse_args()
    if args.online:
        for kind, level in STRESS:
            for arm in ONLINE:
                record, _, _ = train(args.seed, kind, level, 0, arm, None, None)
                print(json.dumps(record, allow_nan=False), flush=True)
        sys.exit(0)
    for period in (0, 64):
        for kind, level in CONDITIONS:
            for record in experiment(args.seed, kind, level, period):
                print(json.dumps(record, allow_nan=False), flush=True)
