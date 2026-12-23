"""Three-seed CPU experiments. Run from a checkout with the rolling data."""
import argparse
from copy import copy
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rolling"))
from policy import Policy
from replay import schedule
from rolling import Layer, methods

SEEDS = (610, 611, 612)
NEURAL = ("adam", "pooled", "rolling", "shadow", "shadow_length",
          "adaptive", "cosine", "replay", "flat")
NOISE = ("adam", "rolling", "shadow", "shadow_length", "adaptive")
STEPS = 384


def variants(seed, width):
    if width:
        # Spread the expensive trust methods across separate workers.
        for method in NEURAL:
            yield seed, width, method, 0, 0
    else:
        for period in (0, 64):
            for noise in (0, 1, 4):
                for method in NOISE:
                    yield seed, width, method, noise, period


def disturb(g, level, rng):
    if not level:
        return g
    # Conditional expected squared noise norm = level^2 * squared gradient norm.
    return g + torch.randn(g.shape, generator=rng) * (level * g.norm() / math.sqrt(g.numel()))


def multiplier(method, t, alignment, factors):
    if t <= 32:
        return 1.
    if method == "adaptive":
        return 1. + min(.30, 2. * max(0., alignment))
    if method == "cosine":
        return 1. + .30 * math.cos(math.pi * (t - 33) / (STEPS - 33))
    if method == "replay":
        return factors[(t-33)//32]
    if method == "flat":
        return statistics.mean(factors)
    return 1.


@torch.no_grad()
def run(seed, width, method, noise=0, period=0, lr=None, config=None, rank=None):
    """config optionally applies a trust rule to the method's training batches."""
    assert method in NEURAL
    assert config is None or method in ("adam", "pooled")
    main = Policy(seed, width, "cpu")
    if rank:
        # Redraw the linear teacher at another rank. Contexts and action noise are unchanged.
        draw = torch.Generator().manual_seed(seed + 6_000_000)
        main.teacher = torch.randn(96, rank, generator=draw) @ torch.randn(rank, 16, generator=draw)
        main.labels = main._labels(main.valid)
    # Same parameters and task, separate contexts and action draws.
    second = copy(main)
    second.rng = torch.Generator().manual_seed(seed + 2_000_000)
    use_second = method in ("pooled", "shadow", "shadow_length")
    rng_a, rng_b, changes = [torch.Generator().manual_seed(seed + i * 1_000_000)
                             for i in (3, 4, 5)]
    if lr is None:
        lr = .01 if width else .03
    factors = schedule(width) if method in ("replay", "flat") else None
    rule = {"shadow": "rolling", "shadow_length": "length",
            "rolling": "rolling"}.get(method, "adam")
    layers = [Layer(w, config or methods[rule]) for w in main.weights]
    history, ratios, trust, alignment = [], [], [], 0.
    main.reward().item()
    start = time.perf_counter()
    for t in range(1, STEPS+1):
        if period and t > 1 and (t-1) % period == 0:
            # Switch before drawing the next minibatch. Keep the optimizer state.
            main.teacher = second.teacher = (
                torch.randn(96, 8, generator=changes) @ torch.randn(8, 16, generator=changes)
            )
            main.labels = main._labels(main.valid)
        scale = multiplier(method, t, alignment, factors)
        grads = main.gradients()
        aux = second.gradients() if use_second else [None] * len(grads)
        dots = []
        for w, layer, raw, extra in zip(main.weights, layers, grads, aux, strict=True):
            g = disturb(raw, noise, rng_a)
            if extra is not None:
                extra = disturb(extra, noise, rng_b)
            if method == "pooled":
                g = (g + extra) * .5
            if method == "adaptive":
                dots.append(torch.nn.functional.cosine_similarity(
                    layer.m.flatten(), g.flatten(), dim=0).item())
            # Layer.update scores only past observations and writes g to the ring
            # after scoring. Replace that slot before the next update in shadow arms.
            if method in ("shadow", "shadow_length"):
                slot = layer.pos
            step, stats = layer.update(t, g)
            if method in ("shadow", "shadow_length"):
                layer.hist[slot].copy_(extra)
            if t > 32:
                ratios.append(stats[1].item() if stats is not None else scale)
                if stats is not None:
                    trust.append(stats[0].item())
            w.add_(step, alpha=lr * scale)
        if dots:
            alignment = .90 * alignment + .10 * statistics.mean(dots)
        if t % 32 == 0:
            history.append(main.reward().item())
    elapsed = time.perf_counter() - start
    return dict(study="neural" if width else "noise", seed=seed, width=width,
                method=method, noise=noise, period=period, lr=lr, history=history,
                samples=main.batch * STEPS * (1 + int(use_second)), device="cpu",
                seconds=elapsed, ratio=statistics.mean(ratios),
                trust=statistics.mean(trust) if trust else None, torch=str(torch.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--width", type=int, required=True, choices=(0,4096,8192))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.part < args.parts
    for args_ in list(variants(args.seed, args.width))[args.part::args.parts]:
        print(json.dumps(run(*args_), allow_nan=False), flush=True)
