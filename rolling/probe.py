"""Measure selection effects and contamination on identical Adam trajectories."""
import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path

import torch

from policy import Policy
from rolling import Layer, modes, project


def trust(z):
    return (z.mean(0).relu() / (z.square().mean(0).sqrt() + 1e-12)).clamp_max(1)


def gap(score, target):
    """Top four minus bottom four, splitting boundary ties equally."""
    signs = (target > 0).float()
    boundary = score.sort().values[3]
    below, equal = (score < boundary).float(), (score == boundary).float()
    bottom = below + equal * ((4 - below.sum()) / equal.sum())
    return ((1 - 2 * bottom) * signs).sum() / 4


def stream(policy, seed):
    # Share teacher, parameters and contexts for evaluation but no samples.
    other = copy(policy)
    other.rng = torch.Generator().manual_seed(seed)
    return other


@torch.no_grad()
def probe(seed, width):
    policy = Policy(seed, width, 'cpu')
    shadow = stream(policy, seed + 2_000_000)
    holdout = stream(policy, seed + 3_000_000)
    layers = [Layer(w, None) for w in policy.weights]
    history = [w.new_empty(2, 128, *w.shape) for w in policy.weights]
    rows = defaultdict(list)
    checkpoints = []
    lr = .01 if width else .03
    for i in range(384):
        train, independent = policy.gradients(), shadow.gradients()
        # First evaluate with 128 complete past batches. Never update on
        # shadow or holdout gradients. Probe every eighth step to reduce cost.
        sample = i >= 128 and i % 8 == 0
        if sample:
            test = holdout.gradients()
        for j, (layer, w, ring, g, s) in enumerate(zip(
                layers, policy.weights, history, train, independent, strict=True)):
            if sample:
                u, v = modes(layer.m)
                p = project(ring.flatten(0, 1), u, v).reshape(2, 128, 8)
                p = p.roll(-(i % 128), dims=1)
                now, fresh = project(g, u, v), project(test[j], u, v)
                for n in (12, 48, 128):
                    z = p[0, -n:]
                    scores = {
                        "inclusive": trust(torch.cat([z[1:], now[None]])),
                        "lagged": trust(z),
                        "shadow": trust(p[1, -n:]),
                    }
                    for source, score in scores.items():
                        rows[(n, source)].append(torch.stack([
                            score.mean(), gap(score, now), gap(score, fresh)
                        ]))
            ring[0, i % 128].copy_(g)
            ring[1, i % 128].copy_(s)
            step, _ = layer.update(i + 1, g)
            w.add_(step, alpha=lr)
        if (i + 1) % 32 == 0:
            checkpoints.append(policy.reward().item())
    path = Path(__file__).parent / (f"pilot-{width}.jsonl" if width else "cpu-0.jsonl")
    with path.open() as f:
        ref = next(r for r in map(json.loads, f) if r["seed"] == seed and r["method"] == "adam")
    torch.testing.assert_close(torch.tensor(checkpoints), torch.tensor(ref["history"]),
                               atol=1e-6, rtol=0)
    for (n, source), items in rows.items():
        assert len(items) == 32 * len(layers)
        means = torch.stack(items).mean(0).tolist()
        yield dict(width=width, seed=seed, window=n, source=source,
                   score=means[0], incoming=means[1], heldout=means[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=[0, 4096, 8192])
    width = parser.parse_args().width
    for seed in range(410, 414) if width else range(200, 212):
        for row in probe(seed, width):
            print(json.dumps(row, allow_nan=False), flush=True)
