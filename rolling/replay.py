"""Replay a step-length schedule on CPU using existing paired pilot seeds."""
import json
import statistics
import time
from pathlib import Path

import torch

from policy import Policy
from rolling import Layer

HERE = Path(__file__).resolve().parent


def read(name, method):
    rows = (json.loads(line) for line in (HERE / name).read_text().splitlines())
    return {r["seed"]: r for r in rows if r["method"] == method}


def schedule(width):
    # The 2x length control is summarized across both matrices per 32-step block.
    source = read(f"cuda-{width}.jsonl", "length200")
    assert set(source) == set(range(500, 508))
    return [statistics.mean(r["stats"][i][1] for r in source.values()) for i in range(11)]


@torch.no_grad()
def replay(width, seed, multipliers):
    model = Policy(seed, width, "cpu")
    layers = [Layer(w, None) for w in model.weights]
    history = []
    model.reward().item()
    start = time.perf_counter()
    for block, factor in enumerate([1.] + multipliers):
        for t in range(32 * block + 1, 32 * block + 33):
            grads = model.gradients()
            for w, layer, g in zip(model.weights, layers, grads, strict=True):
                step, _ = layer.update(t, g)
                w.add_(step, alpha=.01 * factor)
        history.append(model.reward().item())
    return history, time.perf_counter() - start


if __name__ == "__main__":
    for width in [4096, 8192]:
        baseline = read(f"pilot-{width}.jsonl", "adam")
        assert set(baseline) == set(range(410, 414))
        factors = schedule(width)
        arms = [("replay", factors), ("flat", [statistics.mean(factors)] * 11)]
        for seed in sorted(baseline):
            for method, multipliers in (arms if seed % 2 else arms[::-1]):
                history, seconds = replay(width, seed, multipliers)
                assert abs(history[0] - baseline[seed]["history"][0]) < 1e-6
                print(json.dumps(dict(width=width, seed=seed, method=method,
                                      history=history, seconds=seconds,
                                      multipliers=multipliers), allow_nan=False), flush=True)
