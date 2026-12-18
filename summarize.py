"""Validate the full sweep and report paired results on held-out seeds."""
import json
import math
import sys
from itertools import product
from statistics import mean

modes = ("adam", "trust", "norm", "fixed")
rates = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
data = {}
with open(sys.argv[1]) as source:
    for line in source:
        r = json.loads(line)
        key = r["mode"], r["lr"], r["seed"]
        if key in data:
            raise ValueError(f"Duplicate run {key}")
        data[key] = r["history"]

if set(data) != set(product(modes, rates, range(8))):
    raise ValueError("Expected 4 methods × 6 rates × 8 seeds")
length = len(next(iter(data.values())))
for key, history in data.items():
    if length not in (12, 32) or len(history) != length:
        raise ValueError(f"Incomplete or inconsistent history for {key}")
    for i, (step, reward, seconds) in enumerate(history, 1):
        if step != 32 * i or not 0 <= reward <= 1 or not math.isfinite(seconds):
            raise ValueError(f"Invalid checkpoint for {key}")


def score(mode, lr, seed):
    return mean(row[1] for row in data[mode, lr, seed])


print("method    lr      mean     final   seconds    mean reward by seed (4–7)")
for mode in modes:
    lr = max(rates, key=lambda x: mean(score(mode, x, s) for s in range(4)))
    test = [data[mode, lr, s] for s in range(4, 8)]
    scores = [score(mode, lr, s) for s in range(4, 8)]
    final = mean(h[-1][1] for h in test)
    elapsed = mean(h[-1][2] for h in test)
    print(f"{mode:6} {lr:5}   {mean(scores):7.2%}   {final:7.2%}   {elapsed:7.3f}   ",
          "  ".join(f"{s:.2%}" for s in scores))
