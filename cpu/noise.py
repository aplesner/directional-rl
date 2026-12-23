"""Where should a second batch go when gradients are noisy? Three tuning and three
evaluation seeds. Every rate runs on every seed so selection needs no second pass."""
import argparse
from dataclasses import replace
import json

import study
from study import methods

SEEDS = (620, 621, 622, 610, 611, 612)  # The first three select learning rates.
RULE = methods["rolling"]
# name: (how study.run uses the samples, trust rule on the training batches)
ARMS = {
    "adam": ("adam", None),
    "rolling": ("adam", RULE),
    "length": ("adam", methods["length"]),
    "pooled": ("pooled", None),
    "pooled_rolling": ("pooled", RULE),
    "pooled_length": ("pooled", methods["length"]),
    "shadow": ("shadow", None),
    "shadow_length": ("shadow_length", None),
}
# ar0cket1's settings, one change at a time from RULE, on single batches.
SETTINGS = {name: methods[name] for name in (
    "short", "medium", "current", "current12", "cap110", "cap150", "cap200", "cap400",
    "length200", "length400", "stale", "reset", "legacy")}
SETTINGS["window256"] = replace(RULE, window=256)
SETTINGS["window384"] = replace(RULE, window=384)
# Larger boosts with finer or higher rates, on one batch or on both.
BOOSTS = dict(ARMS)
for size in ("cap200", "length200", "cap400", "length400"):
    BOOSTS[size] = ("adam", methods[size])
    BOOSTS["pooled_" + size] = ("pooled", methods[size])


def grid(part):
    if part == "linear":
        for period in (0, 64):
            for noise in (0, 1, 4):
                for lr in (.003, .01, .03, .1, .3):
                    for arm in ARMS:
                        yield 0, noise, period, lr, arm
    elif part == "settings":
        for noise in (0, 4):
            for lr in (.01, .03, .1):
                for arm in SETTINGS:
                    yield 0, noise, 0, lr, arm
    elif part == "boost":
        for noise in (0, 1, 4):
            for lr in (.003, .006, .01, .017, .03, .055, .1):
                for arm in BOOSTS:
                    yield 0, noise, 0, lr, arm
    elif part == "boost4096":
        for lr in (.01, .03, .06, .1):
            for arm in BOOSTS:
                if "shadow" not in arm and "200" not in arm:
                    yield 4096, 10, 0, lr, arm
    else:
        # 10x on these wide matrices has about the same spectral norm relative to
        # the gradient as 4x on the 96 x 16 linear policy.
        for lr in (.003, .01, .03):
            for arm in ARMS:
                yield int(part), 10, 0, lr, arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", choices=("linear", "settings", "4096", "boost", "boost4096", "rank"))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if args.grid == "rank":
        # Does the large boost need a teacher whose rank matches its eight directions?
        jobs = [(s, rank, lr, arm) for s in SEEDS for rank in (2, 4, 8, 16)
                for lr in (.006, .01, .017, .03, .055)
                for arm in ("adam", "cap200", "length200", "cap400", "length400")]
        for seed, rank, lr, arm in jobs[args.part::args.parts]:
            r = study.run(seed, 0, "adam", 4, 0, lr, BOOSTS[arm][1], rank)
            r.update(study="rank", method=arm, rank=rank)
            print(json.dumps(r, allow_nan=False), flush=True)
        return
    jobs = [(s, *g) for s in SEEDS for g in grid(args.grid)]
    for seed, width, noise, period, lr, arm in jobs[args.part::args.parts]:
        method, config = BOOSTS.get(arm) or ("adam", SETTINGS[arm])
        r = study.run(seed, width, method, noise, period, lr, config)
        r.update(study=args.grid, method=arm)
        print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
