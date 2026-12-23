"""Validate the three transformer studies and check sensitivity to rate and training budget."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

TUNE, EVAL = (0, 1, 2), (10, 11, 12)
CONFIRM, FRESH = ("adam", "rolling", "length", "stale"), range(20, 28)
RATES = (3e-6, 1e-5, 3e-5, 6e-5)
LARGE_RATES = (1e-5, 1.5e-5, 2e-5, 3e-5)
ARMS = ("adam rolling length cap200 length200 cap400 length400 legacy short current stale window256").split()
CONTRASTS = [("rolling", "adam"), ("rolling", "legacy"), ("rolling", "length"), ("cap200", "length200"),
             ("cap400", "length400"), ("cap400", "rolling"), ("rolling", "short"), ("window256", "rolling"),
             ("rolling", "current"), ("rolling", "stale")]


def records(path, *, report_starts=False):
    """Check that each width/seed pair used a shared pretrained starting point."""
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    starts = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        history = r["history"]
        assert r["layers"] == 4 and r["steps"] == 512
        assert len(history) == 17 and all(isfinite(v) and 0 <= v <= 1 for v in history)
        assert history[0] >= .2 and 0 < r["pretrain_steps"] <= 20000 and r["pretrain_steps"] % 10 == 0
        key = r["d"], r["seed"]
        start = r["pretrain_steps"], history[0]
        first = starts.setdefault(key, start)
        assert first == start, ("inconsistent pretraining", key)
        yield r
    if report_starts:
        for d in sorted({k[0] for k in starts}):
            for seeds in (TUNE, EVAL, FRESH):
                group = [starts[d, s] for s in seeds if (d, s) in starts]
                if group:
                    steps, reward = zip(*group)
                    print(f"width {d}, seeds {seeds[0]}-{seeds[-1]} before RL:"
                          f" {mean(steps):g} supervised updates, {100*mean(reward):.2f}% reward")


def load(path, sizes=(256, 512), *, report_starts=False):
    index = {}
    for r in records(path, report_starts=report_starts):
        key = r["d"], r["batch"], r["arm"], r["lr"], r["seed"]
        assert key not in index, key
        index[key] = r
    expected = {(d, b, a, lr, s) for d in sizes for lr in RATES for s in TUNE + EVAL
                for b, arms in ((64, ARMS), (512, ARMS), (128, ["adam"]), (1024, ["adam"])) for a in arms}
    assert set(index) == expected, len(set(index) ^ expected)
    return index


def score(index, d, b, arm, lr, seeds, final=False):
    # The first entry precedes training and is identical for every arm.
    runs = [index[d, b, arm, lr, s]["history"][1:] for s in seeds]
    return [100 * (h[-1] if final else mean(h)) for h in runs]


def pick(index, d, b, arm):
    return max(RATES, key=lambda lr: mean(score(index, d, b, arm, lr, TUNE)))


def difference(x, y):
    d = [a-b for a, b in zip(x, y)]
    return f"{mean(d):+6.2f} [{', '.join(f'{v:+.2f}' for v in d)}]"


def describe(index):
    for d in sorted({k[0] for k in index}):
        for b in sorted({k[1] for k in index}):
            arms = [a for a in ARMS if (d, b, a, RATES[0], 0) in index]
            best = {a: pick(index, d, b, a) for a in arms}
            tuned = {a: score(index, d, b, a, best[a], EVAL) for a in arms}
            print(f"\nwidth {d}, {index[d, b, 'adam', RATES[0], 0]['params']:,} weights, {b} samples per update")
            for a in arms:
                runs = [index[d, b, a, best[a], s] for s in EVAL]
                ratio = mean(v[1] for r in runs for v in r["stats"]) if runs[0]["stats"] else 1
                print(f"  {a:10} mean {mean(tuned[a]):6.2f} final {mean(score(index, d, b, a, best[a], EVAL, True)):6.2f}"
                      f" lr {best[a]:g} step ratio {ratio:.3f} s {mean(r['seconds'] for r in runs):.0f}"
                      f"  tuning {[round(mean(score(index, d, b, a, lr, TUNE)), 1) for lr in RATES]}")
            for x, y in CONTRASTS if len(arms) > 1 else []:
                print(f"  {x} - {y}: tuned {difference(tuned[x], tuned[y])}"
                      f"  at Adam's rate {difference(*(score(index, d, b, m, best['adam'], EVAL) for m in (x, y)))}")
            # A common number of completions, keeping rates selected for the full horizon.
            updates = 32768 // b
            endpoint = [100 * index[d, b, "adam", best["adam"], s]["history"][updates // 32] for s in EVAL]
            print(f"  Adam after 32,768 completions ({updates} updates): {mean(endpoint):.2f}%")
            if "cap400" in arms:
                for lr in RATES:
                    pair = ("cap400", "length400")
                    gap = difference(*(score(index, d, b, m, lr, EVAL) for m in pair))
                    final = difference(*(score(index, d, b, m, lr, EVAL, True) for m in pair))
                    print(f"  cap400 - length400 at {lr:g}: mean {gap}, final {final}")


def load_confirmation(path, *, report_starts=False):
    """Eight fresh seeds at the rate selected above. Primary: rolling against adam and length at 12.6M."""
    index = {}
    for r in records(path, report_starts=report_starts):
        key = r["d"], r["arm"], r["seed"]
        assert key not in index and (r["lr"], r["batch"], r["steps"]) == (3e-5, 512, 512), key
        index[key] = r["history"]
    assert set(index) == {(d, a, s) for d in (256, 512) for a in CONFIRM for s in FRESH}
    return index


def confirm(index):
    for d in (512, 256):
        print(f"\nconfirmation, width {d}, seeds 20-27, 512 samples per update")
        for a in CONFIRM:
            print(f"  {a:8} mean {100*mean(mean(index[d, a, s][1:]) for s in FRESH):.2f}"
                  f" final {100*mean(index[d, a, s][-1] for s in FRESH):.2f}")
        for x, y in (("rolling", "adam"), ("rolling", "length"), ("length", "adam"), ("stale", "adam")):
            for name, f in (("mean", lambda h: mean(h[1:])), ("final", lambda h: h[-1])):
                v = [100 * (f(index[d, x, s]) - f(index[d, y, s])) for s in FRESH]
                half = 2.365 * stdev(v) / 8**.5
                print(f"  {x} - {y} {name:5} {mean(v):+.2f} [{mean(v)-half:+.2f}, {mean(v)+half:+.2f}]"
                      f" ahead on {sum(i > 0 for i in v)}/8")


def load_large(path, *, report_starts=False):
    """50M weights, 512 samples: six arms on seeds 10-12, four on 20-27, and two finer rates for three arms."""
    index = {}
    for r in records(path, report_starts=report_starts):
        key = r["arm"], r["lr"], r["seed"]
        assert key not in index and (r["d"], r["batch"], r["steps"]) == (1024, 512, 512), key
        index[key] = r["history"]
    three = ("adam", "length", "rolling")
    grid = [((1e-5, 3e-5), EVAL, (*three, "length400", "cap400", "stale")),
            ((1e-5, 3e-5), FRESH, (*three, "length400")), ((1.5e-5, 2e-5), (*EVAL, *FRESH), three)]
    assert set(index) == {(a, lr, s) for rates, seeds, arms in grid for lr in rates for s in seeds for a in arms}
    return index


def large_score(index, arm, lr, seeds=FRESH, *, checkpoints=slice(1, None)):
    return [100 * mean(index[arm, lr, s][checkpoints]) for s in seeds]


def large_pick(index, arm):
    return max(LARGE_RATES, key=lambda lr: mean(large_score(index, arm, lr, EVAL)))


def interval(x, y):
    v = [a - b for a, b in zip(x, y, strict=True)]
    assert len(v) == 8
    half = 2.365 * stdev(v) / 8**.5
    return mean(v), mean(v) - half, mean(v) + half, sum(i > 0 for i in v)


def describe_large(index):
    print("\n50M weights, 512 samples per update")
    show = lambda name, x, y: print("  {}: {:+.2f} [{:+.2f}, {:+.2f}] ahead on {}/8".format(name, *interval(x, y)))
    for a in ("adam", "length", "rolling"):
        print(f"  {a:8} rate {large_pick(index, a):g}  seeds 10-12", *(f"{mean(large_score(index, a, lr, EVAL)):.2f}" for lr in LARGE_RATES),
              " seeds 20-27", *(f"{mean(large_score(index, a, lr)):.2f}" for lr in LARGE_RATES))
        lo, hi = (large_score(index, a, lr, EVAL) for lr in (1.5e-5, 2e-5))
        margin = [x - y for x, y in zip(hi, lo, strict=True)]
        print(f"    tuning margin 2e-5 minus 1.5e-5: {mean(margin):+.3f} {[round(x, 3) for x in margin]}")
    for lr in LARGE_RATES:
        for x, y in (("rolling", "length"), ("rolling", "adam"), ("length", "adam")):
            show(f"rate {lr:g} {x} - {y}", large_score(index, x, lr), large_score(index, y, lr))
        if lr not in (1e-5, 3e-5):
            continue
        show(f"rate {lr:g} length400 - adam", large_score(index, "length400", lr), large_score(index, "adam", lr))
        for x, y in (("cap400", "length400"), ("stale", "adam")):
            print(f"  rate {lr:g} {x} - {y}, seeds 10-12: {difference(large_score(index, x, lr, EVAL), large_score(index, y, lr, EVAL))}")
    tuned = {a: large_score(index, a, large_pick(index, a)) for a in ("adam", "length", "rolling")}
    show("tuned rolling - adam", tuned["rolling"], tuned["adam"])
    show("tuned rolling - length", tuned["rolling"], tuned["length"])
    show("length400 at 1e-5 - tuned adam", large_score(index, "length400", 1e-5), tuned["adam"])
    show("rolling at 1.5e-5 - tuned adam", large_score(index, "rolling", 1.5e-5), tuned["adam"])
    for label, checkpoints in (("steps 32-256", slice(1, 9)), ("steps 288-512", slice(9, 17)),
                               ("final", slice(16, 17))):
        x, y = (large_score(index, a, 2e-5, checkpoints=checkpoints) for a in ("rolling", "adam"))
        show(f"rate 2e-5 rolling - adam, {label}", x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path(__file__).with_name("results.jsonl"))
    describe(load(parser.parse_args().path, report_starts=True))
    confirm(load_confirmation(Path(__file__).with_name("confirm.jsonl"), report_starts=True))
    describe_large(load_large(Path(__file__).with_name("large.jsonl"), report_starts=True))
