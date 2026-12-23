"""Select rates on seeds 0-2, then compare update rules on seeds 10-12."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

TUNE, EVAL = (0, 1, 2), (10, 11, 12)
CONFIRM, FRESH = ("adam", "rolling", "length", "stale"), range(20, 28)
RATES = (3e-6, 1e-5, 3e-5, 6e-5)
ARMS = ("adam rolling length cap200 length200 cap400 length400 legacy short current stale window256").split()
CONTRASTS = [("rolling", "adam"), ("rolling", "legacy"), ("rolling", "length"), ("cap200", "length200"),
             ("cap400", "length400"), ("cap400", "rolling"), ("rolling", "short"), ("window256", "rolling"),
             ("rolling", "current"), ("rolling", "stale")]


def load(path, sizes=(256, 512)):
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = r["d"], r["batch"], r["arm"], r["lr"], r["seed"]
        assert key not in index, key
        assert len(r["history"]) == r["steps"] // 32 + 1 and all(isfinite(v) and 0 <= v <= 1 for v in r["history"])
        index[key] = r
    expected = {(d, b, a, lr, s) for d in sizes for lr in RATES for s in TUNE + EVAL
                for b, arms in ((64, ARMS), (512, ARMS), (128, ["adam"]), (1024, ["adam"])) for a in arms}
    assert set(index) == expected, len(set(index) ^ expected)
    for (d, b, a, lr, s), r in index.items():
        assert r["history"][0] == index[d, 64, "adam", lr, s]["history"][0], "different starting policy"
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


def load_confirmation(path):
    """Eight fresh seeds at the rate selected above. Primary: rolling against adam and length at 12.6M."""
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = r["d"], r["arm"], r["seed"]
        assert key not in index and (r["lr"], r["batch"], r["steps"]) == (3e-5, 512, 512), key
        assert len(r["history"]) == 17 and all(isfinite(v) and 0 <= v <= 1 for v in r["history"])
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path(__file__).with_name("results.jsonl"))
    describe(load(parser.parse_args().path))
    confirm(load_confirmation(Path(__file__).with_name("confirm.jsonl")))
