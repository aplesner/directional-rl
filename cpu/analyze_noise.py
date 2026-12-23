"""Select rates on seeds 620-622, then compare methods on seeds 610-612."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

TUNE, EVAL = (620, 621, 622), (610, 611, 612)
ARMS = ("adam rolling length pooled pooled_rolling pooled_length shadow shadow_length").split()
SETTINGS = ("short medium current current12 cap110 cap150 cap200 cap400 length200 length400 "
            "stale reset legacy window256 window384").split()
LARGE = [p + a for p in ("", "pooled_") for a in ("cap200", "length200", "cap400", "length400")]
BOOSTS = ARMS + LARGE
BOOSTS_4096 = [a for a in BOOSTS if "shadow" not in a and "200" not in a]
METHODS = {"settings": SETTINGS, "boost": BOOSTS, "boost4096": BOOSTS_4096}
RATES = {"boost": (.003, .006, .01, .017, .03, .055, .1), "boost4096": (.01, .03, .06, .1),
         "linear": (.003, .01, .03, .1, .3), "settings": (.01, .03, .1), "4096": (.003, .01, .03),
         "rank": (.006, .01, .017, .03, .055)}
CONTRASTS = [("pooled", "adam"), ("rolling", "adam"), ("rolling", "length"),
             ("shadow", "shadow_length"), ("pooled", "shadow"),
             ("pooled_rolling", "pooled"), ("pooled_rolling", "pooled_length")]
BOOST_CONTRASTS = [("pooled", "shadow"), ("rolling", "adam"), ("rolling", "length"), ("cap200", "adam"), ("cap200", "length200"),
                   ("cap400", "adam"), ("cap400", "length400"), ("pooled_rolling", "pooled"),
                   ("pooled_rolling", "pooled_length"), ("pooled_cap200", "pooled"),
                   ("pooled_cap200", "pooled_length200"), ("pooled_cap400", "pooled"),
                   ("pooled_cap400", "pooled_length400")]
FOLDER = Path(__file__).parent


def records(path, ranks=False):
    """Check each run and the pre-intervention checkpoints within each grid."""
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    index, warmup = {}, {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        grid, arm = r["study"], r["method"]
        assert (grid == "rank") == ranks
        if ranks:
            assert r["noise"] == 4 and r["period"] == 0
        level = r["rank"] if ranks else r["noise"]
        key = grid, level, r["period"], arm, r["lr"], r["seed"]
        assert key not in index, key
        assert r["width"] == (4096 if grid in ("4096", "boost4096") else 0), key
        assert r["device"] == "cpu" and isfinite(r["seconds"]) and r["seconds"] > 0, key
        h = r["history"]
        assert len(h) == 12 and all(isfinite(v) and 0 <= v <= 1 for v in h), key
        pooled = arm.startswith("pooled")
        double = pooled or arm.startswith("shadow")
        assert r["samples"] == 256 * 384 * (1 + double), key
        if arm in ("adam", "pooled"):
            assert r["trust"] is None and r["ratio"] == 1, key
        else:
            cap = {"cap110": 1.10, "cap150": 1.50, "cap200": 2, "length200": 2,
                   "cap400": 4, "length400": 4, "legacy": 4}.get(arm.removeprefix("pooled_"), 1.25)
            assert r["trust"] is not None and 0 <= r["trust"] <= 1, key
            assert .99999 <= r["ratio"] <= cap + 1e-5, key
        # The first 32 steps use only Adam. The pooled arms use both batches.
        group = grid, level, pooled, r["lr"], r["seed"]
        assert abs(h[0] - warmup.setdefault(group, h[0])) < 1e-6, key
        index[key] = r
    return index


def load(path=FOLDER / "noise.jsonl"):
    index = records(path)
    conditions = [("linear", n, p) for p in (0, 64) for n in (0, 1, 4)]
    conditions += [("settings", n, 0) for n in (0, 4)] + [("4096", 10, 0)]
    conditions += [("boost", n, 0) for n in (0, 1, 4)] + [("boost4096", 10, 0)]
    expected = {(*c, m, lr, s) for c in conditions for lr in RATES[c[0]]
                for m in METHODS.get(c[0], ARMS) for s in TUNE + EVAL}
    assert set(index) == expected, len(set(index) ^ expected)
    for (study, n, period, arm, lr, seed), r in index.items():
        if period:
            # The first teacher change follows the second evaluation.
            h = index[study, n, 0, arm, lr, seed]["history"]
            assert max(abs(a-b) for a, b in zip(r["history"][:2], h[:2])) < 1e-6
    return index


def replication(index, recorded=FOLDER / "results.jsonl"):
    """Report cross-machine differences without prescribing a particular drift."""
    gaps = {}
    for line in Path(recorded).read_text().splitlines():
        r = json.loads(line)
        key = "linear", r["noise"], r["period"], r["method"], r["lr"], r["seed"]
        if r["width"] == 0 and key in index:
            h = index[key]["history"]
            assert key not in gaps, key
            gaps[key] = max(abs(a - b) for a, b in zip(r["history"], h, strict=True))
    assert len(gaps) == 72
    for tolerance in (4e-7, 1e-6):
        print(f"Original CPU repeats within {tolerance:g} at every checkpoint:",
              sum(x <= tolerance for x in gaps.values()), "of", len(gaps))
    shifts = {"through 0.03": [], "at 0.1": []}
    for (study, *k), r in index.items():
        other = {"boost": "linear", "boost4096": "4096"}.get(study)
        if (other, *k) in index:
            change = 100 * abs(mean(r["history"]) - mean(index[(other, *k)]["history"]))
            shifts["at 0.1" if k[3] == .1 else "through 0.03"].append(change)
    for name, changes in shifts.items():
        print(f"Overlapping grids {name}: max absolute mean reward difference {max(changes):.4f} pp")


def score(index, condition, arm, lr, seeds, final=False):
    runs = [index[(*condition, arm, lr, s)]["history"] for s in seeds]
    return [100 * (h[-1] if final else mean(h)) for h in runs]


def pick(index, condition, arm):
    return max(RATES[condition[0]], key=lambda lr: mean(score(index, condition, arm, lr, TUNE)))


def show(a, b):
    d = [x-y for x, y in zip(a, b)]
    return f"{mean(d):+.2f} [{', '.join(f'{x:+.2f}' for x in d)}]"


def same_rate(index, condition):
    """Compare caps at each common rate. Rates within a seed are dependent."""
    for arm, ref in BOOST_CONTRASTS:
        if "length" not in ref or arm not in METHODS[condition[0]]:
            continue
        means, wins = [], 0
        for lr in RATES[condition[0]]:
            a, b = [score(index, condition, m, lr, EVAL) for m in (arm, ref)]
            means.append(mean(a)-mean(b))
            wins += sum(x > y for x, y in zip(a,b))
            print(f"  {arm} - {ref}, shared lr {lr:g}: {show(a,b)}")
        print(f"  {arm} - {ref}, across rates: {min(means):+.2f} to {max(means):+.2f} pp,"
              f" {wins}/{len(EVAL)*len(means)} seed-rate wins")


def describe(index):
    for c in dict.fromkeys(k[:3] for k in index if k[0] in ("linear", "4096")):
        print("\n", *c)
        best = {m: pick(index, c, m) for m in ARMS}
        base = .03 if c[0] == "linear" else .01
        for m in ARMS:
            print(f"  {m:15} fixed {mean(score(index,c,m,base,EVAL)):6.2f}  tuned {mean(score(index,c,m,best[m],EVAL)):6.2f}"
                  f" final {mean(score(index,c,m,best[m],EVAL,True)):6.2f} lr {best[m]:g}"
                  f"  tuning curve {[round(mean(score(index,c,m,lr,TUNE)),2) for lr in RATES[c[0]]]}"
                  f"  ratio {mean(index[(*c,m,best[m],s)]['ratio'] for s in EVAL):.3f}")
        for a, b in CONTRASTS:
            print(f"  {a} - {b}: fixed {show(score(index,c,a,base,EVAL), score(index,c,b,base,EVAL))}"
                  f"  tuned {show(score(index,c,a,best[a],EVAL), score(index,c,b,best[b],EVAL))}")
        d = [100*(index[(*c,'pooled',best['pooled'],s)]['history'][5] - index[(*c,'adam',best['adam'],s)]['history'][-1]) for s in EVAL]
        print("  equal actions, pooled - adam tuned", round(mean(d), 2), [round(x, 2) for x in d])
    for c in dict.fromkeys(k[:3] for k in index if k[0].startswith("boost")):
        print("\n", *c, "tuned rates")
        arms = METHODS[c[0]]
        best = {m: pick(index, c, m) for m in arms}
        tuned = {m: score(index, c, m, best[m], EVAL) for m in arms}
        for m in arms:
            edge = " (edge of grid)" if best[m] in (RATES[c[0]][0], RATES[c[0]][-1]) else ""
            print(f"  {m:17} {mean(tuned[m]):6.2f} final {mean(score(index,c,m,best[m],EVAL,True)):6.2f} lr {best[m]:g}{edge}")
        for a, b in BOOST_CONTRASTS:
            if a in arms and b in arms:
                print(f"  {a} - {b}: {show(tuned[a], tuned[b])}")
        same_rate(index, c)
    for n in (0, 4):
        c, ref = ("settings", n, 0), ("linear", n, 0)
        rate = pick(index, ref, "rolling")
        print("\n settings, noise", n, "difference from rolling (window 128, cap 1.25, SVD every step)")
        for m in SETTINGS:
            tuned = pick(index, c, m)
            print(f"  {m:10} fixed {show(score(index,c,m,.03,EVAL), score(index,ref,'rolling',.03,EVAL))}"
                  f"  tuned {show(score(index,c,m,tuned,EVAL), score(index,ref,'rolling',rate,EVAL))} lr {tuned:g}")
        for m, control in (("cap200", "length200"), ("cap400", "length400"), ("stale", "reset")):
            print(f"  {m} - {control} fixed {show(score(index,c,m,.03,EVAL), score(index,c,control,.03,EVAL))}"
                  f"  tuned {show(score(index,c,m,pick(index,c,m),EVAL), score(index,c,control,pick(index,c,control),EVAL))}")


def load_ranks(path=FOLDER / "rank.jsonl"):
    """Tuned evaluation scores per teacher rank and method."""
    ranks = (2, 4, 8, 16)
    arms = ("adam", "cap200", "length200", "cap400", "length400")
    index = records(path, ranks=True)
    assert set(index) == {("rank", k, 0, m, lr, s) for k in ranks for m in arms
                          for lr in RATES["rank"] for s in TUNE + EVAL}
    return {k: {m: score(index, ("rank", k, 0), m, pick(index, ("rank", k, 0), m), EVAL) for m in arms} for k in ranks}


def rank_study(path):
    for k, tuned in load_ranks(path).items():
        print(f"\n teacher rank {k}, 4x noise: adam {mean(tuned['adam']):.2f}")
        for a, b in (("cap200", "adam"), ("cap200", "length200"), ("cap400", "adam"), ("cap400", "length400")):
            print(f"  {a} - {b}: {show(tuned[a], tuned[b])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", type=Path, default=FOLDER / "noise.jsonl")
    parser.add_argument("--rank", type=Path, default=FOLDER / "rank.jsonl")
    args = parser.parse_args()
    runs = load(args.noise)
    replication(runs)
    describe(runs)
    rank_study(args.rank)
