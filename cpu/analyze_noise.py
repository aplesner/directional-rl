"""Select rates on seeds 620-622, then compare methods on seeds 610-612."""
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
         "linear": (.003, .01, .03, .1, .3), "settings": (.01, .03, .1), "4096": (.003, .01, .03)}
CONTRASTS = [("pooled", "adam"), ("rolling", "adam"), ("rolling", "length"),
             ("shadow", "shadow_length"), ("shadow", "pooled"),
             ("pooled_rolling", "pooled"), ("pooled_rolling", "pooled_length")]
BOOST_CONTRASTS = [("rolling", "adam"), ("rolling", "length"), ("cap200", "adam"), ("cap200", "length200"),
                   ("cap400", "adam"), ("cap400", "length400"), ("pooled_rolling", "pooled"),
                   ("pooled_rolling", "pooled_length"), ("pooled_cap200", "pooled"),
                   ("pooled_cap200", "pooled_length200"), ("pooled_cap400", "pooled"),
                   ("pooled_cap400", "pooled_length400")]
FOLDER = Path(__file__).parent


def load(path=FOLDER / "noise.jsonl", recorded=FOLDER / "results.jsonl"):
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = r["study"], r["noise"], r["period"], r["method"], r["lr"], r["seed"]
        assert key not in index, key
        assert len(r["history"]) == 12 and all(isfinite(v) and 0 <= v <= 1 for v in r["history"])
        double = r["method"].startswith(("pooled", "shadow"))
        assert r["samples"] == 256 * 384 * (1 + double), key
        index[key] = r
    conditions = [("linear", n, p) for p in (0, 64) for n in (0, 1, 4)]
    conditions += [("settings", n, 0) for n in (0, 4)] + [("4096", 10, 0)]
    conditions += [("boost", n, 0) for n in (0, 1, 4)] + [("boost4096", 10, 0)]
    expected = {(*c, m, lr, s) for c in conditions for lr in RATES[c[0]]
                for m in METHODS.get(c[0], ARMS) for s in TUNE + EVAL}
    assert set(index) == expected, len(set(index) ^ expected)
    # Overlapping grids ran on different machines. Rounding can flip a sampled action, which
    # shifts mean reward by up to 0.04 points, or 0.46 at the highest rate.
    for (study, *k), r in index.items():
        other = {"boost": "linear", "boost4096": "4096"}.get(study)
        if (other, *k) in index:
            h = index[(other, *k)]["history"]
            assert abs(r["history"][0] - h[0]) < 1e-6 and abs(mean(r["history"]) - mean(h)) < (5e-3 if k[3] == .1 else 5e-4), (study, *k)
    # The shared arms must reproduce the earlier cluster runs at the original rate. In one
    # of the 72, rounding differences between machines flip a sampled action after step 192.
    n, drifted = 0, []
    for line in Path(recorded).read_text().splitlines():
        r = json.loads(line)
        k = "linear", r["noise"], r["period"], r["method"], r["lr"], r["seed"]
        if r["width"] == 0 and k in index:
            gap = [abs(a-b) for a, b in zip(r["history"], index[k]["history"])]
            assert max(gap[:6]) < 1e-6 and max(gap) < 1e-3, k
            if max(gap) > 1e-6:
                drifted.append(k)
            n += 1
    assert n == 72 and drifted == [("linear", 1, 64, "rolling", .03, 610)], (n, drifted)
    return index


def score(index, condition, arm, lr, seeds, final=False):
    runs = [index[(*condition, arm, lr, s)]["history"] for s in seeds]
    return [100 * (h[-1] if final else mean(h)) for h in runs]


def pick(index, condition, arm):
    return max(RATES[condition[0]], key=lambda lr: mean(score(index, condition, arm, lr, TUNE)))


def show(a, b):
    d = [x-y for x, y in zip(a, b)]
    return f"{mean(d):+.2f} [{', '.join(f'{x:+.2f}' for x in d)}]"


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
    for n in (0, 4):
        c, ref = ("settings", n, 0), ("linear", n, 0)
        rate = pick(index, ref, "rolling")
        print("\n settings, noise", n, "difference from rolling (window 128, cap 1.25, SVD every step)")
        for m in SETTINGS:
            tuned = pick(index, c, m)
            print(f"  {m:10} fixed {show(score(index,c,m,.03,EVAL), score(index,ref,'rolling',.03,EVAL))}"
                  f"  tuned {show(score(index,c,m,tuned,EVAL), score(index,ref,'rolling',rate,EVAL))} lr {tuned:g}")
        for m, control in (("cap200", "length200"), ("cap400", "length400")):
            print(f"  {m} - {control} fixed {show(score(index,c,m,.03,EVAL), score(index,c,control,.03,EVAL))}"
                  f"  tuned {show(score(index,c,m,pick(index,c,m),EVAL), score(index,c,control,pick(index,c,control),EVAL))}")


def load_ranks(path=FOLDER / "rank.jsonl"):
    """Tuned evaluation scores per teacher rank and method."""
    ranks, rates = (2, 4, 8, 16), (.006, .01, .017, .03, .055)
    arms = ("adam", "cap200", "length200", "cap400", "length400")
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = ("rank", r["rank"], 0, r["method"], r["lr"], r["seed"])
        assert key not in index and r["noise"] == 4 and len(r["history"]) == 12, key
        index[key] = r
    assert set(index) == {("rank", k, 0, m, lr, s) for k in ranks for m in arms for lr in rates for s in TUNE + EVAL}
    RATES["rank"] = rates
    return {k: {m: score(index, ("rank", k, 0), m, pick(index, ("rank", k, 0), m), EVAL) for m in arms} for k in ranks}


def rank_study():
    for k, tuned in load_ranks().items():
        print(f"\n teacher rank {k}, 4x noise: adam {mean(tuned['adam']):.2f}")
        for a, b in (("cap200", "adam"), ("cap200", "length200"), ("cap400", "adam"), ("cap400", "length400")):
            print(f"  {a} - {b}: {show(tuned[a], tuned[b])}")


if __name__ == "__main__":
    describe(load())
    rank_study()
