"""Analyze the three paired CPU seeds and cross-check overlapping earlier trials."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (610, 611, 612)
ARMS = ("pooled", "shadow", "trust", "uniform", "rank")
CASES = (("independent", 0), ("independent", 1), ("independent", 4),
         ("shared", 1), ("shared", 4), ("sparse", 0))
CONDITIONS = [(kind, noise, p) for p in (0, 64) for kind, noise in CASES]
STRESS = [("independent", 4, 0), ("shared", 4, 0), ("sparse", 0, 0)]
ONLINE = ("online_trust", "online_rank")


def load(path=ROOT / "controls.jsonl"):
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = tuple(r[k] for k in ("kind", "noise", "period", "method", "seed"))
        assert key not in index, key
        index[key] = r
        assert r["device"] == "cpu" and r["samples"] == 196608 and r["lr"] == .03, key
        assert len(r["history"]) == 12 and all(0 <= v <= 1 for v in r["history"]), key
        norm, angle, turn = r["max_relative_norm_error"], r["max_angle_error_rad"], r["mean_turn_deg"]
        if r["method"] in ("trust", "uniform", "rank", *ONLINE):
            assert 0 <= norm < 1e-6 and 0 <= turn < 90, key
        else:
            assert norm is None and turn is None, key
        if r["method"] in ("uniform", "rank"):
            assert 0 <= angle < 1e-6, key
        else:
            assert angle is None, key
    expected = {(*c, m, s) for c, m, s in product(CONDITIONS, ARMS, SEEDS)}
    expected.update((*c, m, s) for c, m, s in product(STRESS, ONLINE, SEEDS))
    assert set(index) == expected, expected.symmetric_difference(index)
    assert len({r["torch"] for r in index.values()}) == 1
    for (kind, n, p, m, s), r in index.items():
        h = r["history"]
        assert h[:2] == index[kind, n, 0, m, s]["history"][:2]
        if m != "shadow":
            assert h[0] == index[kind, n, p, "pooled", s]["history"][0]
        if m in ("uniform", "rank"):
            ref = index[kind, n, p, "trust", s]
            assert abs(r["mean_turn_deg"] - ref["mean_turn_deg"]) < 1e-5
    return index


def curves(index, c, method):
    return [[100 * x for x in index[c + (method, seed)]["history"]] for seed in SEEDS]


def deltas(index, c, a, b, window=slice(None)):
    return [mean(x[window]) - mean(y[window]) for x, y in
            zip(curves(index, c, a), curves(index, c, b), strict=True)]


def compare_archive(index):
    earlier = [json.loads(line) for line in (ROOT / "noise.jsonl").read_text().splitlines()]
    gaps = []
    for r in earlier:
        if (r["study"] == "linear" and r["seed"] in SEEDS and r["lr"] == .03
                and r["method"] in ("pooled", "shadow")):
            key = ("independent", r["noise"], r["period"], r["method"], r["seed"])
            gaps.append(max(abs(x - y) for x, y in zip(index[key]["history"], r["history"], strict=True)))
    assert len(gaps) == 36
    print("Archive check:", len(gaps), "runs. Max absolute reward difference:", max(gaps))


def describe(index):
    compare_archive(index)
    for c in CONDITIONS:
        print("\n", c, "mean / final reward (%)")
        for arm in ARMS:
            h = curves(index, c, arm)
            print(f"{arm:9s} {mean(map(mean, h)):6.2f} {mean(x[-1] for x in h):6.2f}")
        for a, b in (("pooled", "shadow"), ("trust", "pooled"), ("trust", "uniform"), ("trust", "rank")):
            d = deltas(index, c, a, b)
            final = mean(deltas(index, c, a, b, slice(-1, None)))
            after = mean(deltas(index, c, a, b, slice(2, None)))
            print(f"{a} minus {b}: {mean(d):+.3f}", [round(x, 3) for x in d],
                  f"final {final:+.3f}, after step 64 {after:+.3f}")
    print("\nOnline follow-up at each trajectory's own Adam norm")
    for c in STRESS:
        print(c)
        for arm in ONLINE:
            deg = mean(index[c + (arm, s)]["mean_turn_deg"] for s in SEEDS)
            print(arm, "mean angle", round(deg, 2), "degrees")
        for a, b in (("online_trust", "pooled"), ("online_rank", "pooled"),
                     ("online_trust", "online_rank")):
            d = deltas(index, c, a, b)
            print(f"{a} minus {b}: {mean(d):+.3f}", [round(x, 3) for x in d])
    for k in ("max_relative_norm_error", "max_angle_error_rad"):
        print(k, max(r[k] for r in index.values() if r[k] is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=ROOT / "controls.jsonl")
    describe(load(parser.parse_args().path))
