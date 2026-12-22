"""Validate the CPU grid and compare within-seed checkpoint averages."""
import argparse
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

NEURAL = "adam pooled rolling shadow shadow_length adaptive cosine replay flat".split()
NOISE = "adam rolling shadow shadow_length adaptive".split()
SEEDS = range(610, 613)
SETTINGS = [(w, 0, 0) for w in (4096, 8192)] + list(product([0], [0, 1, 4], [0, 64]))


def replay_ratio(width):
    """Reconstruct the mean multiplier from the original eight-seed study."""
    data = Path(__file__).resolve().parents[1] / "rolling" / f"cuda-{width}.jsonl"
    rows = (json.loads(line) for line in data.read_text().splitlines())
    controls = [r for r in rows if r["method"] == "length200"]
    assert sorted(r["seed"] for r in controls) == list(range(500, 508))
    assert all(len(r["stats"]) == 11 for r in controls)
    return mean(block[1] for r in controls for block in r["stats"])


def load(path):
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    replay = {width: replay_ratio(width) for width in (4096, 8192)}
    index = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = (r["width"], r["noise"], r["period"], r["method"], r["seed"])
        assert key not in index, key
        index[key] = r
        assert r["device"] == "cpu" and r["seconds"] > 0 and isfinite(r["seconds"])
        assert r["study"] == ("neural" if r["width"] else "noise")
        assert r["lr"] == (.01 if r["width"] else .03)
        assert len(r["history"]) == 12 and all(0 <= v <= 1 for v in r["history"])
        batches = 2 if r["method"] in ("pooled", "shadow", "shadow_length") else 1
        assert r["samples"] == 256 * 384 * batches, key
        if r["method"] in ("shadow", "shadow_length", "rolling"):
            assert 0 <= r["trust"] <= 1 and .99999 <= r["ratio"] <= 1.25001
        else:
            assert r["trust"] is None
            if r["method"] in ("adam", "pooled", "cosine"):
                assert abs(r["ratio"] - 1.) < 1e-6
            if r["method"] == "adaptive":
                assert 1 <= r["ratio"] <= 1.3
            if r["method"] in ("flat", "replay"):
                assert abs(r["ratio"] - replay[r["width"]]) < 1e-6, key
    assert len({r["torch"] for r in index.values()}) == 1
    expected = {(*k, m, s) for k in SETTINGS for m in (NEURAL if k[0] else NOISE) for s in SEEDS}
    assert set(index) == expected, set(index).symmetric_difference(expected)
    for (w, n, p, m, s), r in index.items():
        baseline = index[w, n, p, "adam", s]
        if m != "pooled":
            assert abs(r["history"][0] - baseline["history"][0]) < 1e-6
        if p:
            before = index[w, n, 0, m, s]["history"]
            assert max(abs(a-b) for a, b in zip(r["history"][:2], before[:2])) < 1e-6
    return index


def describe(index):
    for k in SETTINGS:
        print("width, noise, switch period", k, "mean / final reward (%) and paired change (pp)")
        scores = {}
        for m in NEURAL if k[0] else NOISE:
            runs = [index[k + (m, s)] for s in SEEDS]
            scores[m] = [100 * mean(r["history"]) for r in runs]
            final = 100 * mean(r["history"][-1] for r in runs)
            ratio = mean(r["ratio"] for r in runs)
            seconds = mean(r["seconds"] for r in runs)
            d = [v-a for v, a in zip(scores[m], scores["adam"])]
            print(f"{m:14} {mean(scores[m]):6.3f} {final:6.3f} {mean(d):+.3f}",
                  [round(x,3) for x in d], f"ratio {ratio:.4f} s {seconds:.2f}")
        for m, ref in [("shadow", "rolling"), ("shadow", "shadow_length"), ("shadow", "pooled"),
                       ("adaptive", "cosine"), ("replay", "flat")]:
            if ref in scores:
                changes = [a-b for a, b in zip(scores[m], scores[ref])]
                print(m, "minus", ref, round(mean(changes), 3), [round(x, 3) for x in changes])
        if k[0]:
            # At equal sample count Adam has twice as many parameter updates.
            for m in ("pooled", "shadow", "shadow_length"):
                delta = [100 * (index[k + (m, s)]["history"][5] -
                                index[k + ("adam", s)]["history"][-1]) for s in SEEDS]
                print(m, "minus Adam after 98,304 actions", round(mean(delta), 3),
                      [round(x, 3) for x in delta])
        else:
            # Omit the two checkpoints before the first possible teacher change.
            effects = []
            for s in SEEDS:
                boost = index[k + ("shadow", s)]["history"][2:]
                length = index[k + ("shadow_length", s)]["history"][2:]
                effects.append(100 * (mean(boost) - mean(length)))
            print("shadow minus shadow_length after step 64", round(mean(effects), 3),
                  [round(x, 3) for x in effects])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path(__file__).with_name("results.jsonl"))
    describe(load(parser.parse_args().path))
