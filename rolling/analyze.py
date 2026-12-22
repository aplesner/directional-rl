"""Validate all trial keys and compute paired effects, in reward percentage points."""
import json
import math
from pathlib import Path
import sys
import numpy as np
from tune import select

names = ("adam rolling length short medium current current12 cap110 cap150 cap200 "
         "cap400 length200 length400 stale reset legacy legacy_lag").split()
comparisons = [
    ("rolling", "adam"), ("rolling", "length"), ("cap200", "length200"),
    ("cap400", "length400"), ("rolling", "legacy"), ("rolling", "short"),
    ("rolling", "medium"), ("rolling", "current"), ("short", "current12"),
    ("rolling", "cap400"), ("rolling", "stale"), ("stale", "reset"),
    ("legacy_lag", "legacy"),
]


def expected_config(method):
    if method == "adam":
        return None
    caps = {"cap110": 1.10, "cap150": 1.50, "cap200": 2., "length200": 2.,
            "cap400": 4., "length400": 4., "legacy": 4., "legacy_lag": 4.}
    return dict(
        cap=caps.get(method, 1.25),
        window={"short":12, "current12":12, "medium":48}.get(method,128),
        current=method in ("current", "current12", "legacy"),
        ema=method in ("legacy", "legacy_lag"),
        control=method.startswith("length"),
        refresh=32 if method in ("stale", "reset", "legacy", "legacy_lag") else 1,
        reset=method in ("reset", "legacy", "legacy_lag"),
    )


def analyze(path):
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation.")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if not rows:
        raise ValueError(f"{path} contains no complete runs")
    w = rows[0]["width"]
    assert w in (0, -1, 4096, 8192)
    if Path(path).name.startswith("cuda-"):
        assert rows[0]["device"] == "cuda" and Path(path).name == f"cuda-{w}.jsonl"
    pilot = Path(path).name.startswith("pilot-")
    seeds = range(410,414) if pilot else range(500,508) if w else range(200,212)
    chosen = ["adam", "rolling", "length", "legacy"] if pilot else names
    steps = 1024 if w == -1 else 384
    lr = select(w) if w > 0 else .03 if w == 0 else .01
    params = {-1:131072, 0:1536}.get(w, w*128)
    keys = {(s,m) for s in seeds for m in chosen}
    assert len(rows) == len(keys) and {(r["seed"],r["method"]) for r in rows} == keys
    for r in rows:
        assert r["config"] == expected_config(r["method"]), (r["method"], r["config"])
        assert r["torch"] == rows[0]["torch"] and math.isfinite(r["seconds"])
        assert (r["width"],r["params"],r["lr"],r["steps"]) == (w,params,lr,steps)
        assert r["device"] == rows[0]["device"] and r["seconds"] > 0
        assert len(r["history"]) == steps//32 and all(0 <= v <= 1 for v in r["history"])
        if r["method"] == "adam":
            assert r["stats"] == []
        else:
            d = np.array(r["stats"])
            assert d.shape == (steps//32-1,4) and np.isfinite(d).all()
            assert np.all((d[:, [0,2,3]] >= 0) & (d[:, [0,2,3]] <= 1))
            assert d[:,1].min() >= .9999 and d[:,1].max() <= r["config"]["cap"] + .001
    def get(m, field):
        return np.array([next(r[field] for r in rows if r["seed"]==s and r["method"]==m) for s in seeds])
    h = {m:get(m,"history")*100 for m in chosen}
    print(path, params, "weights", len(rows), "trials")
    print("method          mean  final   time   trust   ratio  low+   high+")
    for m in chosen:
        np.testing.assert_allclose(h[m][:,0],h["adam"][:,0],atol=1e-4)
        vals = get(m,"stats").mean(axis=(0,1)) if m != "adam" else []
        print(f'{m:13} {h[m].mean():6.2f} {h[m][:,-1].mean():6.2f} {get(m,"seconds").mean():6.3f}',
              " ".join(f"{v:6.4f}" for v in vals))
    print("difference in mean reward (pp), paired 95% interval, wins")
    for a,b in comparisons:
        if a not in chosen or b not in chosen:
            continue
        d = (h[a]-h[b]).mean(1)
        half = {4:3.1824, 8:2.3646, 12:2.201}[len(seeds)]*d.std(ddof=1)/np.sqrt(len(seeds))
        print(f"{a} - {b}: {d.mean():+.3f} [{d.mean()-half:+.3f}, {d.mean()+half:+.3f}] {(d>0).sum()}/{len(d)}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        analyze(path)
