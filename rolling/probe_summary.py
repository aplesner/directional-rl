"""Summarize trust calibration contrasts on paired, frozen trajectories."""
import json
from itertools import product
from pathlib import Path
import numpy as np


def paired(values):
    n = len(values)
    diff = 100 * values.mean()
    half = {12:2.201, 4:3.1824}[n] * 100 * values.std(ddof=1) / np.sqrt(n)
    return f"{diff:+.2f} [{diff-half:+.2f}, {diff+half:+.2f}]"


for width in (0, 4096, 8192):
    path = Path(__file__).with_name(f"probe-{width}.jsonl")
    seeds = range(410,414) if width else range(200,212)
    sources = ["inclusive", "lagged", "shadow"]
    windows = (12,48,128)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert all(r["width"] == width for r in rows)
    d = {(r["seed"],r["window"],r["source"]): r for r in rows}
    assert len(d) == len(rows) and set(d) == set(product(seeds,windows,sources))

    def get(n, source, field):
        vals = np.array([d[s,n,source][field] for s in seeds])
        assert (np.abs(vals) <= 1).all()
        return vals

    print(width, "mean score, top-minus-bottom incoming and fresh positive signs (pp)")
    for n in windows:
        for source in sources:
            print(n, source, round(get(n,source,"score").mean(),3),
                  paired(get(n,source,"incoming")), paired(get(n,source,"heldout")))
        bias = {s:get(n,s,"incoming")-get(n,s,"heldout") for s in sources}
        print("Extra incoming advantage of including the current batch",
              paired(bias["inclusive"]-bias["lagged"]))
        print("Independent scoring minus lagged on fresh batches",
              paired(get(n,"shadow","heldout")-get(n,"lagged","heldout")))
