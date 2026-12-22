"""Select one shared base rate per width using Adam only."""
import json
from statistics import mean
import sys


def select(width):
    with open(f'tune-{width}.jsonl') as f:
        rows = [json.loads(l) for l in f]
    assert all(r["method"] == "adam" and r["width"] == width and len(r["history"]) == 12 for r in rows)
    d = {(r["seed"], r["lr"]):mean(r["history"]) for r in rows}
    rates = [.001, .003, .01, .03, .1]
    assert len(d) == len(rows) == 15
    values = {lr:mean(d[s, lr] for s in range(300,303)) for lr in rates}
    return max(values, key=values.get)


if __name__ == "__main__":
    print(select(int(sys.argv[1])))
