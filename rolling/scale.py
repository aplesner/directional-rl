"""One serial, resumable trial group. Only append validated whole-run results."""
import argparse
import json
from pathlib import Path

from rolling import methods, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=(-1, 4096, 8192))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    w = args.width
    path = Path(f"{args.device}-{w}.jsonl")
    steps = 1024 if w == -1 else 384
    if w == -1:
        lr = .01
    else:
        from tune import select
        lr = select(w)
    seen = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert (r["device"],r["width"],r["lr"],r["steps"]) == (args.device,w,lr,steps)
            key = (r["seed"], r["method"])
            assert key not in seen and len(r["history"]) == steps//32
            seen.add(key)
            print(line, flush=True)
    names = list(methods)
    with path.open("a") as out:
        for seed in range(500,508):
            n = seed % len(names)
            for name in names[n:] + names[:n]:
                if (seed, name) in seen:
                    continue
                row = run(w, seed, name, lr, steps, args.device)
                line = json.dumps(row, allow_nan=False)
                print(line, file=out, flush=True)
                print(line, flush=True)


if __name__ == "__main__":
    main()
