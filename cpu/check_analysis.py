"""Verify that the analysis rejects broken CPU runs without editing the data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import analyze_noise
from analyze import load


def check(source):
    rows = list(load(source).values())
    with TemporaryDirectory() as folder:
        path = Path(folder) / "test.jsonl"

        def reject(records):
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            try:
                load(path)
            except AssertionError:
                return
            raise RuntimeError("Data validation accepted an invalid run")

        reject(rows[1:])
        reject(rows + rows[:1])

        def change(method, **changes):
            records = rows.copy()
            i = next(i for i, r in enumerate(records) if r["method"] == method)
            records[i] = dict(records[i], **changes)
            reject(records)

        change("shadow", samples=384 * 256)
        change("shadow_length", trust=1.1)
        change("pooled", history=[.1] * 11)
        change("rolling", history=[.9] * 12)
        change("replay", ratio=1.)
        change("flat", ratio=float("nan"))
        change("adaptive", device="cuda")
        change("cosine", seconds=-1.)
        # The first switch is after evaluation at step 64.
        records = rows.copy()
        i = next(i for i, r in enumerate(records) if r["period"] == 64)
        history = records[i]["history"].copy()
        history[1] = 1 - history[1]
        records[i] = dict(records[i], history=history)
        reject(records)
    print(f"Validated {len(rows)} CPU records and rejected 11 malformed inputs.")


def check_noise(source):
    rows = list(analyze_noise.load(source).values())
    i = next(i for i, r in enumerate(rows) if r["method"] == "adam" and r["seed"] == 610
             and r["study"] == "linear" and r["lr"] == .03)

    def edit(**changes):
        return rows[:i] + [dict(rows[i], **changes)] + rows[i+1:]

    broken = [rows[1:], rows + rows[:1], edit(samples=1), edit(history=[.1] * 11),
              edit(history=[.5] * 12), edit(seed=999)]
    with TemporaryDirectory() as folder:
        path = Path(folder) / "test.jsonl"
        for records in broken:
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            try:
                analyze_noise.load(path)
            except AssertionError:
                continue
            raise RuntimeError("Noise validation accepted an invalid run")
    print(f"Validated {len(rows)} noise records and rejected {len(broken)} malformed inputs.")


if __name__ == "__main__":
    check(Path(__file__).with_name("results.jsonl"))
    check_noise(Path(__file__).with_name("noise.jsonl"))
