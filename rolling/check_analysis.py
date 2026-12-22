"""Negative controls for sweep validation. Never change the source data."""
import contextlib
import io
import json
from pathlib import Path
import tempfile

from analyze import analyze


def check():
    source = Path(__file__).with_name("cpu-0.jsonl")
    lines = source.read_text().splitlines()
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        path = Path(folder) / "sweep.jsonl"

        def rejected(records):
            path.write_text("\n".join(records) + "\n")
            try:
                analyze(path)
            except (AssertionError, ValueError):
                return
            raise RuntimeError("Invalid trial group passed validation")

        analyze(source)
        rejected([])
        rejected(lines[:-1])
        rejected(lines[:-1] + [lines[0]])
        rejected(lines[:-1] + [lines[-1][:80]])
        index = next(i for i, line in enumerate(lines) if json.loads(line)["method"] == "rolling")
        for key, value in (("current", True), ("window",12), ("cap",4), ("refresh",32),
                           ("control",True), ("reset",True), ("ema",True)):
            row = json.loads(lines[index])
            row["config"][key] = value
            rejected(lines[:index] + [json.dumps(row)] + lines[index+1:])
        for key, value in (("stats", []), ("seconds", float("nan")), ("history", [1.]*12)):
            row = json.loads(lines[index])
            row[key] = value
            rejected(lines[:index] + [json.dumps(row)] + lines[index+1:])
    print("Validated the complete CPU grid and rejected 14 malformed inputs.")


if __name__ == "__main__":
    check()
