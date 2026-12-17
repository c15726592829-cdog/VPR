"""Compare two same-seed executions. Timing is never counted as a scientific output."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def compare(a, b):
    ra, rb = (json.loads((d / "execution_receipt.json").read_bytes()) for d in (a, b))
    clocks = [r.pop("clocks") for r in (ra, rb)]
    if ra != rb:
        raise ValueError("non-timing receipt mismatch")
    files = list(ra["rows"]) + ["provenance.json"]
    if len(files) != 13:
        raise ValueError("table count")
    digests = {}
    for name in files:
        data = (a / name).read_bytes()
        if data != (b / name).read_bytes():
            raise ValueError(name)
        digests[name] = hashlib.sha256(data).hexdigest()
    timings = []
    for d in (a, b):
        with (d / "timing.csv").open(encoding="utf8") as handle:
            records = list(csv.DictReader(handle))
        if len(records) != 96 or min(int(r[k]) for r in records for k in
                                     ("policy_table_ns", "value_table_ns")) < 0:
            raise ValueError("timing")
        timings.append([(r["arm"], r["rep"]) for r in records])
    if timings[0] != timings[1]:
        raise ValueError("timing labels")
    return dict(status="PASS", scope="Same code and streams. Excludes elapsed times. No extra samples.",
                original=clocks[0]["exported"], replay=clocks[1]["exported"], sha256=digests)


if __name__ == "__main__":
    first, repeat, report = map(Path, sys.argv[1:])
    result = compare(first, repeat)
    with report.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(result, indent=2) + "\n")
    print(result["status"], len(result["sha256"]))
