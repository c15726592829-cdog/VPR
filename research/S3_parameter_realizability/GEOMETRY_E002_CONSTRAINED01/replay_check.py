"""Exact deterministic repeat check, with clocks reported separately."""
import hashlib
import json
from pathlib import Path
import sys


def compare(first, second):
    a, b = [json.loads((root/"execution_receipt.json").read_bytes()) for root in (first, second)]
    costs = [r.pop("clocks")["exported"] for r in (a, b)]
    if a != b or len(a["rows"]) != 13:
        raise ValueError("non-timing run receipt")
    digests = {}
    for name in [*a["rows"], "provenance.json"]:
        data = (first/name).read_bytes()
        if data != (second/name).read_bytes():
            raise ValueError(name)
        digests[name] = hashlib.sha256(data).hexdigest()
    return dict(status="PASS", execution=a["execution"], original=costs[0], replay=costs[1],
                same_seeds=True, additional_scientific_samples=0, sha256=digests)


if __name__ == "__main__":
    first, second, output = map(Path, sys.argv[1:])
    result = compare(first, second)
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["status"], len(result["sha256"]))
