"""Check the pinned PR's full Git delta and value of buying the first hint by direct integration."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = "c023e86f9ac1cf1c56b2fef0d89533a99642ba3d"
FREEZE = "aab49fc0d2b849fa36ab158673d73886fd7ba1a2"
EXEC = "4ed8f6bf90ee97dc8029b8aed23ec5d9cd2986a3"
STOP = "09301cd9cabe997e059a20a0444a5dca14a699d0"
FIX = "6c3085aa0c3c4108641725ce516fd6d295baf1a7"
DATA = "13a7da31eccc8010ec8617c2ac1c4ffe62e544ad"
SOURCE = "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01"
VAL = "validation/RQ03_S3_GEOMETRY_E002_POLICY01"
INDEX = VAL + "/artifact_manifest.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def must(condition, field):
    if not condition:
        raise ValueError(field)


def check_first(head):
    def records(file):
        data = git("show", head + ":" + VAL + "/" + file)
        if file.endswith(".gz"):
            data = gzip.decompress(data)
        return csv.DictReader(data.decode("utf8").splitlines())

    def key(row):
        return tuple(int(row[k]) for k in ("rep", "step", "i", "l", "b"))

    trees = {}
    for row in records("policies.csv.gz"):
        if row["arm"] == "FULL":
            s = tuple(int(row[k]) for k in ("t", "h1", "h2"))
            trees.setdefault(key(row), {})[s] = tuple(float(row[k]) for k in ("L", "R", "ASK"))
    opt = {(int(r["i"]), int(r["l"]), int(r["b"])): float(r["ask_value"]) for r in records("oracle.csv")}
    result = json.loads(git("show", head + ":" + VAL + "/root_only.json"))
    sample = {0: [], 128: [], 512: []}
    errors = []
    for row in records("loss_accounting.csv"):
        rep, step, i, price, cap = key(row)
        policy = trees.pop(key(row))
        # Fix the initial action to ASK even if the trained policy would never take it.
        forced = -price / 1000
        for z in (-1, 1):
            advantage = 27 * i * z / 1000
            for h, weight in ((0, .25), (z, .225), (-z, .025)):
                left, right, again = policy[1, h, 0]
                forced += weight * (left - right) * advantage
                if cap == 2:
                    a, b, _ = policy[2, h, z]
                    forced += weight * again * ((a - b) * advantage - price / 1000)
        target = opt[i, price, cap]
        actual = .7 + policy[0, 0, 0][2] * forced
        expected = dict(current_first_gain=forced, optimal_first_gain=target, net=actual,
                        regret=.7 + max(0., target) - actual)
        for k, v in expected.items():
            err = abs(float(row[k]) - v)
            must(err <= 1e-12, (k, key(row)))
            errors.append(err)
        if price in (20, 60, 120):
            sample[step].append(.7 + max(0., forced))
    must(not trees and len(errors) == 4800 * 4, "first-step coverage")
    for k, values in sample.items():
        ref = result[str(k)]["perfect_first_current_suffix"]
        must(len(values) == 960 and abs(mean(values) - ref) <= 1e-12, "first-step envelope")
    return max(errors)


def main():
    head = git("rev-parse", "HEAD").decode().strip()
    obj = json.loads(git("show", head + ":" + INDEX))
    chain = [BASE, FREEZE, EXEC, STOP, FIX, DATA, head]
    for lo, hi in zip(chain, chain[1:]):
        must(git("rev-parse", hi + "^").decode().strip() == lo, "parent " + hi)
    ids = ["base", "freeze", "execution", "initial_export", "correction", "numerical_archive"]
    must([obj[k] for k in ids] == chain[:-1], "lineage")
    names = set(git("diff", "--name-only", "-z", BASE, head).decode().strip("\0").split("\0"))
    names.remove(INDEX)
    must(sorted(names) == [item["path"] for item in obj["files"]], "inventory")
    must(len(names) == obj["count"] and sum(item["bytes"] for item in obj["files"]) == obj["bytes"], "size")
    for item in obj["files"]:
        p = item["path"]
        must(not p.startswith("validation/") or p.startswith(VAL + "/"), "historical evidence")
        data = git("show", head + ":" + p)
        must(item["bytes"] == len(data) and item["sha256"] == hashlib.sha256(data).hexdigest(), p)
    for sha, files in ((FREEZE, ["PROTOCOL.md", "design.json"]),
                       (EXEC, ["actor.py", "train.py", "run.py"]),
                       (STOP, ["verify.py"]), (FIX, ["correct.py", "evaluate.py"])):
        must(not git("diff", "--name-only", sha, head, "--", *[SOURCE + "/" + n for n in files]), sha)
    must(not git("diff", "--name-only", FIX, head, "--", "tests/test_e002_policy.py"), "test source")
    must(not git("diff", "--name-only", STOP, head, "--", VAL + "/initial"), "first export")
    numeric = git("ls-tree", "-r", "--name-only", DATA, VAL).decode().splitlines()
    must(len(numeric) == 38 and not git("diff", "--name-only", DATA, head, "--", *numeric), "numeric outputs")
    print(json.dumps(dict(status="PASS", archive=head, verified=len(names), bytes=obj["bytes"],
                          forced_check_cells=4800, max_absolute_error=check_first(head))))


if __name__ == "__main__":
    main()
