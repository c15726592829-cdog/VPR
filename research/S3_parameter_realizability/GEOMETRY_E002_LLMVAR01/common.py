"""Frozen split, integrity and audit helpers. Only metadata goes into export/."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLAN = HERE / "design.json"
CFG = json.loads(PLAN.read_text(encoding="utf8"))
ARMS = [a[0] for a in CFG["arms"]]
DATA = CFG["datasets"]
PUBLIC, PRIVATE = Path("export"), Path("restricted")
GIB = 1024 ** 3


def check(test, reason):
    if not test:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(*parts):
    return sha("|".join(map(str, (CFG["seed"], *parts))).encode())


def seed(*parts):
    return int(digest(*parts)[:15], 16)


def read(path):
    return Path(path).read_text(encoding="utf8")


def obj(path):
    return json.loads(read(path))


def encode(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def save(path, record):
    path = Path(path)
    check(not path.exists(), f"refuse overwrite {path.name}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf8") as stream:
        stream.write(encode(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(path)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plan_batches(questions, split, replica):
    size = CFG["batch_size"]
    for ds in DATA:
        pool = [row for row in questions if row["ds"] == ds and row["split"] == split]
        check(len(pool) == CFG["splits"][split] and len(pool) % size == 0, "question denominator")
        for i in range(0, len(pool), size):
            for j, (name, template, temp) in enumerate(CFG["arms"]):
                key = f"{split}-{replica}-{ds}-{i // size}-{name}"
                yield key, pool[i:i + size], j, template, temp


def table(rows, split):
    """Complete question x replica x action, no discarded successes or failures."""
    lookup = {}
    ids = []
    qids = set()
    for row in rows:
        key = (row["ds"], row["id"], row["rep"], row["a"])
        check(key not in lookup and row["split"] == split, "duplicate or wrong split")
        check(row["rep"] in (0, 1) and row["a"] in range(4), "coordinate")
        check(row["ds"] in DATA and 0 < row["input"] <= CFG["prompt_limit"], "prompt")
        check(0 < row["out"] <= CFG["max_new_tokens"] and
              (row["stop"] == "eos" or row["stop"] == "length" and row["out"] == 1024), "stop")
        for v in ("v0", "v1"):
            check(row[v] in (0, 1) and bool(row[v]) == (row[v+"_status"] == "correct"), "label")
        lookup[key] = row
        if key[:2] not in qids:
            ids.append(key[:2])
            qids.add(key[:2])
    ids.sort()
    for ds in DATA:
        check(sum(d == ds for d, _ in ids) == CFG["splits"][split], "question count")
    check(len(lookup) == len(ids) * 8, "incomplete action table")
    ordered = [lookup[d, k, r, a] for d, k in ids for r in range(2) for a in range(4)]
    arrays = {v: np.array([row[v] for row in ordered], float).reshape(-1, 2, 4)
              for v in ("v0", "v1", "input", "out")}
    arrays["cost"] = arrays["input"] + arrays["out"]
    arrays["length"] = np.array([r["stop"] == "length" for r in ordered], float).reshape(-1, 2, 4)
    return ids, arrays
