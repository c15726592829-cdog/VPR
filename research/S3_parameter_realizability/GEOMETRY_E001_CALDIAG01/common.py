"""CPU-only helpers. Read the original files, create new outputs exclusively."""
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = "930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"
EXEC = "f3b5b0ca616becf4457626e619c7dceda1265d8f"
PRE = "e046e72ef658767b9895ac529e1eb74864f4445e"
FREEZE = "8c08e1fb8a8819542232efcdb71be9ad15eab106"
FINAL_MANIFEST = "73cbb4a6df830967e67aa33475ff7a41cc3544151d82c0528cafbea4fb609dd6"
RUN_ID = "geometry-e001-g32-001"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE_DIR = ROOT/"validation/RQ03_S3_GEOMETRY_E001_EXEC01"/RUN_ID
FINAL = BASE_DIR/"final"
OUT = Path(os.environ["OUT"]).resolve()
PUBLIC = OUT/"release"
SRC = Path(os.getenv("FROZEN_SOURCE", ROOT)).resolve()
GEO = SRC/"research/S3_parameter_realizability/GEOMETRY_E001"
sys.path[:0] = [str(SRC), str(SRC/"src")]


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(filename, obj, *, folder=PUBLIC):
    import numpy as np
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    payload = json.dumps(obj, default=convert, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")) + "\n"
    with (folder/filename).open("x", encoding="utf8") as handle:
        handle.write(payload)


def base_data():
    require(digest(FINAL/"artifact_manifest.json") == FINAL_MANIFEST, "FINAL_MANIFEST")
    entries = read(FINAL/"artifact_manifest.json")["files"]
    for row in entries:
        f = FINAL/row["path"]
        require(f.stat().st_size == row["bytes"] and digest(f) == row["sha256"], "ARCHIVE_DIGEST")
    return read(FINAL/"labeled_score_dataset.json"), read(FINAL/"formal_analysis.json")


def batches_with_data():
    from research.S3_parameter_realizability.GEOMETRY_E001.analysis import batches
    rows, archive = base_data()
    devices = read(BASE_DIR/"run_plan.json")["qualified_gpu_uuid_sha256"]
    return {key: batches(rows, 32, key, devices) for key in ("V0", "V1")}, archive


def identity(r):
    return (r["prefix_id"], r["batch"], r["rollout_index"])


def uid(r):
    return "%s.%s.%03d" % identity(r)


def blind_inventory(rows):
    from collections import defaultdict
    bins = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["V0"], r["V1"], int(r["cost_tokens"] > 128)
               + int(r["cost_tokens"] > 384), r["stop"])
        bins[key].append((sha(repr(("VPR_S3_E001_BLIND_V1", identity(r)))), identity(r)))
    index, table = [], []
    for key, pool in sorted(bins.items()):
        description = dict(zip(("dataset", "V0", "V1", "length_index", "stop"), key))
        description["denominator"] = len(pool)
        selected = sorted(pool)[:4]
        table.append(dict(description, selected=len(selected), reviewed_by_two=0,
                          disagreements=None, adjudicated=None, final_decisions=None,
                          pending=len(selected), pending_fraction=1.0, undeterminable_fraction=None))
        for review_id, coord in selected:
            index.append(dict(review_id=review_id, stratum=description, path=list(coord), human="PENDING"))
    return index, table
