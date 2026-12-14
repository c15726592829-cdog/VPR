"""Verify the committed E002 delta including compressed bytes. Run at the PR archive SHA."""
import hashlib
import json
from pathlib import Path
import subprocess

BASE = "ac4f221f01dcddfd19b1334c74a29103ededc443"
EXEC = "7ec5fffaac20fa7a04e115b4cd59e7939196644b"
FREEZE = "945d34a875bc7c4bf00486384aaf05d2bc358787"
VERIFY = "a6920e8d6bd385566067239bc5a4d84a5395c0f7"
DATA = "3d907e4e89adb72f7474baaaf297a6ced3041080"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002"
EV = "validation/RQ03_S3_GEOMETRY_E002"
INDEX = EV + "/artifact_manifest.json"
ROOT = Path(__file__).resolve().parents[3]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify():
    head = git("rev-parse", "HEAD").decode().strip()
    for a, b in zip((BASE, FREEZE, EXEC, VERIFY, DATA), (FREEZE, EXEC, VERIFY, DATA, head)):
        git("merge-base", "--is-ancestor", a, b)
    manifest = json.loads(git("show", head + ":" + INDEX))
    require((manifest["baseline"], manifest["protocol_commit"], manifest["execution_commit"],
             manifest["verification_commit"], manifest["numerical_archive_commit"])
            == (BASE, FREEZE, EXEC, VERIFY, DATA), "lineage")
    names = set(git("diff", "--name-only", "-z", BASE, head).decode().strip("\0").split("\0"))
    names.remove(INDEX)
    rows = manifest["files"]
    require(sorted(names) == [x["path"] for x in rows], "delta coverage")
    require(sum(row["bytes"] for row in rows) == manifest["bytes"], "aggregate size")
    for row in rows:
        name = row["path"]
        require(not name.startswith("validation/") or name.startswith(EV + "/"), "historical evidence")
        data = git("show", head + ":" + name)
        require(len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"], name)
    for commit, paths in (
        (FREEZE, [SRC + "/PROTOCOL.md", SRC + "/design.json"]),
        (EXEC, [SRC + "/" + item + ".py" for item in ("analysis", "audit", "geometry", "run")]
         + ["tests/test_s3_geometry_e002.py"]),
        (VERIFY, [SRC + "/verify_results.py"]),
        (DATA, git("ls-tree", "-r", "--name-only", DATA, EV).decode().splitlines())
    ):
        require(not git("diff", "--name-only", commit, head, "--", *paths), "changed after " + commit)
    print(json.dumps(dict(status="PASS", commit=head, verified=len(rows), bytes=manifest["bytes"])))


if __name__ == "__main__":
    verify()
