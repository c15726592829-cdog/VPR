"""Check the archived Git objects at the final PR head, including the sealed numerical export."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = "b5460bfaea9bb19477cfb6aeb0a044f45f81ce57"
PROTOCOL = "098fcf30b98b1aafd0772746ed2cd1b874a7beee"
EXEC = "19ca29c3ac1e2b93b2dc6d2ab20ae4df879c73dd"
VERIFY = "1f6e5dda8ad0e14aad43714f366d5f456fea105e"
DATA = "7abafcd4500d07320fa8f6711fc86c6ab96c1f8a"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/"
VAL = "validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01/"
MANIFEST = VAL + "artifact_manifest.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def must(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    head = git("rev-parse", "HEAD").decode().strip()
    inventory = json.loads(git("show", head + ":" + MANIFEST))
    lineage = [BASE, PROTOCOL, EXEC, VERIFY, DATA, head]
    fields = ("base", "protocol", "execution", "verification", "numerical_archive")
    must([inventory[k] for k in fields] == lineage[:-1], "manifest identity")
    for parent, commit in zip(lineage, lineage[1:]):
        must(git("rev-parse", commit + "^").decode().strip() == parent, commit)
    names = set(git("diff", "--name-only", "-z", BASE, head).decode().strip("\0").split("\0"))
    names.remove(MANIFEST)
    must([f["path"] for f in inventory["files"]] == sorted(names), "inventory")
    size = 0
    for f in inventory["files"]:
        path = f["path"]
        must(not path.startswith("validation/") or path.startswith(VAL), "prior evidence")
        data = git("show", head + ":" + path)
        must(f["bytes"] == len(data) and f["sha256"] == hashlib.sha256(data).hexdigest(), path)
        size += len(data)
    must(inventory["bytes"] == size and inventory["count"] == len(names), "size")
    for commit, files in ((PROTOCOL, ["PROTOCOL.md", "design.json"]),
                          (EXEC, ["allocation.py", "analysis.py", "evaluate.py", "run.py"]),
                          (VERIFY, ["verify.py", "diagnose.py", "replay_check.py"])):
        must(not git("diff", "--name-only", commit, head, "--", *[SRC + f for f in files]), commit)
    must(not git("diff", "--name-only", VERIFY, head, "--", "tests/test_e002_constrained.py"), "tests")
    must(not git("diff", "--name-only", BASE, head, "--", "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01"), "POLICY01")
    sealed = git("ls-tree", "-r", "--name-only", DATA, VAL).decode().splitlines()
    must(len(sealed) == 32 and not git("diff", "--name-only", DATA, head, "--", *sealed), "tables")
    must(not git("diff", "--name-only", BASE, head, "--",
                 "research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01"), "EXPLORATION01")
    check = json.loads(git("show", head + ":" + VAL + "replay_check.json"))
    for name, expected in check["sha256"].items():
        must(hashlib.sha256(git("show", head + ":" + VAL + name)).hexdigest() == expected, name)
    print(json.dumps(dict(status="PASS", archive=head, files=len(names), bytes=size, sealed=len(sealed))))


if __name__ == "__main__":
    main()
