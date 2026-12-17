"""Check the archived Git objects at the final PR head, including the sealed numerical export."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = "31c9f53d1da727745428190b697b7baa6f416bce"
PROTOCOL = "891e295e6fcdb88462839f81f968c2be63710e5d"
EXEC = "dd955f633d15aeb8bd2de32d98afbc064a9850a8"
VERIFY = "4fc86857c493d1cba1e8d9b16d8c077fd14f6972"
DATA = "287ab4f772c55f0553b635d8217a3b96548f791c"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/"
VAL = "validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/"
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
                          (EXEC, ["learner.py", "value.py", "evaluate.py", "statistics.py", "run.py"]),
                          (VERIFY, ["verify.py", "account.py", "replay_check.py"])):
        must(not git("diff", "--name-only", commit, head, "--", *[SRC + f for f in files]), commit)
    must(not git("diff", "--name-only", VERIFY, head, "--", "tests/test_e002_exploration.py"), "tests")
    must(not git("diff", "--name-only", BASE, head, "--", "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01"), "POLICY01")
    sealed = git("ls-tree", "-r", "--name-only", DATA, VAL).decode().splitlines()
    must(len(sealed) == 28 and not git("diff", "--name-only", DATA, head, "--", *sealed), "tables")
    check = json.loads(git("show", head + ":" + VAL + "replay_check.json"))
    for name, expected in check["sha256"].items():
        must(hashlib.sha256(git("show", head + ":" + VAL + name)).hexdigest() == expected, name)
    print(json.dumps(dict(status="PASS", archive=head, files=len(names), bytes=size, sealed=len(sealed))))


if __name__ == "__main__":
    main()
