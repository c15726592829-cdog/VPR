"""Check the archived Git objects at the final PR head, including the sealed numerical export."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = "3a4f324f342cc21b38b45b376be64c28e032c94e"
PROTOCOL = "715fda3848ea8626abb383d72e86bdb66297e216"
EXEC = "e41de23cd0e80e5cdd4196db250901e735c335cc"
VERIFY = "ac8de5a51a9813308df985d0b21fc1c4b3835210"
DATA = "943323d20a8c1959260b51fe5f11b7f6ff490bf8"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/"
VAL = "validation/RQ03_S3_GEOMETRY_E002_ROBUST01/"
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
                          (EXEC, ["control.py", "analysis.py", "estimation.py", "run.py"]),
                          (VERIFY, ["verify.py", "diagnose.py", "replay_check.py"])):
        must(not git("diff", "--name-only", commit, head, "--", *[SRC + f for f in files]), commit)
    must(not git("diff", "--name-only", VERIFY, head, "--", "tests/test_e002_robust.py"), "tests")
    must(not git("diff", "--name-only", BASE, head, "--", "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01"), "POLICY01")
    sealed = git("ls-tree", "-r", "--name-only", DATA, VAL).decode().splitlines()
    must(len(sealed) == 34 and not git("diff", "--name-only", DATA, head, "--", *sealed), "tables")
    must(not git("diff", "--name-only", BASE, head, "--",
                 "research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01"), "EXPLORATION01")
    must(not git("diff", "--name-only", BASE, head, "--",
                 "research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01"), "CONSTRAINED01")
    status = json.loads(git("show", head + ":" + VAL + "execution_status.json"))
    receipt = json.loads(git("show", head + ":" + VAL + "execution_receipt.json"))
    audit = json.loads(git("show", head + ":" + VAL + "independent_verification.json"))
    numeric = json.loads(git("show", head + ":" + VAL + "numerical_results.json"))
    must(audit["execution"] == receipt["execution"] == status["execution"] == EXEC, "run")
    must(audit["status"] == "PASS" and audit["overall"] == status["primary"]["overall"], "audit")
    must(status["primary"] == receipt["primary"] == numeric["primary"], "verdict")
    must(status["status"] == inventory["status"] == "EXECUTED_PENDING_REVIEW", "status")
    check = json.loads(git("show", head + ":" + VAL + "replay_check.json"))
    must(check["status"] == "PASS" and len(check["sha256"]) == 13, "replay")
    for name, expected in check["sha256"].items():
        must(hashlib.sha256(git("show", head + ":" + VAL + name)).hexdigest() == expected, name)
    print(json.dumps(dict(status="PASS", archive=head, files=len(names), bytes=size, sealed=len(sealed))))


if __name__ == "__main__":
    main()
