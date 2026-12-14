"""Verify committed additions relative to PR #30, including frozen source lineage."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
BASE = "1f7c103f27a5d212d01488341d78878d18d06303"
FREEZE = "fc27802751bfd3bc1298c2b4a4662c8a63891c76"
EXEC = "19e483635775f20b33d073bbf8e70d0d9eeb7c20"
VERIFY = "6c1eb55e2a5cf29e9c509972cc83b317ef64f0eb"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_TRANSFER01"
EVIDENCE = "validation/RQ03_S3_GEOMETRY_E002_TRANSFER01"
MANIFEST = EVIDENCE + "/artifact_manifest.json"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def check(value, name):
    if not value:
        raise ValueError(name)


def verify():
    head=git("rev-parse","HEAD").decode().strip()
    manifest=json.loads(git("show",head+":"+MANIFEST))
    for field,sha in (("baseline",BASE),("protocol_commit",FREEZE),("execution_commit",EXEC),
                      ("verification_commit",VERIFY)):
        check(manifest[field]==sha,field)
    for a,b in zip((BASE,FREEZE,EXEC,VERIFY),(FREEZE,EXEC,VERIFY,head)):
        git("merge-base","--is-ancestor",a,b)
    for src,files in ((FREEZE,["design.json","PROTOCOL.md"]),
                      (EXEC,["run.py","transfer.py"]),(VERIFY,["verify.py"])):
        check(not git("diff","--name-only",src,head,"--",*[SRC+"/"+p for p in files]),src)
    check(not git("diff","--name-only",EXEC,head,"--","tests/test_e002_transfer.py"),"tests")
    names=git("diff","--name-only","-z",BASE,head).decode().strip("\0").split("\0")
    names.remove(MANIFEST)
    rows=manifest["files"]
    check(sorted(names)==[r["path"] for r in rows] and len(rows)==manifest["count"],"file set")
    check(sum(r["bytes"] for r in rows)==manifest["bytes"],"bytes")
    for r in rows:
        p=r["path"]
        check(not p.startswith("validation/") or p.startswith(EVIDENCE+"/"),"historical evidence")
        data=git("show",head+":"+p)
        check(len(data)==r["bytes"] and hashlib.sha256(data).hexdigest()==r["sha256"],p)
    print(json.dumps(dict(status="PASS",head=head,files=len(rows),bytes=manifest["bytes"])))


if __name__=="__main__":
    verify()
