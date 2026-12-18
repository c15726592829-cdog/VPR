"""Verify an unmodified archive checkout and each phase of its Git history."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/"
VAL = "validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/"
LINEAGE = ["c5534f8f53aa4a260f328d7614f5271625b523ac", "2fc4d30b5878271046f59d7476778b3201ef24e3",
           "00ead37e92bc6b9d7dcba88bd5b584c5b0c0af15", "0e6bfcc3f4176631b3af5a41fa60636ab46444d9",
           "5518293e3be85ad7e3c0fad3049af62f14aa32c8", "f371465b337c6eb7339d9bbec5b798d7c2ad36b7"]


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def must(ok, name):
    if not ok:
        raise ValueError(name)


def main():
    head = git("rev-parse","HEAD").decode().strip()
    lineage = LINEAGE+[head]
    base, direction, freeze, run, audit, data = LINEAGE
    for p,c in zip(lineage,lineage[1:]):
        must(git("rev-parse",c+"^").decode().strip()==p,c)
    read = lambda name: json.loads(git("show",head+":"+VAL+name))
    inv = read("artifact_manifest.json")
    keys = ("base","direction","protocol","execution","verification","numerical_archive")
    must([inv[k] for k in keys]==LINEAGE,"lineage")
    paths = git("diff","--name-only",base,head).decode().splitlines()
    paths.remove(VAL+"artifact_manifest.json")
    must(sorted(paths)==[f["path"] for f in inv["files"]],"inventory")
    total = 0
    for f in inv["files"]:
        path = f["path"]
        must(path.startswith((VAL,SRC)) or path in (".gitattributes","PROJECT_STATUS.md","README.md",
             "CHANGELOG.md","research/README.md","roadmap/README.md",
             "research/S3_parameter_realizability/README.md","tests/test_e002_comparison.py"),path)
        raw = git("show",head+":"+path)
        must(len(raw)==f["bytes"] and hashlib.sha256(raw).hexdigest()==f["sha256"],path)
        total += len(raw)
    must(inv["bytes"]==total and inv["count"]==len(paths),"sizes")
    for sha in (direction,freeze,run,audit):
        frozen = git("ls-tree","--name-only","-r",sha,SRC).decode().splitlines()
        must(frozen and not git("diff","--name-only",sha,head,"--",*frozen),sha)
    sealed = git("ls-tree","--name-only","-r",data,VAL).decode().splitlines()
    must(len(sealed)==32 and not git("diff","--name-only",data,head,"--",*sealed),"numeric")
    record, check, replay, status = map(read, ("receipt.json","independent_verification.json",
                                                 "replay_check.json","execution_status.json"))
    must(read("provenance.json")["lineage"]==LINEAGE[:4],"provenance")
    must(record["execution"]==check["execution"]==replay["execution"]==status["execution"]==run,"identity")
    must(check["status"]==replay["status"]=="PASS","numeric checks")
    must(check["tests"]==record["verdict"]["contrasts"] and status["verdict"]==
         record["verdict"]==read("numerical_results.json")["verdict"]==inv["primary"],"verdict")
    must(replay["sha256"]==record["sha256"] and len(record["sha256"])==15,"replay")
    for p,h in record["sha256"].items():
        must(hashlib.sha256(git("show",head+":"+VAL+p)).hexdigest()==h,p)
    print(json.dumps(dict(status="PASS",archive=head,files=len(paths),bytes=total,sealed=len(sealed))))


if __name__=="__main__":
    main()
