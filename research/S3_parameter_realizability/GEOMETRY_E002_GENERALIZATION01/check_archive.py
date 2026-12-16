"""Verify the PR archive at its pinned SHA. Read Git blob contents, not OS conversions."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
BASE="c6bc6d56a6bf6ca2fef77be010f723cf32cda970"
FREEZE="2281644654934331f38573dc385ef4eeaf75929c"
EXEC="50c0ab59884fc44a5f944eb4d6977e193fa501d8"
VERIFY="eb14eeee1a75c1972eed1cc3fdd26107fc2ffbe3"
DATA="7a89150548c620a6a29f8df70e14b07f582a99ad"
SOURCE="research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01"
VAL="validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01"
INDEX=VAL+"/artifact_manifest.json"


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def must(value,name):
    if not value:
        raise ValueError(name)


def main():
    head=git("rev-parse","HEAD").decode().strip()
    obj=json.loads(git("show",head+":"+INDEX))
    chain=[BASE,FREEZE,EXEC,VERIFY,DATA,head]
    for lo,hi in zip(chain,chain[1:]):
        git("merge-base","--is-ancestor",lo,hi)
    must([obj[k] for k in ("base","freeze","execution","verification","numerical_archive")]==chain[:-1],
         "lineage")
    names=set(git("diff","--name-only","-z",BASE,head).decode().strip("\0").split("\0"))
    names.remove(INDEX)
    must(sorted(names)==[item["path"] for item in obj["files"]],"inventory")
    must(len(names)==obj["count"] and sum(item["bytes"] for item in obj["files"])==obj["bytes"],"size")
    for item in obj["files"]:
        p=item["path"]
        must(not p.startswith("validation/") or p.startswith(VAL+"/"),"historical evidence")
        b=git("show",head+":"+p)
        must(item["bytes"]==len(b) and item["sha256"]==hashlib.sha256(b).hexdigest(),p)
    for sha,files in ((FREEZE,["PROTOCOL.md","design.json"]),
                      (EXEC,["run.py","core.py","analysis.py","study.py"]),
                      (VERIFY,["verify.py"])):
        must(not git("diff","--name-only",sha,head,"--",*[SOURCE+"/"+n for n in files]),sha)
    must(not git("diff","--name-only",EXEC,head,"--","tests/test_e002_generalization.py"),"test source")
    numeric=git("ls-tree","-r","--name-only",DATA,VAL).decode().splitlines()
    must(len(numeric)==19 and not git("diff","--name-only",DATA,head,"--",*numeric),"numeric outputs")
    must(not git("diff","--name-only",DATA,head,"--",SOURCE+"/review_tables.py"),"table code")
    print(json.dumps(dict(status="PASS",archive=head,verified=len(names),bytes=obj["bytes"])))


if __name__=="__main__":
    main()
