"""Verify the PR archive at its pinned SHA. Read Git blob contents, not OS conversions."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
BASE="3a556ae294f5110a604fc8b0ebca1496ccbf41e6"
FREEZE="8d5e1f455a83e9e99859af2d7e75432a63e96e9f"
EXEC="8f276d2fe6306cf0e80dc277925dad4a56337804"
VERIFY="e6fc168a236179825a7fd96104e09dd42816d7b9"
DATA="0d20c65a8dcdac7a94b573562990623b695fc0ae"
SOURCE="research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01"
VAL="validation/RQ03_S3_GEOMETRY_E002_SIGNAL01"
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
                      (EXEC,["run.py","real.py","synthetic.py","common.py"]),
                      (VERIFY,["verify.py"])):
        must(not git("diff","--name-only",sha,head,"--",*[SOURCE+"/"+n for n in files]),sha)
    must(not git("diff","--name-only",EXEC,head,"--","tests/test_e002_signal.py"),"test source")
    numeric=git("ls-tree","-r","--name-only",DATA,VAL).decode().splitlines()
    must(len(numeric)==17 and not git("diff","--name-only",DATA,head,"--",*numeric),"numeric outputs")
    print(json.dumps(dict(status="PASS",archive=head,verified=len(names),bytes=obj["bytes"])))


if __name__=="__main__":
    main()
