"""Verify the PR archive at its pinned SHA. Read Git blob contents, not OS conversions."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
BASE="5eac820618fe5fb52d7c52664f6d78718663fb17"
FREEZE="1d0bc4ab8f8772c1f4b749af79dbfffdb29be176"
EXEC="a6fbd86f5e359eb57f9fafe301e2020813f1166a"
VERIFY="61edc1d4d4d3a4f9b2a751cb1c98d75e46b61a9c"
DATA="c33f011e4ef68674ea47ff3e8116d7fdfc617ab3"
SOURCE="research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01"
VAL="validation/RQ03_S3_GEOMETRY_E002_SEPARATION01"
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
                      (EXEC,["run.py","energy.py","sim.py","panel.py","predict.py"]),
                      (VERIFY,["verify.py"])):
        must(not git("diff","--name-only",sha,head,"--",*[SOURCE+"/"+n for n in files]),sha)
    must(not git("diff","--name-only",EXEC,head,"--","tests/test_e002_separation.py"),"test source")
    numeric=git("ls-tree","-r","--name-only",DATA,VAL).decode().splitlines()
    must(len(numeric)==18 and not git("diff","--name-only",DATA,head,"--",*numeric),"numeric outputs")
    print(json.dumps(dict(status="PASS",archive=head,verified=len(names),bytes=obj["bytes"])))


if __name__=="__main__":
    main()
