"""Read-only integrity and denominator checks on a committed CALDIAG01 archive."""
import csv
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).resolve().parent.relative_to(ROOT).as_posix()
EVIDENCE="validation/RQ03_S3_GEOMETRY_E001_CALDIAG01"
BASE="930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def require(condition,message):
    if not condition:
        raise ValueError(message)


def data(file):
    return git("show",f"HEAD:{EVIDENCE}/{file}")


def load(file):
    return json.loads(data(file+".json"))


def verify():
    payload=data("artifact_manifest.json")
    manifest=json.loads(payload)
    require(manifest["base_commit"]==BASE, "Base")
    before=git("diff","--name-only",BASE,"HEAD","--","experiments","src","validation","research").decode().splitlines()
    require(all(f.startswith((CODE+"/",EVIDENCE+"/")) or f=="research/S3_parameter_realizability/README.md"
                for f in before),"Unexpected historical edits")
    tracked=set(git("ls-tree","-r","--name-only","HEAD","--",CODE,EVIDENCE,
                    "PROJECT_STATUS.md","research/S3_parameter_realizability/README.md").decode().splitlines())
    items=manifest["files"]
    require(len(items)==len(tracked)-1 and {r["path"] for r in items}==
            tracked-{EVIDENCE+"/artifact_manifest.json"},"File list")
    for row in items:
        raw=git("show","HEAD:"+row["path"])
        require(hashlib.sha256(raw).hexdigest()==row["sha256"] and len(raw)==row["bytes"],row["path"])
    status=load("execution_status")
    require(status["human"]["completed_pairs"]==0 and status["human"]["adjudication"]=="PENDING",
            "Human-state mismatch")
    for s in status["stages"]:
        stage,rev=s["stage"],s["source_commit"]
        receipt=load("resource_"+stage+"_"+rev[:10])
        require(receipt["source_commit"]==rev and receipt["status"]==s["status"]=="PASS","Receipt")
        for name,key in [(stage,"module_sha256"),("common","common_sha256")]:
            obj=git("show",f"{rev}:{CODE}/{name}.py")
            require(hashlib.sha256(obj).hexdigest()==receipt[key],"Stage identity")
    inventory=load("FROZEN_G32_INVENTORY")
    require(sum(s["selected"] for s in inventory["strata"])==65 and
            sum(s["denominator"] for s in inventory["strata"])==768,"Review denominator")
    audit=load("bootstrap_audit")
    intervals=0
    for view in audit["views"].values():
        require(view["replicates"]==sum(view["main"]["patterns"].values())==2000,"Bootstrap count")
        for item in view["original_intervals"]["stratified_primary_intervals"].values():
            require(item["interval"][0]<0<item["interval"][1],"Primary conclusion")
            intervals+=1
    require(intervals==12,"View count")
    with gzip.open(io.BytesIO(data("subsample_cells.csv.gz")),"rt",encoding="utf8") as handle:
        n=sum(1 for _ in csv.DictReader(handle))
    require(n==load("finite_sample_summary")["cells"]==load("numerical_results")["subsample_cells"]==94224,
            "Subsample rows")
    print("PASS",len(items),"hashes,",n,"cells,",intervals,"adjusted intervals crossing zero")
    print("manifest",hashlib.sha256(payload).hexdigest())


if __name__=="__main__":
    verify()
