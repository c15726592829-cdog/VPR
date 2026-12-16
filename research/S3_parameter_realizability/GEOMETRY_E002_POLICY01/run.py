"""Single-threaded synthetic policy study. A fresh directory outside the checkout is required."""
import os
import sys
import time
START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from .actor import require
from .train import fit

FREEZE = "aab49fc0d2b849fa36ab158673d73886fd7ba1a2"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/"


def git(*args):
    return subprocess.check_output(["git",*args])


def dump(path,obj):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.tolist())
        f.write("\n")


def table(path,rows):
    with path.open("xb") as raw:
        stream = gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=5) \
            if path.suffix==".gz" else raw
        with io.TextIOWrapper(stream,encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            for row in rows:
                require(all(np.isfinite(x) for x in row.values() if isinstance(x,(float,np.floating))),"nonfinite")
                writer.writerow(row)


def run(out):
    sha = git("rev-parse","HEAD").decode().strip()
    require(git("rev-parse","HEAD^").decode().strip()==FREEZE and not git("status","--porcelain"),"source")
    cfg = json.loads(git("show",FREEZE+":"+SRC+"design.json"))
    require(git("rev-parse",FREEZE+"^").decode().strip()==cfg["base"],"ancestry")
    paths = [SRC+name for name in ["design.json","PROTOCOL.md"]]
    require(not git("diff","--name-only",FREEZE,sha,"--",*paths,"validation"),"evidence")
    require(set(cfg["source"]).isdisjoint(cfg["target"]) and
            set(cfg["prices"]).isdisjoint(cfg["unseen_prices"]),"leakage")
    dump(out/"provenance.json",dict(execution=sha,freeze=FREEZE,config=cfg,
         sha256={p:hashlib.sha256(git("show",FREEZE+":"+p)).hexdigest() for p in paths},
         python=platform.python_version(),numpy=np.__version__,os=platform.system(),
         arch=platform.machine(),threads=1))

    def monitor(stage,n):
        used = sum(p.stat().st_size for p in out.iterdir())
        print(stage,n,round(time.process_time(),4),used,flush=True)
        require(time.process_time()<900 and used<cfg["limits"]["new_bytes"]//4,"safety cutoff")

    frozen,records,receipts = {},[],[]
    for arm in cfg["arms"]:
        for r in range(cfg["seeds"]):
            models,trace,identity = fit(arm,r,cfg["source"],cfg["prices"],cfg["budgets"])
            receipts.append(identity)
            records.extend(trace)
            for step,theta in models.items():
                for a in theta:
                    a.flags.writeable = False
                frozen[arm,r,step] = theta
            monitor(arm,r+1)
    require(len(frozen)==144 and len(records)==24576,"training grid")
    for r in range(16):
        group = receipts[r::16]
        require(len({x["draw"] for x in group})==1 and
                group[0]["parameters_0"]==group[2]["parameters_0"],"pairing")
    table(out/"training.csv.gz",records)
    table(out/"receipts.csv",receipts)
    monitor("locked",len(frozen))
    from .evaluate import evaluate_all,summarize
    refs,pi,results = evaluate_all(cfg,frozen)
    seeds,summary,contrasts = summarize(cfg,results)
    tables = {"oracle.csv":refs,"policies.csv.gz":pi,"evaluations.csv.gz":results,
              "seed_summary.csv.gz":seeds,"summary.csv":summary,"contrasts.csv":contrasts}
    require(list(map(len,tables.values()))==[100,100800,48000,1920,480,84],"evaluation grid")
    for file,rows in tables.items():
        table(out/file,rows)
    monitor("verified_grid",len(results))
    dump(out/"execution_status.json",dict(run=cfg["run"],status="EXECUTED_PENDING_REVIEW",
         scope=cfg["scope"],scientific_review="PENDING",synthetic_episodes=sum(r["n"] for r in records),
         sampled_probes=sum(r["asks"] for r in records),rows={"training.csv.gz":len(records),
         "receipts.csv":len(receipts),**{n:len(v) for n,v in tables.items()}},
         cpu_seconds=time.process_time(),wall_seconds=time.perf_counter()-START,
         human_calibration="NOT_PLANNED",gpu_jobs=0,llm_generation=0,llm_training=0,llm_updates=0))


if __name__=="__main__":
    out = Path(sys.argv[1]).resolve()
    require(not out.is_relative_to(Path.cwd().resolve()),"external folder")
    out.mkdir(parents=True,exist_ok=False)
    try:
        run(out)
    except Exception as err:
        dump(out/"STOP.json",dict(status="STOPPED",reason=type(err).__name__))
        raise
