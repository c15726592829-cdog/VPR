"""Offline price-mask correction. Read only the sealed first export. No fitting or sampling."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from .run import git,dump,table
from .actor import require
from .evaluate import evaluate,summarize,mask60

INITIAL = "validation/RQ03_S3_GEOMETRY_E002_POLICY01/initial/"
SEALED = "09301cd9cabe997e059a20a0444a5dca14a699d0"
EXEC = "4ed8f6bf90ee97dc8029b8aed23ec5d9cd2986a3"
CHANGED = {"evaluations.csv.gz","summary.csv","seed_summary.csv.gz","contrasts.csv"}


def read(name):
    path = Path(INITIAL)/name
    with (gzip.open(path,"rt",encoding="utf8") if name.endswith(".gz") else path.open(encoding="utf8")) as f:
        return list(csv.DictReader(f))


def policies():
    trees = {}
    for row in read("policies.csv.gz"):
        if row["arm"]=="FULL":
            idx = (int(row["rep"]),int(row["step"]))
            trees.setdefault(idx,[]).append((tuple(int(row[k]) for k in ("i","l","b","t","h1","h2")),
                                            [float(row[k]) for k in ("L","R","ASK")]))
    result = {}
    for key,rows in trees.items():
        keys,values = zip(*rows)
        masked = mask60(keys,np.array(values))
        for (i,l,b,t,u,v),p in zip(keys,masked,strict=True):
            result.setdefault((*key,i,l,b),[]).append(p)
    require(len(result)==4800,"masked tree count")
    return {k:np.array(v) for k,v in result.items()}


def correct(out):
    active = git("rev-parse","HEAD").decode().strip()
    require(not git("status","--porcelain") and git("rev-parse","HEAD^").decode().strip()==SEALED,"source")
    cfg = json.loads((Path(INITIAL)/"provenance.json").read_bytes())["config"]
    original = json.loads((Path(INITIAL)/"execution_status.json").read_bytes())
    for k in [*original["rows"],"provenance.json","execution_status.json"]:
        file = Path(INITIAL)/k
        require(file.read_bytes()==git("show",SEALED+":"+INITIAL+k),k)
        if k not in CHANGED and k!="execution_status.json":
            shutil.copyfile(file,out/k)
    oracle = {(int(t["i"]),int(t["l"]),int(t["b"])):t for t in read("oracle.csv")}
    pi = policies()
    records = []
    for row in read("evaluations.csv.gz"):
        rec = {k:(v if k in ("arm","mode") else int(v) if k in ("rep","step","i","l","b","below")
                  else float(v)) for k,v in row.items()}
        if rec["arm"]=="MASK60":
            i,l,b = rec["i"],rec["l"],rec["b"]
            p = pi[rec["rep"],rec["step"],i,l,b]
            if rec["mode"]=="greedy":
                p = np.eye(3)[p.argmax(1)]
            val = evaluate(i,l,b,p)
            ref = oracle[i,l,b]
            rec.update(**val,regret=float(ref["opt"])-val["net"],depth_delta=val["net"]-float(ref["depth"]))
        records.append(rec)
    seeds,summary,contrasts = summarize(cfg,records)
    audit = {}
    for name,rows,n in [("evaluations.csv.gz",records,9600),("seed_summary.csv.gz",seeds,384),
                        ("summary.csv",summary,96),("contrasts.csv",contrasts,12)]:
        orig = read(name)
        affected = 0
        for x,y in zip(orig,rows,strict=True):
            col = "other" if name=="contrasts.csv" else "arm"
            require(x[col]==y[col],"identity")
            if x[col]=="MASK60":
                affected += 1
            else:
                require(all(str(y[k])==v for k,v in x.items()),("unrelated change",name))
        require(affected==n,"scope")
        audit[name]=dict(in_scope=affected,unchanged_outside=len(rows)-affected,
                         initial_sha256=hashlib.sha256((Path(INITIAL)/name).read_bytes()).hexdigest())
        table(out/name,rows)
    original.update(training_commit=EXEC,mask_correction_commit=active,
                    first_export_commit=SEALED,pre_correction_issue="MASK60 was encoded as 65",
                    correction_cpu_seconds=time.process_time(),additional_episodes=0)
    dump(out/"execution_status.json",original)
    dump(out/"correction.json",dict(source=SEALED,correction=active,status="CORRECTED_PENDING_CHECK",
                                  method="lookup recorded FULL history probabilities at l=60",scope=audit))
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    dest = Path(sys.argv[1]).resolve()
    require(not dest.is_relative_to(Path.cwd().resolve()),"external folder")
    dest.mkdir(parents=True,exist_ok=False)
    correct(dest)
