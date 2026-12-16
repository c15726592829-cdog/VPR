"""Execute CONDITIONAL01 from its own clean checkout. One new output directory."""
import os
import sys
import time
START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for lib in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[lib] = "1"
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import numpy as np

from .policy import ACTIONS, UNIT, context, learn, decide, ensure
from .system import cases, sample, oracle, score, truth
from .statistics import summarize, contrasts, budget

FREEZE = "6d5ae0b434d5893334126731ca4b0a962f7aefb2"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/"


def git(*args):
    return subprocess.check_output(["git",*args])


def dump(path,obj):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write("\n")


def table(path,rows):
    import io
    with path.open("xb") as raw:
        stream = gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=5) \
            if path.suffix==".gz" else raw
        with io.TextIOWrapper(stream,encoding="utf-8",newline="") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            for row in rows:
                ensure(all(np.isfinite(x) for x in row.values() if isinstance(x,(float,np.floating))),"nonfinite")
                writer.writerow(row)


def settings(out):
    sha = git("rev-parse","HEAD").decode().strip()
    ensure(not git("status","--porcelain"),"dirty checkout")
    ensure(git("rev-parse",sha+"^").decode().strip()==FREEZE,"requires execution SHA")
    files = ["design.json","PROTOCOL.md","RESEARCH_DIRECTION.md"]
    for path in files:
        ensure(git("show",sha+":"+SRC+path)==git("show",FREEZE+":"+SRC+path),"protocol")
    cfg = json.loads(git("show",FREEZE+":"+SRC+"design.json"))
    ensure(git("rev-parse",FREEZE+"^").decode().strip()==cfg["base"],"baseline")
    ensure(not set(cfg["source"])&set(cfg["target"]),"question leakage")
    dump(out/"provenance.json",dict(protocol=FREEZE,execution=sha,config=cfg,
         sha256={x:hashlib.sha256(git("show",FREEZE+":"+SRC+x)).hexdigest() for x in files},
         python=platform.python_version(),os=platform.system(),arch=platform.machine(),
         numpy=np.__version__,numeric_threads=1))
    return cfg


def evaluate(cfg,monitor):
    counts,audit,hashes = sample(cfg)
    monitor("exploration",len(audit))
    src,target = map(context,(cfg["source"],cfg["target"]))
    lookup = {tuple(row):k for k,row in enumerate(target)}
    actual = truth(target,cfg["truth_coefficients_i_s_is"])
    plans = []
    for c in cases(cfg):
        index = [lookup[c.i,s] for s in c.states]
        plans.append((c,index,oracle(c,actual[index])))
    ensure(len(plans)==90,"conditions")
    refs = [r for c,index,r in plans]
    records,predictions,calibration = [],[],[]
    for m in cfg["m"]:
        all_models = []
        for r,obs in enumerate(counts[m]):
            estimator = learn(src,obs/m,cfg["features"],cfg["kernel"]["length"],cfg["kernel"]["ridge"])
            fitted = estimator(target)
            all_models.append(fitted)
            for j,(i,s) in enumerate(target.astype(int)):
                for a,label in enumerate(ACTIONS):
                    predictions.append(dict(m=m,rep=r,i=i,s=s,action=label,
                                            **{k:y[j,a] for k,y in fitted.items()}))
        models = {k:np.stack([p[k] for p in all_models]) for k in all_models[0]}
        for name,v in models.items():
            err = v/UNIT-actual/1000
            calibration.append(dict(m=m,method=name,n=err.size,mae=np.abs(err).mean(),
                                    rmse=np.sqrt(np.mean(err**2)),bias=err.mean()))
        for c,index,ref in plans:
            forecasts = {k:y[:,index,:] for k,y in models.items()}
            methods = cfg["methods"]+([cfg["c4_negative"]] if c.group=="C4" else [])
            for method in methods:
                decision = decide(forecasts,method,c.rho,c.cap,cfg["margin"])
                records.extend(score(c,actual[index],ref["min_cost"],method,m,decision))
        monitor("evaluations",len(records))
    seeds,summary,hit = summarize(records)
    budgets,switches = budget(records,refs)
    tables = {"source_counts.csv.gz":audit,"oracle.csv":refs,"forecasts.csv.gz":predictions,
              "prediction_error.csv":calibration,"decisions.csv.gz":records,"seed_summary.csv.gz":seeds,
              "summary.csv":summary,"comparisons.csv":contrasts(cfg,hit),
              "budget_grid.csv":budgets,"budget_switches.csv":switches}
    ensure([len(x) for x in tables.values()]==[3840,90,19200,15,157440,7104,111,51,162,189],"denominators")
    return tables,hashes


def run(out):
    cfg = settings(out)

    def monitor(stage,n):
        used = sum(x.stat().st_size for x in out.iterdir())
        print(stage,n,round(time.process_time(),4),used,flush=True)
        ensure(used<cfg["limits"]["new_bytes"]//4 and time.process_time()<600,"safety stop")

    tables,hashes = evaluate(cfg,monitor)
    dump(out/"draw_hashes.json",hashes)
    for file,rows in tables.items():
        table(out/file,rows)
    monitor("tables",len(tables))
    dump(out/"execution_status.json",dict(run=cfg["run"],status="EXECUTED_PENDING_REVIEW",
         scope=cfg["scope"],scientific_review="PENDING",synthetic_outcomes=64*20*5*256,
         rows={k:len(x) for k,x in tables.items()},cpu_seconds=time.process_time(),
         wall_seconds=time.perf_counter()-START,human_calibration="NOT_PLANNED",
         gpu_jobs=0,llm_forward=0,llm_backprop=0,new_llm_tokens=0,llm_updates=0))


if __name__=="__main__":
    dest = Path(sys.argv[1]).resolve()
    ensure(not dest.is_relative_to(Path.cwd().resolve()),"use external directory")
    dest.mkdir(parents=True,exist_ok=False)
    try:
        run(dest)
    except Exception as error:
        dump(dest/"STOP.json",dict(status="STOPPED",reason=type(error).__name__))
        raise
