"""SEPARATION01. Execute from the source commit, writing once to a fresh directory."""
import os
import sys
import time

START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS",
            "OMP_THREAD_LIMIT","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
from pathlib import Path
import platform
import numpy as np
from ..GEOMETRY_E002_GENERALIZATION01.study import dump, git, require, inputs, write
from .energy import examples
from .sim import simulate
from .panel import panel
from .predict import predict

FREEZE = "1d0bc4ab8f8772c1f4b749af79dbfffdb29be176"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01"


def run(out):
    sha = git("rev-parse","HEAD").decode().strip()
    design = git("show",FREEZE+":"+SRC+"/design.json")
    cfg = json.loads(design)
    require(git("rev-parse",FREEZE+"^^").decode().strip() == cfg["base"], "parent")
    git("merge-base","--is-ancestor",FREEZE,sha)
    require(not git("status","--porcelain"), "dirty checkout")
    require(not git("diff","--name-only",FREEZE,sha,"--",SRC+"/design.json",SRC+"/PROTOCOL.md",
                    "validation","research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01"), "changed study source or evidence")
    dump(out/"provenance.json", dict(execution_commit=sha, protocol_commit=FREEZE, config=cfg,
        protocol_sha256=hashlib.sha256(git("show",FREEZE+":"+SRC+"/PROTOCOL.md")).hexdigest(),
        design_sha256=hashlib.sha256(design).hexdigest(), python=platform.python_version(),
        numpy=np.__version__, system=platform.system(), arch=platform.machine(), numeric_threads=1))

    def monitor(stage, count):
        size = sum(f.stat().st_size for f in out.iterdir())
        print(stage, count, round(time.process_time(), 4), size, flush=True)
        require(size < cfg["limits"]["new_bytes"]//4 and time.process_time()<3600, "safety cutoff")

    monitor("start", 0)
    names,db = inputs(cfg)
    dump(out/"enumeration.json",examples())
    trials,stats = simulate(cfg,monitor)
    tables = {"trials.csv.gz":trials,"simulation.csv":stats}
    tables.update(panel(cfg,names,db,monitor))
    pred,err = predict(cfg,names,db,monitor)
    tables.update(pred)
    for file,values in tables.items():
        write(out/file,values)
    result = dict(records={name:len(values) for name,values in tables.items()},
        simulation_flags=sum(x["flag"]=="CHECK" for x in stats),
        prior_records=1152,max_prior_error=err,
        component_missing=sum(x["status"]!="OK" for x in tables["components.csv"]),
        predictions={s:sum(x["status"]==s for x in tables["predictions.csv.gz"])
                     for s in ("OK","NO_PREDICTOR","ZERO_DIRECTION","NO_TARGET")})
    monitor("complete", len(tables))
    dump(out/"execution_status.json", dict(run=cfg["run"], status="EXECUTED_PENDING_REVIEW",
        scope=cfg["scope"], scientific_review="PENDING", human_calibration="NOT_PLANNED",
        enumeration_cases=5, results=result, cpu_seconds=time.process_time(), wall_seconds=time.perf_counter()-START,
        gpu_jobs=0, model_forward=0, generated_tokens=0, backprop=0, training=0, updates=0))


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    try:
        run(dest)
    except Exception as exc:
        dump(dest/"STOP.json", dict(status="STOPPED", error=type(exc).__name__, cpu_seconds=time.process_time()))
        raise
