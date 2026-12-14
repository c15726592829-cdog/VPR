"""CPU-only analysis. Before invoking, use the one-thread settings in PROTOCOL.md."""
import os
import time
import sys
START = time.perf_counter()
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "OMP_NUM_THREADS","OMP_THREAD_LIMIT","RAYON_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"

import csv
import gzip
import io
import json
import platform
import subprocess
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import scipy
from scripts.verify_s3 import ROOT, FINAL, G32, CODE, digest, git_reader, verify
from .analysis import labels_data, main_grid, bootstrap, nested
from .geometry import require
from .audit import rational, independently_check

HERE = Path(__file__).resolve().parent
FREEZE = "945d34a875bc7c4bf00486384aaf05d2bc358787"
CODEDIR = HERE.relative_to(ROOT).as_posix()


def cast(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v).__name__)


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value,f,allow_nan=False,default=cast,indent=2)
        f.write("\n")


@contextmanager
def compressed(path, expected):
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                compresslevel=5, mtime=0) as z, io.TextIOWrapper(z, encoding="utf8", newline="") as stream:
        writer, n = None, 0
        def emit(obj):
            nonlocal writer, n
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(obj),lineterminator="\n")
                writer.writeheader()
            writer.writerow(obj)
            n += 1
        yield emit
        require(n == expected, f"{path.name} coverage {n} of {expected}")


def execute(out):
    config = json.loads((HERE/"design.json").read_bytes())
    cap = config["resources"]
    run = config["run"]
    git = lambda *args: subprocess.check_output(["git","-C",str(ROOT),*args])
    commit = git("rev-parse","HEAD").decode().strip()
    require(not git("status","--porcelain","--",CODEDIR,"tests/test_s3_geometry_e002.py",
                    "scripts/verify_s3.py",CODE.rsplit("/",1)[0]+"/T001/geometry.py"),"modified sources")
    require(git("rev-parse",FREEZE+"^").decode().strip()==config["baseline"],"basis")
    git("merge-base","--is-ancestor",FREEZE,commit)
    require(not git("diff","--name-only",config["baseline"],commit,"--",
                    "validation", "scripts", CODE.rsplit("/",1)[0]+"/T001"), "frozen dependency change")
    with git_reader() as blob:
        for file in ("PROTOCOL.md","design.json"):
            require(blob(FREEZE,CODEDIR+"/"+file)==(HERE/file).read_bytes(),"protocol changed")
        evidence = verify(blob)
        data = blob(G32,FINAL+"/labeled_score_dataset.json")
        require(blob(config["baseline"],FINAL+"/labeled_score_dataset.json")==data and
                digest(data)==config["table_sha256"],"table identity")
        rows = json.loads(data)
        original = json.loads(blob(G32,FINAL+"/formal_analysis.json"))
    meta = dict(run=run,execution_commit=commit,protocol_commit=FREEZE,baseline=config["baseline"],
                input_sha256=digest(data),protocol_sha256=digest((HERE/"PROTOCOL.md").read_bytes()),
                design_sha256=digest((HERE/"design.json").read_bytes()),python=sys.version.split()[0],
                os=platform.system(),machine=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,
                human="PENDING",scope="POST_HOC_EXPLORATORY",cpu_processes=1,numeric_threads=1,
                gpu_jobs=0,model_forward=0,generated=0,backprop=0,updates=0)
    save(out/"provenance.json",meta)
    save(out/"input_checks.json",evidence)
    raw, groups = labels_data(rows)
    def monitor(stage, rep):
        if rep % 10 and rep != -1:
            return
        used = sum(x.stat().st_size for x in out.iterdir() if x.is_file())
        require(used < cap["additional_bytes_max"]//2 and time.process_time()<cap["cpu_hours_max"]*3600-60,
                "resource cutoff")
        if rep%100==0 or rep==-1:
            print(stage,rep,round(time.process_time(),3),used,flush=True)
    save(out/"exact.json",rational())
    monitor("point",0)
    points, reference = main_grid(raw,groups)
    save(out/"points.json",points)
    save(out/"point_verification.json",independently_check(rows,points,original))
    monitor("point_verified",0)
    with compressed(out/"nested.csv.gz",36*(4+3*config["permutations"])) as emit:
        save(out/"nested_summary.json",nested(raw,reference,config,emit,monitor))
    with compressed(out/"bootstrap.csv.gz",36*config["bootstrap"]) as emit, \
         compressed(out/"paired.csv.gz",2*config["bootstrap"]) as contrast:
        result = bootstrap(raw,points,config,emit,contrast,monitor)
        save(out/"bootstrap_summary.json",result)
    monitor("complete",0)
    save(out/"execution_status.json",dict(run=run,status="EXECUTED_PENDING_REVIEW",
        observed_point_cells=36,sensitivity_cells=72,bootstrap_repeats=2000,
        bootstrap_rows=72000,paired_rows=4000,nested_rows=10944,
        cpu_seconds=time.process_time(),wall_seconds=time.perf_counter()-START,
        payload_bytes_before_status=sum(p.stat().st_size for p in out.iterdir()),
        human="PENDING",scientific_review="PENDING"))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        execute(out)
    except Exception as error:
        save(out/"STOP.json",dict(status="STOPPED",reason=type(error).__name__,
                                   cpu_seconds=time.process_time()))
        raise
