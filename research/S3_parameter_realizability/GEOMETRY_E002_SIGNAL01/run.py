"""Run the frozen CPU diagnostic from a clean source checkout, once per new directory."""
import os
import sys
import time

START=time.perf_counter()
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS","OMP_THREAD_LIMIT","VECLIB_MAXIMUM_THREADS","RAYON_NUM_THREADS"):
    os.environ[name]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["NVIDIA_VISIBLE_DEVICES"]="void"

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
from .common import require, git, dump
from . import real, synthetic

FREEZE="8d5e1f455a83e9e99859af2d7e75432a63e96e9f"
SRC="research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01"


def run(out):
    head=git("rev-parse","HEAD").decode().strip()
    cf=git("show",FREEZE+":"+SRC+"/design.json")
    cfg=json.loads(cf)
    require(git("rev-parse",FREEZE+"^").decode().strip()==cfg["base"],"baseline")
    git("merge-base","--is-ancestor",FREEZE,head)
    require(not git("status","--porcelain","--",SRC,"tests/test_e002_signal.py"),"dirty source")
    require(not git("diff","--name-only",cfg["base"],head,"--","validation"),"evidence changed")
    require(not git("diff","--name-only",FREEZE,head,"--",SRC+"/design.json",SRC+"/PROTOCOL.md"),"freeze")
    real.inputs(cfg)
    dump(out/"provenance.json",dict(execution_commit=head,protocol_commit=FREEZE,
        protocol_sha256=hashlib.sha256(git("show",FREEZE+":"+SRC+"/PROTOCOL.md")).hexdigest(),
        design_sha256=hashlib.sha256(cf).hexdigest(),config=cfg,
        python=platform.python_version(),numpy=np.__version__,system=platform.system(),
        arch=platform.machine(),cpus_for_numeric_work=1))
    def monitor(stage,i):
        size=sum(f.stat().st_size for f in out.iterdir())
        print(stage,i,round(time.process_time(),4),size,flush=True)
        require(size<cfg["limits"]["new_bytes"]//4 and time.process_time()<3600,"safety cutoff")
    monitor("start",0)
    a=time.process_time()
    tab=synthetic.evaluate(cfg,out,monitor)
    b=time.process_time()
    require(len(tab)==100,"synthetic coverage")
    diag=real.evaluate(cfg,out,monitor)
    t=time.process_time()
    monitor("complete",0)
    dump(out/"execution_status.json",dict(run=cfg["run"],scope=cfg["scope"],
        status="EXECUTED_PENDING_REVIEW",scientific_review="PENDING",human_calibration="NOT_PLANNED",
        synthetic=dict(cells=len(tab),replicate_cells=sum(r["reps"] for r in tab),
                  valid=sum(r["valid"] for r in tab),max_identity_error=max(r["identity_error"] for r in tab),
                  flags={s:sum(v==s for row in tab for k,v in row.items() if k.endswith("_flag"))
                         for s in ("OK","CHECK","LOW_SUPPORT")}),
        real=diag,cpu_seconds=time.process_time(),synthetic_cpu_seconds=b-a,real_cpu_seconds=t-b,
        wall_seconds=time.perf_counter()-START,bytes_before_status=sum(f.stat().st_size for f in out.iterdir()),
        gpu_jobs=0,model_forward=0,generated_tokens=0,backprop=0,training=0,updates=0))


if __name__=="__main__":
    out=Path(sys.argv[1]).resolve()
    out.mkdir(parents=True,exist_ok=False)
    try:
        run(out)
    except Exception as exc:
        dump(out/"STOP.json",dict(status="STOPPED",error=type(exc).__name__,cpu_seconds=time.process_time()))
        raise
