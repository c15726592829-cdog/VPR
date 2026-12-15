"""STABILITY01. Execute from the source commit, writing once to a fresh directory."""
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
from ..GEOMETRY_E002_SIGNAL01.common import dump, git, require
from .study import evaluate

FREEZE = "26e872f4887b798fe1c05d4c39124a3694220b46"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01"


def run(out):
    sha = git("rev-parse","HEAD").decode().strip()
    design = git("show",FREEZE+":"+SRC+"/design.json")
    cfg = json.loads(design)
    require(git("rev-parse",FREEZE+"^").decode().strip() == cfg["base"], "parent")
    git("merge-base","--is-ancestor",FREEZE,sha)
    require(not git("status","--porcelain"), "dirty checkout")
    require(not git("diff","--name-only",FREEZE,sha,"--",SRC+"/design.json",SRC+"/PROTOCOL.md",
                    "validation","research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01"), "changed study source or evidence")
    dump(out/"provenance.json", dict(execution_commit=sha, protocol_commit=FREEZE, config=cfg,
        protocol_sha256=hashlib.sha256(git("show",FREEZE+":"+SRC+"/PROTOCOL.md")).hexdigest(),
        design_sha256=hashlib.sha256(design).hexdigest(), python=platform.python_version(),
        numpy=np.__version__, system=platform.system(), arch=platform.machine(), numeric_threads=1))

    def monitor(stage, fold, count):
        size = sum(f.stat().st_size for f in out.iterdir())
        print(stage, fold, count, round(time.process_time(), 4), size, flush=True)
        require(size < cfg["limits"]["new_bytes"]//4 and time.process_time()<3600, "safety cutoff")

    monitor("start", -1, 0)
    result = evaluate(cfg, out, monitor)
    monitor("complete", 4, result["planned"])
    dump(out/"execution_status.json", dict(run=cfg["run"], status="EXECUTED_PENDING_REVIEW",
        scope=cfg["scope"], scientific_review="PENDING", human_calibration="NOT_PLANNED",
        matrix_cases=8, real=result, cpu_seconds=time.process_time(), wall_seconds=time.perf_counter()-START,
        gpu_jobs=0, model_forward=0, generated_tokens=0, backprop=0, training=0, updates=0))


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    try:
        run(dest)
    except Exception as exc:
        dump(dest/"STOP.json", dict(status="STOPPED", error=type(exc).__name__, cpu_seconds=time.process_time()))
        raise
