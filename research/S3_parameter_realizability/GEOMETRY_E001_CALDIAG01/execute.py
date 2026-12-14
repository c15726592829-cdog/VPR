"""Run one bounded stage on the CPU server. Never call the original model entry points."""
import importlib.metadata
import os
import platform
import resource
import runpy
import time
from datetime import datetime, timezone
from common import HERE, SRC, OUT, PUBLIC, read, save, require, sys, digest, BASE, FREEZE

stages = {"inventory", "restricted", "geometry_diag", "subsets", "resampling", "checks", "mechanisms"}
stage, commit = sys.argv[1:]
require(stage in stages and len(commit) == 40, "STAGE_OR_ID")
require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU_ONLY")
require(all(os.getenv(k) == "1" for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"]), "THREAD_CAP")
if "RUN" in os.environ:
    from pathlib import Path
    require(not OUT.is_relative_to(Path(os.environ["RUN"]).resolve()), "EVIDENCE_IS_READ_ONLY")
require(len(os.sched_getaffinity(0)) <= 2, "AFFINITY_LIMIT")
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3601))
resource.setrlimit(resource.RLIMIT_FSIZE, (48 << 20, 48 << 20))
PUBLIC.mkdir(mode=0o700, exist_ok=True)
if stage != "inventory":
    require(read(PUBLIC/"FROZEN_G32_INVENTORY.json")["status"] == "PASS", "BASE_GATE")
usage = lambda: sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
require(usage() < 500 * 2**20, "DISK_RESERVE")
start = time.monotonic()
stamp = lambda: datetime.now(timezone.utc).isoformat()
record = dict(stage=stage, source_commit=commit, base=BASE, design_commit=FREEZE, started=stamp(),
              module_sha256=digest(HERE/(stage+".py")), common_sha256=digest(HERE/"common.py"),
              python=platform.python_version(), packages={k:importlib.metadata.version(k)
              for k in ["numpy","scipy","math-verify","tokenizers","transformers","pyarrow"]},
              affinity_limit=len(os.sched_getaffinity(0)), BLAS_threads=1, status="INCOMPLETE")
try:
    runpy.run_path(str(HERE/(stage+".py")), run_name="__main__")
    record["status"] = "PASS"
except Exception as e:
    record["error_type"] = type(e).__name__
    raise
finally:
    usage_stats = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(cpu_seconds=sum(r.ru_utime+r.ru_stime for r in [usage_stats, children]),
                  max_rss_KiB=usage_stats.ru_maxrss, wall_seconds=time.monotonic()-start,
                  finished=stamp(), working_bytes=usage())
    name = "resource_"+stage+"_"+commit[:10]+".json"
    save(name, record)
    print(stage, record["status"], record["cpu_seconds"], record["working_bytes"], flush=True)
