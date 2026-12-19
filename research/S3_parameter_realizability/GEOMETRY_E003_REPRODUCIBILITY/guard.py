"""Guarded shared-device execution. Terminate only subprocesses owned by this launch."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from e003 import (HERE, GIB, P, PRIVATE, PUBLIC, check, code_fingerprint, file_sha,
                  models, now, obj, require_lock, save, validate_plan)
from launch import snapshot


def verify(phase,main,small):
    pre=obj(PUBLIC/"preflight.json")
    check(pre["execution_commit"]==Path("source/.execution").read_text().strip() and
          code_fingerprint()==pre["files"],"execution")
    check(models(main,small)==pre["model_sha256"],"model")
    for name,root in (("roster",PUBLIC),("inputs",PRIVATE),("keys",PRIVATE)):
        check(file_sha(root/(name+".json"))==pre[name],"asset")
    validate_plan(obj(PUBLIC/"roster.json"))
    check(phase in P["phases"], "phase")
    if phase=="CD":
        require_lock(os.environ["PUBLISHED_LOCK_SHA256"])
        check(obj(PUBLIC/"AB_resources.json")["success"],"AB incomplete")


def select(samples,prior=None):
    eligible=[d for d in samples[-1] if "H20" in d["gpu"] and d["free_mib"]>=P["start_free_mib"]]
    if prior is None:
        def rank(d):
            return (sum(i["utilization"] for snap in samples for i in snap
                        if d["fingerprint"]==i["fingerprint"]), -d["free_mib"],d["index"])
        selected=sorted(eligible,key=rank)[:4]
    else:
        selected=[d for old in prior for d in eligible if
                  (d["fingerprint"],d["driver"])==(old["fingerprint"],old["driver"])]
    check(len(selected)==4 and len(set(x["fingerprint"] for x in selected))==4,"availability")
    check(len({d["driver"] for d in selected})==1,"driver")
    return selected


def disk():
    # No traversal of unrelated directories or temporary test files.
    sizes=0
    for p in Path(".").rglob("*"):
        try:
            if p.is_file():
                sizes+=p.stat().st_size
        except FileNotFoundError:
            continue
    check(sizes<P["workspace_gib"]*GIB and shutil.disk_usage(".").free>=GIB,"workspace")
    return sizes


def run(phase,main,small):
    rec=PUBLIC/f"{phase}_devices.json"
    check(not rec.exists(),"already started")
    verify(phase,main,small)
    disk()
    prior,used=None,0
    if phase=="CD":
        prior=obj(PUBLIC/"AB_devices.json")["chosen"]
        used=obj(PUBLIC/"AB_resources.json")["wall_s"]
    check(used<P["per_device_seconds"],"budget exhausted")
    samples=[]
    for _ in range(3):
        samples.append(snapshot())
        time.sleep(1)
    chosen=select(samples,prior)
    save(rec,dict(chosen=chosen,snapshots=samples,utc=now(),used_s=used))
    print(phase,"start",[d["index"] for d in chosen],now(),flush=True)
    procs,obs=[],[]
    success=False
    start=time.monotonic()
    try:
        for i,d in enumerate(chosen):
            env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(d["index"]))
            procs.append(subprocess.Popen([sys.executable,"-B",HERE/"generate.py",
                                           phase,str(i),main,small],env=env))
        while True:
            codes=[p.poll() for p in procs]
            check(all(c in (0,None) for c in codes),"worker exit")
            live={d["index"]:d for d in snapshot()}
            line=[]
            for old in chosen:
                d=live[old["index"]]
                check(d["fingerprint"]==old["fingerprint"] and d["driver"]==old["driver"],"device")
                check(d["free_mib"]>=P["stop_free_mib"],"shared memory")
                line.append([d["free_mib"],d["utilization"],d["processes"]])
            elapsed=time.monotonic()-start
            check(used+elapsed<P["per_device_seconds"],"time")
            obs.append([round(elapsed,3),disk(),*line])
            if codes==[0]*4:
                success=True
                break
            time.sleep(2)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        save(PUBLIC/f"{phase}_resources.json",dict(wall_s=time.monotonic()-start,
             success=success,exit_codes=[p.returncode for p in procs],utc=now(),observations=obs,
             columns=["elapsed_s","workspace_bytes","four slots with free_mib, util_pct, process_count"]))
    verify(phase,main,small)
    print(phase,"complete",now(),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
