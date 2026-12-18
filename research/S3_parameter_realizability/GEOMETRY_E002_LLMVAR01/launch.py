"""Guarded two-H20 launch. Uses only child processes it owns, never resumes a partial batch."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (CFG, GIB, HERE, PLAN, PRIVATE, PUBLIC, check, file_sha, now, obj,
                    save, sha)
from prepare import model_files


def snapshot():
    def query(kind, spec):
        out = subprocess.check_output(["nvidia-smi", "--query-" + kind + "=" + spec,
                                      "--format=csv,noheader,nounits"], text=True, timeout=10)
        return [r.split(", ") for r in out.strip().splitlines() if r]
    processes = [p[0] for p in query("compute-apps", "gpu_uuid,pid")]
    rows = query("gpu", "index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu")
    return [dict(index=int(i), fingerprint=sha(uid.encode())[:20], gpu=name, driver=driver,
                 total_mib=int(total), free_mib=int(free), utilization=int(util),
                 processes=processes.count(uid)) for i, uid, name, driver, total, free, util in rows]


def verify_inputs(model_dir, split):
    pre = obj(PUBLIC / "preflight.json")
    check(pre["model_sha256"] == model_files(model_dir), "model integrity")
    check(pre["design_sha256"] == file_sha(PLAN), "protocol integrity")
    check(pre["roster_sha256"] == file_sha(PUBLIC / "roster.json"), "roster integrity")
    check(pre["private_sha256"] == file_sha(PRIVATE / "questions.json"), "question integrity")
    check(shutil.disk_usage(".").free >= CFG["work_disk_gib"] * GIB, "disk reserve")
    if split == "test":
        path = PUBLIC / "commitment.json"
        check(file_sha(path) == os.environ["PUBLISHED_LOCK_SHA256"], "published hash")
        for name, digest in obj(path).items():
            check(digest == file_sha(PUBLIC / name), "commitment")
    else:
        check(split == "fit", "unknown phase")


def run(model_dir, split):
    verify_inputs(model_dir, split)
    gate = PUBLIC / f"{split}_devices.json"
    check(not gate.exists(), "phase previously started")
    samples = []
    for _ in range(3):
        samples.append(snapshot())
        time.sleep(1)
    eligible = [r for r in samples[-1] if "H20" in r["gpu"] and
                r["free_mib"] >= CFG["start_free_gib"] * 1024]
    if split == "fit":
        def rank(row):
            return (sum(r["utilization"] for snap in samples for r in snap
                        if r["index"] == row["index"]), -row["free_mib"])
        chosen = sorted(eligible, key=rank)[:2]
        used = 0.
    else:
        prior = obj(PUBLIC / "fit_devices.json")["chosen"]
        chosen = [r for p in prior for r in eligible if (r["fingerprint"], r["driver"]) ==
                  (p["fingerprint"], p["driver"])]
        used = obj(PUBLIC / "fit_resources.json")["wall_s"]
    check(len(chosen) == 2 and chosen[0]["fingerprint"] != chosen[1]["fingerprint"], "availability")
    check(used < CFG["per_device_s"], "time exhausted")
    save(gate, dict(utc=now(), snapshots=samples, chosen=chosen, used_s=used))
    print("start", now(), split, [r["index"] for r in chosen], flush=True)
    procs, metrics = [], []
    t = time.monotonic()
    success = False
    try:
        for i, gpu in enumerate(chosen):
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu["index"]))
            procs.append(subprocess.Popen([sys.executable, "-B", HERE / "worker.py",
                                           model_dir, split, str(i)], env=env))
        while True:
            states = [p.poll() for p in procs]
            check(all(code in (None, 0) for code in states), "child failed")
            check(time.monotonic() - t + used < CFG["per_device_s"], "time limit")
            check(sum(p.stat().st_size for p in Path(".").rglob("*") if p.is_file())
                  < CFG["work_disk_gib"] * GIB, "working disk")
            live = {r["index"]: r for r in snapshot()}
            obs = [live[r["index"]] for r in chosen]
            for r, expected in zip(obs, chosen):
                check(r["fingerprint"] == expected["fingerprint"], "device")
                check(r["free_mib"] >= 1024 * CFG["stop_free_gib"], "free memory")
            metrics.append([round(time.monotonic() - t, 3)] +
                           [[r["free_mib"], r["utilization"], r["processes"]] for r in obs])
            if states == [0, 0]:
                success = True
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
        save(PUBLIC / f"{split}_resources.json", dict(wall_s=time.monotonic()-t, completed=success,
             exit_codes=[p.returncode for p in procs], utc=now(), observations=metrics,
             columns=["elapsed_s", "per_replica_free_mib_util_percent_processes"]))
    print("complete", split, now(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
