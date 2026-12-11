"""Select the approved H20, then start one separately authorized EXEC01 stage."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import subprocess

from .pilot import APPROVAL, DESIGN, EXEC01_DESIGN, PREREQUISITES, digest_file, read, read_receipt, require, write


SEED_RECORD = Path("validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01/seed_commitment.json")


def smi(*args):
    output = subprocess.check_output(("nvidia-smi", *args, "--format=csv,noheader,nounits"), text=True)
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def inventory():
    busy = Counter(row[0] for row in smi("--query-compute-apps=gpu_uuid") if row)
    return [{"index": int(index), "uuid_sha256": hashlib.sha256(uuid.encode()).hexdigest(),
             "name": name, "total_mib": int(total), "free_mib": int(free), "utilization_pct": int(load),
             "driver": driver, "compute_processes": busy[uuid]}
            for index, uuid, name, total, free, load, driver in
            smi("--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,driver_version")]


def launch(args):
    os.umask(0o077)
    approved = read(args.authority)
    require(approved.get("task") == read(EXEC01_DESIGN)["task"]
            and approved["scopes"].get(APPROVAL[args.stage]) == "APPROVED", "STAGE_NOT_AUTHORIZED")
    sha = subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip()
    plan_sha, design_sha = digest_file(EXEC01_DESIGN), digest_file(DESIGN)
    require(sha == approved["execution_commit"] and plan_sha == approved["exec01_design_sha256"]
            and design_sha == approved["design_sha256"], "AUTHORITY_NOT_BOUND_TO_CHECKOUT")
    stage_root = args.run / "stages"
    if args.stage == "certify":
        stage_root.mkdir(mode=0o700, exist_ok=True)
    for parent in PREREQUISITES[args.stage]:
        read_receipt(stage_root, parent, design_sha, sha, plan_sha)
    control = args.run / f"launch_{args.stage}"
    control.mkdir(mode=0o700)
    before = datetime.now(timezone.utc)
    devices = inventory()
    resource = read(EXEC01_DESIGN)["resource"]
    candidates = [d for d in devices if "H20" in d["name"] and d["free_mib"] >= resource["initial_free_gib"]*1024]
    if args.stage != "certify":
        earlier = read(args.run / "launch_certify" / "inventory.json")["selected"]
        candidates = [d for d in candidates if d["uuid_sha256"] == earlier["uuid_sha256"]
                      and d["index"] == earlier["index"] and d["driver"] == earlier["driver"]]
    selected = min(candidates, key=lambda d: (d["utilization_pct"], -d["free_mib"], d["index"]), default=None)
    write(control/"inventory.json", {"devices": devices, "eligible_count": len(candidates), "selected": selected})
    if selected is None:
        write(control/"launcher_result.json", {"exit_code": None, "status": "RESOURCE_BLOCKED",
                                             "reason": "NO_APPROVED_H20_WITH_SUFFICIENT_FREE_MEMORY"})
        return 1

    seconds = resource["max_gpu_seconds"][args.stage]
    jvp_limit = approved["extra_jvp_max_calls"] if args.stage == "score" else 0
    record = {"status": "APPROVED", "scope": APPROVAL[args.stage], "approval_id": approved["approval_id"],
              "execution_commit": sha, "exec01_design_sha256": plan_sha, "design_sha256": design_sha,
              "not_before_utc": before.isoformat(), "expires_utc": (before+timedelta(seconds=seconds)).isoformat(),
              "max_seconds": seconds, "gpu_count": 1, "physical_gpu_index": selected["index"],
              "gpu_uuid_sha256": selected["uuid_sha256"], "driver": selected["driver"], "extra_jvp_max_calls": jvp_limit,
              "allocator_gib": resource["allocator_gib"], "initial_free_gib": resource["initial_free_gib"],
              "stop_free_gib": resource["stop_free_gib"]}
    seed_args = []
    if args.stage in ("sample", "replay"):
        require(digest_file(args.run/"seed.bin") == approved["seed_sha256"] == read(SEED_RECORD)["seed_sha256"],
                "PRECOMMITTED_SEED_MISMATCH")
        require(approved["seed_commitment_commit"] == sha, "SEED_COMMITMENT_NOT_RECORDED")
        record["seed_sha256"] = approved["seed_sha256"]
        record["seed_commitment_commit"] = approved["seed_commitment_commit"]
        seed_args = ["--seed-file", str(args.run/"seed.bin")]
    permit = control / "approval.json"
    write(permit, record, durable=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(selected["index"]), EXEC01_DRIVER=selected["driver"],
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(Path.cwd()/"src"))
    command = ("timeout", "--kill-after=5s", f"{seconds-5}s", str(args.python), "-u", "-m",
               "research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot", args.stage,
               "--authorization", str(permit), "--execution-commit", sha, "--result-root", str(stage_root),
               "--e001-source", str(args.source), "--model-snapshot", str(args.snapshot), *seed_args)
    with (control/"execution.log").open("wb") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
    end = datetime.now(timezone.utc)
    checked = stage_root / args.stage / "COMPLETE.json"
    state = "EXECUTED" if result.returncode == 0 and checked.is_file() else "STOPPED"
    write(control/"launcher_result.json", {"exit_code": result.returncode, "status": state,
          "begin_utc": before.isoformat(), "end_utc": end.isoformat(), "elapsed_seconds": (end-before).total_seconds()},
          durable=True)
    return result.returncode if result.returncode else int(state != "EXECUTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(APPROVAL))
    for name in ("run", "authority", "python", "source", "snapshot"):
        parser.add_argument("--" + name, required=True, type=Path)
    raise SystemExit(launch(parser.parse_args()))


if __name__ == "__main__":
    main()
