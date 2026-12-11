"""Bind an approved stage to its frozen checkout and actual H20 identity."""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file, read, require, verify_checkout


ROOT = Path(__file__).resolve().parents[3]
DESIGN = Path(__file__).with_name("design.json")


def permit(path, scope, commit, *, gpu=False):
    approval = read(path)
    require(approval.get("status") == "APPROVED" and approval.get("scope") == scope,
            "STAKEHOLDER_APPROVAL_REQUIRED")
    require(approval["execution_commit"] == commit and re.fullmatch("[0-9a-f]{40}",commit)
            and approval["design_sha256"] == digest_file(DESIGN) and approval["approval_id"],
            "UNAPPROVED_SOURCE_OR_DESIGN")
    verify_checkout(commit)
    start = datetime.fromisoformat(approval["not_before_utc"].replace("Z","+00:00"))
    expiry = datetime.fromisoformat(approval["expires_utc"].replace("Z","+00:00"))
    now = datetime.now(timezone.utc)
    require(start <= now < expiry and 0 < approval["max_seconds"], "APPROVED_WINDOW_CLOSED")
    if gpu:
        idx=approval["physical_gpu_index"]
        require(type(idx) is int and idx>=0 and os.environ.get("CUDA_DEVICE_ORDER")=="PCI_BUS_ID"
                and os.environ.get("CUDA_VISIBLE_DEVICES")==str(idx),"UNAPPROVED_VISIBLE_DEVICE")
        value=subprocess.check_output(("nvidia-smi","-i",str(idx),"--query-gpu=uuid,driver_version",
                                       "--format=csv,noheader"),text=True).strip()
        uuid,drv=(x.strip() for x in value.split(","))
        require(hashlib.sha256(uuid.encode()).hexdigest()==approval["gpu_uuid_sha256"]
                and drv==approval["driver"]==os.environ.get("EXEC01_DRIVER"),"ACTUAL_GPU_IDENTITY_MISMATCH")
        require(0 < approval["allocator_gib"] <= 24 and approval["initial_free_gib"] >= 32
                and approval["stop_free_gib"] >= 4,"INVALID_SHARED_GPU_ENVELOPE")
    return approval,time.monotonic()+min(approval["max_seconds"],(expiry-now).total_seconds())
