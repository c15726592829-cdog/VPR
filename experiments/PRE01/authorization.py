"""Require a current allocation for exactly one concrete server GPU."""

from datetime import datetime, timezone
import os
import platform
import re
import subprocess


def checked_window(allocation, now=None, *, task="VPR-RQ01-PRE01"):
    if (allocation.get("task") != task or allocation.get("server") != "model196"
            or not re.fullmatch(r"GPU-[0-9a-f-]{36}", str(allocation.get("gpu_uuid", "")))
            or allocation.get("mode") not in {"exclusive", "authorized_shared"}
            or not allocation.get("approval_reference")):
        raise ValueError(f"A {task.removeprefix('VPR-RQ01-')}-specific, single-GPU allocation reference is required.")
    start = datetime.fromisoformat(allocation["valid_from"])
    end = datetime.fromisoformat(allocation["valid_until"])
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError("The allocation time window needs explicit timezone offsets.")
    if not start <= (now or datetime.now(timezone.utc)) < end:
        raise PermissionError("The allocated GPU time window is inactive.")
    return allocation["gpu_uuid"]


def _nvidia(selector, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", selector, query, "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def activate_allocation(allocation, *, task="VPR-RQ01-PRE01"):
    if platform.system() != "Linux":
        raise RuntimeError("The real-model pilot runs on Linux model196.")
    uuid = checked_window(allocation, task=task)
    existing = os.environ.get("CUDA_VISIBLE_DEVICES")
    if existing is not None and (not existing or "," in existing or _nvidia(existing, "--query-gpu=uuid") != uuid):
        raise PermissionError("Allocation would override an existing CUDA visibility restriction.")
    gpu, name, total, used = _nvidia(uuid, "--query-gpu=uuid,name,memory.total,memory.used").split(", ")
    if gpu != uuid or "H20" not in name or int(total) - int(used) < 8192:
        raise RuntimeError("The allocated H20 lacks the minimum 8 GiB free-memory safety margin.")
    if allocation["mode"] == "exclusive":
        compute_procs = _nvidia(uuid, "--query-compute-apps=pid")
        if compute_procs or int(used) > 128:
            raise PermissionError("The exclusively allocated GPU currently has other work or memory use.")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return {"model": name, "physical_gpu_uuid": uuid, "visible_device": "cuda:0",
            "total_mib": int(total), "preload_used_mib": int(used)}
