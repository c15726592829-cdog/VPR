#!/usr/bin/env bash
# Metadata only. Emits allowlisted values, never process ownership, paths or environment values.
set -eu
python3 - <<'PY'
import concurrent.futures
from datetime import datetime, timezone
import importlib.metadata as versions
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

def command(args):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return result.stdout.strip() if result.returncode == 0 else None

def head(item):
    label, url = item
    check = subprocess.run(["curl", "-q", "-sIL", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "12", url],
                           text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return label, {"http_status": check.stdout.strip() or None, "curl_exit": check.returncode}

gpu_query = command(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version",
                     "--format=csv,noheader,nounits"])
gpus = []
for line in (gpu_query or "").splitlines():
    index, model, total, used, utilization, driver = [value.strip() for value in line.split(",")]
    gpus.append({"index": int(index), "model": model, "total_mib": int(total), "used_mib": int(used),
                 "utilization_percent": int(utilization), "driver": driver})
cuda = re.search(r"CUDA Version:\s+(\S+)", command(["nvidia-smi"]) or "")
names = ["torch", "transformers", "math-verify", "huggingface-hub", "pyarrow"]
packages = {}
for name in names:
    try:
        packages[name] = versions.version(name)
    except versions.PackageNotFoundError:
        packages[name] = None
# Restrict inspection to the current account's candidate VPR paths.
data_parent = Path("/data1") / Path.home().name
paths = {
    "project_data_parent": data_parent,
    "vpr_data": data_parent / "vpr-data",
    "vpr_hf_cache": data_parent / "vpr-cache/huggingface",
    "vpr_env": data_parent / "vpr-env",
    "default_hf_cache": Path.home() / ".cache/huggingface/hub",
}
pinned = {
    "qwen": "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "gsm8k": "datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866",
    "math": "datasets--EleutherAI--hendrycks_math/snapshots/21a5633873b6a120296cce3e2df9d5550074f4a3",
}
checks = {
    label: {"present": path.is_dir(), "writable": os.access(path, os.W_OK),
            "candidate_snapshots_present": {
                name: ((path / rel).is_dir() or (path / "hub" / rel).is_dir()) for name, rel in pinned.items()
            } if label.endswith("_cache") else None}
    for label, path in paths.items()
}
assets = {
    "qwen_weights": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/model.safetensors",
    "gsm8k_train": "https://huggingface.co/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet",
    "math_train_example": "https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/algebra/train-00000-of-00001.parquet",
    "torch_cuda128_index": "https://download.pytorch.org/whl/cu128/torch/",
}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    headers = dict(pool.map(head, assets.items()))
disk = shutil.disk_usage("/data1")
report = {
    "server_alias": "model196", "probe_kind": "read_only_metadata_and_HTTP_HEAD",
    "observed_utc": datetime.now(timezone.utc).isoformat(),
    "system": platform.system(), "architecture": platform.machine(), "python": platform.python_version(),
    "python_venv_available": find_spec("venv") is not None,
    "python_ensurepip_available": find_spec("ensurepip") is not None,
    "default_python_distributions": packages,
    "gpu": gpus, "nvidia_smi_driver_cuda": cuda.group(1) if cuda else None,
    "nvcc_on_path": shutil.which("nvcc") is not None, "uv_on_path": shutil.which("uv") is not None,
    "project_mount": {"total_gib": round(disk.total / 2**30, 1), "free_gib": round(disk.free / 2**30, 1)},
    "candidate_paths": checks, "asset_head": headers,
    "device_runtime_verified": False, "formal_experiment": "NOT_RUN",
}
print(json.dumps(report, indent=2))
PY
