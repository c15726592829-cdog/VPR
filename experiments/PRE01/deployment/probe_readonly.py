"""Read only allowlisted model196 compute and deployment metadata."""

from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
from shutil import disk_usage, which
import subprocess


def read_probe():
    root = Path("/data1") / Path.home().name / "vpr"
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version",
         "--format=csv,noheader,nounits"], text=True,
    )
    inventory = []
    for line in output.strip().splitlines():
        index, model, total, used, activity, driver = line.split(", ")
        inventory.append({"index": int(index), "model": model, "total_mib": int(total), "used_mib": int(used),
                          "free_mib": int(total) - int(used), "gpu_utilization_percent": int(activity),
                          "driver": driver})
    mem = next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    paths = ("repository", "environments/pre01-cpu", "environments/pre01-cuda", "runtimes/cpython-3.12.16-20261201",
             "cache/huggingface", "datasets", "models", "experiments/PRE01", "results/PRE01", "logs")
    packages = {name: metadata.version(name) for name in (
        "torch", "transformers", "numpy", "scipy", "pyarrow", "math-verify", "huggingface-hub",
    )}
    return {
        "captured_utc": datetime.now(timezone.utc).isoformat(), "host_alias": "model196",
        "system": platform.system(), "architecture": platform.machine(), "cpu_logical": os.cpu_count(),
        "available_ram_mib": int(mem) // 1024, "free_data_volume_bytes": disk_usage(root).free,
        "python": platform.python_version(), "packages": packages, "gpu_inventory": inventory,
        "nvcc_on_path": bool(which("nvcc")), "project_root_on_data_volume": str(root).startswith("/data1/"),
        "paths": {name: {"exists": (root / name).is_dir(), "writable": os.access(root / name, os.W_OK)}
                  for name in paths},
        "server_scheduler_commands_available": {name: bool(which(name)) for name in ("squeue", "qstat")},
        "allocation_environment_present": {name: bool(os.environ.get(name)) for name in
                                           ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES", "PBS_JOBID")},
        "cuda_active_validation": "NOT_RUN",
    }


if __name__ == "__main__":
    print(json.dumps(read_probe(), indent=2))
