#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${AUTH_E001_SOURCE:?}" "${AUTH_MODEL_SNAPSHOT:?}" "${AUTH_PYTHON:?}" "${DIAG_RUN_DIR:?}"
: "${DIAG_EXECUTION_COMMIT:?}" "${DIAG_PROTOCOL_COMMIT:?}"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

# Write only per-device aggregated process counts; keep UUIDs and PIDs out of evidence.
inventory=$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits)
processes=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
selected=$(
  GPU_QUERY="$inventory" PROC_QUERY="$processes" "$AUTH_PYTHON" - "$DIAG_RUN_DIR/gpu_inventory.json" <<'PY'
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

counts = Counter(row[0].strip() for row in csv.reader(os.environ["PROC_QUERY"].splitlines()) if len(row) == 2)
inventory = []
for row in csv.reader(os.environ["GPU_QUERY"].splitlines(), skipinitialspace=True):
    idx, uuid, name, total, used, free, util, driver = row
    inventory.append({
        "index": int(idx), "name": name, "total_mib": int(total), "used_mib": int(used),
        "free_mib": int(free), "utilization_pct": int(util), "driver": driver,
        "compute_processes": counts[uuid],
    })
eligible = [gpu for gpu in inventory if "H20" in gpu["name"] and gpu["free_mib"] >= 32 * 1024]
eligible.sort(key=lambda gpu: (gpu["utilization_pct"], -gpu["free_mib"], gpu["index"]))
selected = eligible[0]["index"] if eligible else None
Path(sys.argv[1]).write_text(json.dumps({
    "total_detected": len(inventory), "eligible_h20_count": len(eligible),
    "devices": inventory, "selected": selected,
}, indent=2) + "\n")
if selected is None:
    sys.exit("RESOURCE_BLOCKED: no eligible H20")
print(selected)
PY
)
export CUDA_VISIBLE_DEVICES="$selected"
start=$(date -u +%FT%TZ)
printf '%s\n' "$start" > "$DIAG_RUN_DIR/gpu_started_utc.txt"
set +e
timeout --kill-after=10s 1190s "$AUTH_PYTHON" -u -m research.S3_parameter_realizability.PRE01_DIAG01.gpu \
  --source "$AUTH_E001_SOURCE" --snapshot "$AUTH_MODEL_SNAPSHOT" --output "$DIAG_RUN_DIR/gpu_evidence" \
  --execution-commit "$DIAG_EXECUTION_COMMIT" --protocol-commit "$DIAG_PROTOCOL_COMMIT" \
  > "$DIAG_RUN_DIR/gpu_execution.log" 2>&1
code=$?
set -e
printf '%s\n' "$code" > "$DIAG_RUN_DIR/gpu_exit.txt"
date -u +%FT%TZ > "$DIAG_RUN_DIR/gpu_finished_utc.txt"
exit "$code"
