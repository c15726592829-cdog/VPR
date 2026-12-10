#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${AUTH_E001_SOURCE:?}" "${AUTH_MODEL_SNAPSHOT:?}" "${AUTH_PYTHON:?}" "${EXEC01_RUN_DIR:?}"
: "${EXEC01_EXEC_SHA:?}" "${EXEC01_AUTHORIZATION:?}"
set -o noclobber
printf '%s\n' "$EXEC01_EXEC_SHA" > "$EXEC01_RUN_DIR/forward_claim.txt"
set +o noclobber
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/src" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export EXEC01_RUN_DIR AUTH_PYTHON EXEC01_EXEC_SHA EXEC01_AUTHORIZATION AUTH_E001_SOURCE AUTH_MODEL_SNAPSHOT
inventory=$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits)
compute=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
export GPU_QUERY="$inventory" GPU_COMPUTE="$compute"
choice=$("$AUTH_PYTHON" - "$EXEC01_RUN_DIR/gpu_inventory.json" "$EXEC01_AUTHORIZATION" <<'PY'
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

approval = json.loads(Path(sys.argv[2]).read_bytes())
assert approval["stage"] == "FORWARD" and approval["gpu_count"] == 1 and approval["approval"] == "APPROVED"
counts = Counter(row[0].strip() for row in csv.reader(os.environ["GPU_COMPUTE"].splitlines()) if len(row) == 2)
result = []
for row in csv.reader(os.environ["GPU_QUERY"].splitlines(), skipinitialspace=True):
    idx, uid, model, total, used, free, util, driver = row
    result.append(dict(index=int(idx), gpu=model, total_mib=int(total), used_mib=int(used),
                       free_mib=int(free), utilization_pct=int(util), driver=driver, compute_processes=counts[uid]))
eligible = [row for row in result if "H20" in row["gpu"] and row["free_mib"] >= 1024 * approval["initial_free_gib"]]
eligible.sort(key=lambda row: (row["utilization_pct"], -row["free_mib"], row["index"]))
chosen = eligible[0] if eligible else None
Path(sys.argv[1]).write_text(json.dumps({"devices": result, "eligible_count": len(eligible),
                                       "selected": chosen}, indent=2) + "\n")
if chosen is None:
    sys.exit("RESOURCE_BLOCKED: no eligible H20 in the approved window")
print(chosen["index"], chosen["driver"], approval["max_seconds"])
PY
)
read -r gpu driver seconds <<<"$choice"
export CUDA_VISIBLE_DEVICES="$gpu" EXEC01_DRIVER="$driver"
export EXEC01_DEADLINE
EXEC01_DEADLINE=$("$AUTH_PYTHON" -c 'import sys,time; print(time.monotonic()+float(sys.argv[1])-8)' "$seconds")
date -u +%FT%TZ > "$EXEC01_RUN_DIR/forward_start_utc.txt"
set +e
timeout --kill-after=5s "$((seconds-5))s" bash -c '
  set -euo pipefail
  for round in 1 2; do
    "$AUTH_PYTHON" -u -m research.S3_parameter_realizability.PRE02_EXEC01.forward \
      --source "$AUTH_E001_SOURCE" --snapshot "$AUTH_MODEL_SNAPSHOT" --output "$EXEC01_RUN_DIR/round$round" \
      --authorization "$EXEC01_AUTHORIZATION" --execution-commit "$EXEC01_EXEC_SHA" \
      --deadline "$EXEC01_DEADLINE" --round "$round"
    "$AUTH_PYTHON" -c "import json,sys; sys.exit(json.load(open(sys.argv[1]))[\"status\"]!=\"COMPLETE\")" \
      "$EXEC01_RUN_DIR/round$round/execution_status.json"
  done
' > "$EXEC01_RUN_DIR/forward.log" 2>&1
code=$?
set -e
date -u +%FT%TZ > "$EXEC01_RUN_DIR/forward_finish_utc.txt"
printf '%s\n' "$code" > "$EXEC01_RUN_DIR/forward_exit.txt"
exit "$code"
