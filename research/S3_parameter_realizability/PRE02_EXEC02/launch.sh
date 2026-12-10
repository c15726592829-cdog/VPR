#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${AUTH_E001_SOURCE:?}" "${AUTH_MODEL_SNAPSHOT:?}" "${AUTH_PYTHON:?}" "${EXEC02_RUN_DIR:?}"
: "${EXEC02_EXEC_SHA:?}" "${EXEC02_PROTOCOL_SHA:?}"
set -o noclobber
printf '%s\n' "$EXEC02_EXEC_SHA" > "$EXEC02_RUN_DIR/gpu_claim.txt"
set +o noclobber
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
inventory=$(nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,driver_version --format=csv,noheader,nounits)
compute=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
export GPU_QUERY="$inventory" GPU_COMPUTE="$compute"
choice=$("$AUTH_PYTHON" - "$EXEC02_RUN_DIR/gpu_inventory.json" <<'PY'
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

approval=json.loads(Path("research/S3_parameter_realizability/PRE02_EXEC02/design.json").read_bytes())["approval"]
assert approval["approval"]=="APPROVED" and approval["gpu_count"]==1
counts=Counter(row[0].strip() for row in csv.reader(os.environ["GPU_COMPUTE"].splitlines()) if len(row)==2)
devices=[]
for row in csv.reader(os.environ["GPU_QUERY"].splitlines(),skipinitialspace=True):
    idx,uid,name,total,used,free,load,driver=row
    devices.append(dict(index=int(idx),gpu=name,total_mib=int(total),used_mib=int(used),free_mib=int(free),
                        utilization_pct=int(load),driver=driver,compute_processes=counts[uid]))
eligible=[a for a in devices if "H20" in a["gpu"] and a["free_mib"]>=1024*approval["initial_free_gib"]]
eligible.sort(key=lambda a:(a["utilization_pct"],-a["free_mib"],a["index"]))
card=eligible[0] if eligible else None
Path(sys.argv[1]).write_text(json.dumps({"devices":devices,"eligible_count":len(eligible),"selected":card},indent=2)+"\n")
if card is None:
    sys.exit("RESOURCE_BLOCKED: no eligible H20 in the approved window")
print(card["index"],card["driver"],approval["max_seconds"])
PY
)
read -r gpu driver seconds <<<"$choice"
export CUDA_VISIBLE_DEVICES="$gpu" EXEC01_DRIVER="$driver"
deadline=$("$AUTH_PYTHON" -c 'import sys,time; print(time.monotonic()+int(sys.argv[1])-8)' "$seconds")
date -u +%FT%TZ > "$EXEC02_RUN_DIR/gpu_start_utc.txt"
set +e
timeout --kill-after=5s "$((seconds-5))s" "$AUTH_PYTHON" -u -m research.S3_parameter_realizability.PRE02_EXEC02.execute \
  --source "$AUTH_E001_SOURCE" --snapshot "$AUTH_MODEL_SNAPSHOT" --output "$EXEC02_RUN_DIR/gpu" \
  --execution-commit "$EXEC02_EXEC_SHA" --protocol-commit "$EXEC02_PROTOCOL_SHA" --deadline "$deadline" \
  > "$EXEC02_RUN_DIR/gpu_execution.log" 2>&1
code=$?
set -e
date -u +%FT%TZ > "$EXEC02_RUN_DIR/gpu_finish_utc.txt"
printf '%s\n' "$code" > "$EXEC02_RUN_DIR/gpu_exit.txt"
exit "$code"
