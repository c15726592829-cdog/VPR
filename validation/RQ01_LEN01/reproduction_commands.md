# LEN01 复现命令

CPU 被测源码为 92093431502816db390f37d201ad033fb431bfe9。LEN01 实际 GPU 运行提交为 null，运行状态 NOT_RUN。先在经授权的 model196 项目目录检出该源码，进入仓库根目录，保留已有 PRE01 及工作目录文件。Python 使用 PRE01 已部署的独立 venv。

```bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export LEN_SOURCE=92093431502816db390f37d201ad033fb431bfe9
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
test "$(git rev-parse HEAD)" = "$LEN_SOURCE"
PY="$VPR_ROOT/environments/pre01-cuda-reuse/bin/python"
WORK="$VPR_ROOT/experiments/LEN01/reproduce-$(date -u +%Y%m%dT%H%M%SZ)"
umask 077
mkdir -p "$WORK"
"$PY" -m pytest -vv -ra > "$WORK/pytest.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$WORK/pytest.log"
"$PY" validation/CFVO_v4.1_math_check.py > "$WORK/math_check.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$WORK/math_check.log"
"$PY" -m experiments.LEN01.run \
  --pre01-raw "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --datasets "$VPR_ROOT/datasets" --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --output "$WORK/preflight" --run-id len01-cpu > "$WORK/preflight.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$WORK/preflight.log"
"$PY" -m experiments.LEN01.synthetic "$WORK/synthetic_nested.json" > "$WORK/synthetic.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$WORK/synthetic.log"
"$PY" -m experiments.LEN01.evidence --cpu "$WORK/preflight/len01-cpu" --output "$WORK/evidence"
```

从公开统计表复算全部配对汇总。此次文件中的观测为空，仍可核对 144 个计划槽及所有汇总 JSON。

```bash
PYTHONPATH=src python - <<'PY'
from pathlib import Path
from experiments.CAL01.provenance import read_json
from experiments.LEN01.analyze import analyze, read_table
from experiments.LEN01.prepare import load_config
folder = Path("validation/RQ01_LEN01")
table = list(read_table(folder / "paired_rollouts_audit.csv"))
assert len(table) == 144
for name, value in analyze(table, load_config()["conditional_kl_nats"], "NOT_RUN").items():
    assert value == read_json(folder / (name + ".json"))
PY
```

Windows CPU 验证使用仓库独立 venv。原有 Math-Verify POSIX 信号用例按已有规则跳过。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -vv -ra
.\.venv\Scripts\python.exe validation/CFVO_v4.1_math_check.py
```

获得明确的 LEN01 GPU 资源授权后，使用独立的任务授权文档和单张指定设备。在新终端设置经批准的 CUDA 可见设备，选择新的 LEN01 run ID。同一 run ID 用于恢复已完成预约，只有确认保留原身份、预算和安全窗口后才可续跑。以下 GPU 命令此次未执行。

```bash
"$PY" -m experiments.LEN01.run \
  --pre01-raw "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --datasets "$VPR_ROOT/datasets" --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --output "$VPR_ROOT/results/LEN01" --run-id "$LEN_APPROVED_RUN_ID" \
  --execute --authorization "$LEN_APPROVED_ALLOCATION"
"$PY" -m experiments.LEN01.evidence --cpu "$WORK/preflight/len01-cpu" \
  --raw "$VPR_ROOT/results/LEN01/$LEN_APPROVED_RUN_ID" --output "$WORK/evidence-with-run"
```

自动化日志保留退出码和警告，归档前脱敏账号及绝对运行路径。完整运行记录留在授权服务器，归档清单对规范 Git blob 字节计算 SHA-256。
