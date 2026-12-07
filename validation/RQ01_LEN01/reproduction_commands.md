# LEN01 复现命令

CPU 被测源码与 LEN01 GPU 实际运行提交均为 92093431502816db390f37d201ad033fb431bfe9。GPU 运行 ID 为 len01-gpu-001，状态 EXECUTED_INCOMPLETE。先在经授权的 model196 项目目录检出该源码，进入仓库根目录，保留已有 PRE01 和 LEN01 原始文件。Python 使用 PRE01 已部署的独立 venv。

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

从包含审核脚本的归档 checkout，以 GitHub 逐条统计表复算已观测配对及全部 144 个计划槽。比对数值时允许平台浮点舍入，整型和类别精确比对。

```bash
PYTHONPATH=src python -m validation.RQ01_LEN01.recompute_table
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

以下记录实际 GPU 执行入口。独立的任务授权文档保存在服务器受限目录。执行前确认批准的单张 GPU 与时间，使用原版代码和资产。当前 run 已因耦合检查停止，需要研究审核再决定下一步。重跑以下生成命令会发出新计算请求。

```bash
"$PY" -m experiments.LEN01.run \
  --pre01-raw "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --datasets "$VPR_ROOT/datasets" --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --output "$VPR_ROOT/results/LEN01" --run-id "$LEN_APPROVED_RUN_ID" \
  --execute --authorization "$LEN_APPROVED_ALLOCATION"
"$PY" -m experiments.LEN01.evidence --cpu "$WORK/preflight/len01-cpu" \
  --raw "$VPR_ROOT/results/LEN01/$LEN_APPROVED_RUN_ID" --output "$WORK/evidence-with-run"
```

在 CPU 上复核已保存的真实路径，不发生成请求。在允许读取原始文件的环境下，从包含审核脚本的归档 checkout 运行，依赖路径仍使用实际 GPU 被测源码。

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$LEN_TESTED_CHECKOUT:$LEN_TESTED_CHECKOUT/src"
"$PY" validation/RQ01_LEN01/recheck_run.py \
  --raw "$VPR_ROOT/results/LEN01/len01-gpu-001" \
  --pre01 "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" --output "$WORK/real_run_recheck.json"
```

自动化日志保留退出码和警告，归档前脱敏账号及绝对运行路径。完整运行记录留在授权服务器，归档清单对规范 Git blob 字节计算 SHA-256。
