# CAL01 复现命令

CAL01 在 2026-12-07 使用隔离工作目录运行。取已验证的源码提交 df1a2b69afbfd2886bf003adbe55cda4e8cd6e16。POSIX 使用原部署的 PRE01 venv 和已固定的八个数据分片。保留目录或改用新的 scratch 路径，报告及两个盲审目录要求互相独立且新建。

```bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export CAL_SHA=df1a2b69afbfd2886bf003adbe55cda4e8cd6e16
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CAL_WORK="$VPR_ROOT/experiments/CAL01/reproduction-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -m 700 "$CAL_WORK"
# 先检出 CAL_SHA，在其仓库根目录执行
test "$(git rev-parse HEAD)" = "$CAL_SHA"
PY="$VPR_ROOT/environments/pre01-cuda-reuse/bin/python"
"$PY" -m pytest -vv -ra > "$CAL_WORK/pytest.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$CAL_WORK/pytest.log"
"$PY" validation/CFVO_v4.1_math_check.py > "$CAL_WORK/math_check.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$CAL_WORK/math_check.log"
umask 077
"$PY" -m experiments.CAL01.replay \
  --raw "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --dataset-source "$VPR_ROOT/datasets" \
  --output "$CAL_WORK/evidence" \
  --reviewer "$CAL_WORK/reviewer-only" \
  --restricted "$CAL_WORK/restricted-linkage" > "$CAL_WORK/replay.log" 2>&1
printf '\nexit_code=%s\n' "$?" >> "$CAL_WORK/replay.log"
```

盲审协调员使用已交付的 $VPR_ROOT/experiments/CAL01/$CAL_SHA/reviewer-only 两个文件。保持两份首读 CSV 和裁决 CSV 在受限目录。以下命令在收齐标注之后执行；无分歧则省略 adjudication 参数。只传 linkage 和 v1 参数即可验证 PENDING 或样本权重。

```bash
RESTRICTED="$VPR_ROOT/experiments/CAL01/$CAL_SHA/restricted-linkage"
"$PY" -m experiments.CAL01.annotations \
  --linkage "$RESTRICTED/review_linkage.jsonl" \
  --v1 "$RESTRICTED/v1_predictions.jsonl" \
  --first "$RESTRICTED/r1.csv" --second "$RESTRICTED/r2.csv" \
  --adjudication "$RESTRICTED/r3.csv" \
  --output "$RESTRICTED/weighted_summary.json"
```

Windows 可运行完整 CPU 回归，POSIX 专属 Math-Verify 信号测试按既有条件跳过。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -vv -ra
.\.venv\Scripts\python.exe validation/CFVO_v4.1_math_check.py
```

用归档的两个 JSON 重画图表。Python 图表依赖 matplotlib 3.10.8，独立于分析环境。

```bash
python validation/RQ01_CAL01/plot_measurements.py validation/RQ01_CAL01
PYTHONPATH=src python -m validation.RQ01_CAL01.recompute_table
```

任何已获批完成的正式 G128 E001 样本可单独运行嵌套分析。下述命令仅分析现存检查点，本任务未执行它处理正式路径。G64/G32 备选在 Python 使用 nested_analysis 并传入对应的 scales，如 (16, 32, 64)。

```bash
"$PY" -m experiments.CAL01.nested --config "$APPROVED_E001_CONFIG" \
  --prefixes "$COMPLETED_E001/prefixes.jsonl" --rollouts "$COMPLETED_E001/rollouts.jsonl" \
  --output "$COMPLETED_E001/nested_analysis.json"
```

经授权审核可按 manifest 的 repo path 对照 SHA-256。证据文件统一 UTF-8/LF，源代码与研究文档的摘要以 Git canonical blob 字节计算。日志脱敏绝对路径与私人系统标识，并规范行末空白，保留标准输出、告警和退出码。论文研究条目无正式 E001 记录。
