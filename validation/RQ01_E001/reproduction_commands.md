# E001 复现与授权校验

正式模型运行使用源码提交 a46821850058700f9bc136b5f71173c0e354567b。Linux CPU 预检使用已部署的 PRE01 隔离环境、模型快照和数据分片。以下命令在该确切 checkout 的仓库根目录执行，使用新的受限输出目录。

```bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export E001_FREEZE=a46821850058700f9bc136b5f71173c0e354567b
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src
PY="$VPR_ROOT/environments/pre01-cuda-reuse/bin/python"
test "$(git rev-parse HEAD)" = "$E001_FREEZE"
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -vv -ra
CUDA_VISIBLE_DEVICES="" "$PY" validation/CFVO_v4.1_math_check.py
CUDA_VISIBLE_DEVICES="" "$PY" -m experiments.E001.formal \
  --datasets "$VPR_ROOT/datasets" --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --output "$FRESH_WORK/preflight.json"
```

正式入口需要由负责人批准、绑定运行身份和校验值的外部资源记录。在真实运行前确认有效时段，保持单台、单卡、同一 G128。窗口到期或结果消耗未知时不盲目重试。以下命令会发出新计算请求，正在执行或已完成的实验目录供只读审核。

```bash
"$PY" -u -m experiments.E001.run --config experiments/E001/formal.yaml --freeze-commit "$E001_FREEZE" \
  --output "$VPR_ROOT/results/E001" --run-id e001-g128-001 --data-source-dir "$VPR_ROOT/datasets" \
  --model-dir "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" --authorization "$E001_AUTHORIZATION"
```

在完成记录可读后，从冻结 checkout 使用同一算法版本作 CPU 归档。将审核脚本所在 checkout 记为 AUDIT_CHECKOUT，保持原始结果、配置和授权记录只读。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/src" "$PY" "$AUDIT_CHECKOUT/validation/RQ01_E001/export_results.py" \
  --raw "$VPR_ROOT/results/E001/e001-g128-001" --allocation "$E001_AUTHORIZATION" --output "$FRESH_WORK/evidence"
```

从已归档完整结果的 checkout 中独立重算主前沿、敏感性前沿和覆盖统计：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m validation.RQ01_E001.recompute_table
```

复算表保留两版自动判定、token 成本、前缀及批内索引。GitHub 归档仅含结果摘要与去文本审核表。授权服务器保留完整内容与原始文件索引。
