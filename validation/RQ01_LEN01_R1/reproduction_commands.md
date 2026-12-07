# R1 复现命令

GPU 实际运行 commit 490b78dbafc8fd440ec52aa1ad1b9c146cdf3e2b。以下 CPU 命令在 model196 授权项目目录使用 PRE01 已部署 venv。运行时代码和统计归档使用相同的固定配置，审核脚本来自归档提交。示例输出目录须为新目录。

```bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export R1_SOURCE=490b78dbafc8fd440ec52aa1ad1b9c146cdf3e2b
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$VPR_ROOT/environments/pre01-cuda-reuse/bin/python"
# 从已检出实际被测提交的仓库根目录执行 CPU 回归
PYTHONPATH=src "$PY" -m pytest -vv -ra
PYTHONPATH=src "$PY" validation/CFVO_v4.1_math_check.py
PYTHONPATH=src "$PY" -m experiments.LEN01.synthetic "$FRESH_WORK/synthetic_nested.json"
# AUDIT_CHECKOUT 为包含本证据脚本的归档 checkout
PYTHONPATH="$PWD:$PWD/src" "$PY" "$AUDIT_CHECKOUT/validation/RQ01_LEN01_R1/export_evidence.py" \
  --raw "$VPR_ROOT/results/LEN01_R1/len01-r1-gpu-001" --old "$VPR_ROOT/results/LEN01/len01-gpu-001" \
  --pre "$VPR_ROOT/results/PRE01/pre01-gpu-001" --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --authorization "$R1_SERVER_AUTHORIZATION" --output "$FRESH_WORK/r1-evidence"
# 完整去文本统计表无须访问原始数据。从归档 checkout 根目录执行
PYTHONPATH=src python -m validation.RQ01_LEN01_R1.recompute_table
```

以下为经授权的 GPU 实际运行入口，执行会产生计算请求。已完成原目录用于只读审核。新的 GPU 执行须有 R1 专用的有效授权单、同一冻结配置和隔离路径。

```bash
PYTHONPATH=src "$PY" -m experiments.LEN01_R1.run \
  --pre01 "$VPR_ROOT/results/PRE01/pre01-gpu-001" \
  --history "$VPR_ROOT/results/LEN01/len01-gpu-001" \
  --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" --datasets "$VPR_ROOT/datasets" \
  --output "$VPR_ROOT/results/LEN01_R1" --run-id len01-r1-gpu-001 \
  --authorization "$R1_SERVER_AUTHORIZATION"
```

GPU 和 CPU 的原始日志保留退出码和告警。归档前脱敏账户和路径。文件大小、SHA-256 及实际运行提交见证据清单。
