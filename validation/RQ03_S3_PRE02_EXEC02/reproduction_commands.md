# EXEC02 复算命令

使用本 PR 归档版本运行公共计算和人工采样器校验。历史原始词表只能在拥有相应授权的服务器本地使用。

```bash
v=validation/RQ03_S3_PRE02_EXEC02
m=research.S3_parameter_realizability.PRE02_EXEC02
python -m "$m.audit_exec01" --output "$FRESH_PUBLIC_REVIEW"
python -m "$m.sampler_validate" --output "$FRESH_SAMPLER_RESULTS"
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 python -m "$m.audit_exec01" \
  --restricted "$AUTH_EXEC01_RESULT" --source "$AUTH_E001_SOURCE" --output "$FRESH_RAW_REVIEW"
```

真实模型执行从 `6061a2e9fa4b346ae3deea35cb4ad656afbf1df9` 检出，协议冻结于 `77a5ba9c672958a8562604d07917ab58ebae91ae`。以下仅复现已记录的启动方式，重新执行需当期授权并使用新的受限目录。

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export EXEC02_EXEC_SHA=6061a2e9fa4b346ae3deea35cb4ad656afbf1df9
export EXEC02_PROTOCOL_SHA=77a5ba9c672958a8562604d07917ab58ebae91ae
# 准备 AUTH_E001_SOURCE、AUTH_MODEL_SNAPSHOT、AUTH_PYTHON、EXEC02_RUN_DIR。
CUDA_VISIBLE_DEVICES="" "$AUTH_PYTHON" -m pytest -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES="" "$AUTH_PYTHON" validation/CFVO_v4.1_math_check.py
bash research/S3_parameter_realizability/PRE02_EXEC02/launch.sh
```

在包含本归档独立验证器的版本，以下仅执行 CPU 统计和指定参数的权重核对，不产生新模型调用。

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 "$AUTH_PYTHON" \
  -m research.S3_parameter_realizability.PRE02_EXEC02.verify_score \
  --gpu "$EXEC02_RUN_DIR/gpu" --snapshot "$AUTH_MODEL_SNAPSHOT" --output "$FRESH_NUMERIC_AUDIT"
```

[设计](../../research/S3_parameter_realizability/PRE02_EXEC02/design.json) · [报告](EXECUTION_REPORT.md) · [证据清单](artifact_manifest.json)
