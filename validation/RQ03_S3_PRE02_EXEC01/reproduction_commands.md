# EXEC01 复算与实际执行命令

从实际执行源码提交 `7c23f9805e6e0ad2ff967b6a7125c43c74fc8a39` 检出，资产、预登记文件和资源许可指向授权环境配置。再次进行真实前向需要有效的资源窗口。以下命令仅记录实际方法，原执行证据保留在只读目录。

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="" "$AUTH_PYTHON" -m pytest -q -p no:cacheprovider
CUDA_VISIBLE_DEVICES="" "$AUTH_PYTHON" validation/CFVO_v4.1_math_check.py
export EXEC01_EXEC_SHA=7c23f9805e6e0ad2ff967b6a7125c43c74fc8a39
export EXEC01_AUTHORIZATION="$PWD/validation/RQ03_S3_PRE02_EXEC01/forward_authorization.json"
# 在经授权环境设置 AUTH_E001_SOURCE、AUTH_MODEL_SNAPSHOT、AUTH_PYTHON、EXEC01_RUN_DIR。
bash research/S3_parameter_realizability/PRE02_EXEC01/launch_forward.sh
```

完整词表复算需保留原运行目录中的 `round1`、`round2` 和 `restricted_shape_logits`，并有原 E001 数据只读权限。使用尚未创建的输出目录。

```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$AUTH_PYTHON" \
  -m research.S3_parameter_realizability.PRE02_EXEC01.verify --run "$EXEC01_RUN_DIR" \
  --source "$AUTH_E001_SOURCE" --output "$FRESH_AUDIT"
# 以下资源估计在本证据归档提交的检出中执行。
python -m research.S3_parameter_realizability.PRE02_EXEC01.sampling_resources \
  --evidence validation/RQ03_S3_PRE02_EXEC01 --output "$FRESH_ESTIMATE"
```

`audit_server_sha256.txt` 记录服务器原相对布局。GitHub 将 `audit/` 下四个 JSON 提升至本证据目录，保留字节和原文件名。测试、错误与运行日志仅做路径脱敏。原始词表数组不在 GitHub 同步范围内。[执行状态](execution_status.json) · [文件清单](artifact_manifest.json)
