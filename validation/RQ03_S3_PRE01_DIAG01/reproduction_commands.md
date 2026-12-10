# DIAG01 复算与执行方式

从本 PR 归档的提交复算证据。CPU 证据审核和对照计算使用 Python 标准库。原归档 Git 对象须可用。

```bash
m=research.S3_parameter_realizability.PRE01_DIAG01
e=validation/RQ03_S3_PRE01_DIAG01
python -m "$m.audit"
python -m "$m.compare" "$e/gpu_evidence" "$e"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src OMP_NUM_THREADS=2 python -m pytest -q \
  tests/test_s3_pre01_diag01.py tests/test_e001_formal.py tests/test_len01_r1.py tests/test_rq03_supplement01.py
```

拥有授权的执行者可以对服务器原文件独立复核。不会读取模型到 Torch。

```bash
python -m "$m.audit" --source "$AUTH_E001_SOURCE" --snapshot "$AUTH_MODEL_SNAPSHOT" \
  --original-run "$AUTH_ORIGINAL_PRE01_RUN"
```

GPU 执行使用源码提交与冻结协议提交，隔离目录的 `gpu_evidence` 必须尚未创建。历史执行记录仅供复查；新的真实模型执行适用原科研审批规则。环境包括与 [库存](kernel_inventory.json) 一致的 CUDA 和 Torch，以及 NumPy 2.2.6 及 Transformers 4.57.6。

```bash
export DIAG_EXECUTION_COMMIT=4d4fe35636ebabb1bbd9d06c1b76ff198db25b65
export DIAG_PROTOCOL_COMMIT=ca1dbcee699b30040dbff989d7430e4a9d2c4e2b
# 在 DIAG_EXECUTION_COMMIT 的检出中设置 AUTH_E001_SOURCE、AUTH_MODEL_SNAPSHOT、
# AUTH_PYTHON 和 DIAG_RUN_DIR。DIAG_RUN_DIR 是已创建的受限空目录。
bash research/S3_parameter_realizability/PRE01_DIAG01/launch.sh
```

[冻结设计](../../research/S3_parameter_realizability/PRE01_DIAG01/design.json) · [分支启动脚本](../../research/S3_parameter_realizability/PRE01_DIAG01/launch.sh)
