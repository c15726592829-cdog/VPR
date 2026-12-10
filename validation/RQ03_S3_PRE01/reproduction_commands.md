# 证据复算与历史执行命令

## CPU 复算

在本归档提交的仓库根目录执行。回放门槛复算只需要 Python 标准库及归档中的脱敏误差。测试使用 CPU 依赖和 pytest。

```bash
evidence=validation/RQ03_S3_PRE01
(cd "$evidence" && sha256sum -c remote_sha256.txt)
python -m research.S3_parameter_realizability.PRE01.verify_evidence "$evidence"
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q \
  tests/test_e001_formal.py tests/test_len01_r1.py tests/test_rq03_supplement01.py
```

预期独立复算输出见 [independent_verification.json](independent_verification.json)，门槛结论为 `FAIL`，score 为 `NOT_RUN`。

## GPU 历史命令

以下记录本轮授权范围内实际执行的方式。需要获准访问的原始 E001 运行目录、固定权重快照、与 [环境证据](runtime.json) 一致的 Python 环境和单张已获准共享的 H20。命令中的数据路径和容器目录由授权操作者在本地设置。实际执行源码由指定 Git 提交打包，复现者可在该提交的独立检出中执行。

```bash
execution_commit=3a8390359f50e3e3708e3284f6fe523847ce754f
git rev-parse HEAD  # 独立检出的 HEAD 应与 execution_commit 相同。
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader,nounits

export CUDA_VISIBLE_DEVICES="$VPR_GPU_INDEX"
export VPR_GPU_INDEX
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
timeout 20m python -u -m research.S3_parameter_realizability.PRE01.run \
  --source "${AUTH_E001_SOURCE:?}" --snapshot "${AUTH_MODEL_SNAPSHOT:?}" \
  --output "${AUTH_RUN_DIR:?}/evidence" --execution-commit "$execution_commit"
```

本轮在至少 32 GiB 启动空闲显存的获准卡中，先按实时利用率从低到高选卡，再以空闲显存从多到少打破并列。选中物理 5 号卡。命令应使用独立目录，运行器要求 `evidence` 尚未创建。停止状态应以 `execution.json` 为准。[源码目录](../../research/S3_parameter_realizability/PRE01/) · [执行报告](EXECUTION_REPORT.md)
