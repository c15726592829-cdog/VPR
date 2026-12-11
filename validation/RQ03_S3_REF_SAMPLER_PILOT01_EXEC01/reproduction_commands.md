# 复算与执行命令

CPU 工程检查使用 Python 标准库、人工字节和预登记元数据。历史 EXEC02 GPU 实验无须复跑。

```bash
m=research.S3_parameter_realizability.REF_SAMPLER_PILOT01
python -B -m unittest discover -s tests -p 'test_s3_ref_sampler_pilot01*.py' -v
python -m compileall -q research/S3_parameter_realizability/REF_SAMPLER_PILOT01
```

实际运行检出证据中登记的执行提交。授权服务器保管 `PRIVATE_RUN`、`PRIVATE_APPROVAL`、`AUTH_PYTHON`、`AUTH_E001_SOURCE`、`AUTH_MODEL_SNAPSHOT`，及原始 32 字节种子。执行前用审批记录和两份协议设计 SHA 生成四段共用的私有授权文件。每段分别测量可用资源，新进程使用同一块实际 H20、同一驱动，各段必须签发完整前置回执。以下为顺序入口。

```bash
umask 077
git rev-parse HEAD
sha256sum research/S3_parameter_realizability/REF_SAMPLER_PILOT01/{design,exec01_design}.json
stage=certify  # subsequently sample, replay, or score after prerequisite PASS
"$AUTH_PYTHON" -B -m "$m.launch_exec01" "$stage" --run "$PRIVATE_RUN" \
  --authority "$PRIVATE_APPROVAL" --python "$AUTH_PYTHON" \
  --source "$AUTH_E001_SOURCE" --snapshot "$AUTH_MODEL_SNAPSHOT"
```

C2 结束或中断后，可在服务器独立重建承诺种子、已提交 token、实际历史及当前游标的对应关系。下列命令不推进位流或新增生成。

```bash
python -B -m "$m.sampling_ledger" --sample-dir "$PRIVATE_RUN/stages/sample" \
  --private-seed "$PRIVATE_RUN/seed.bin" --output "$PRIVATE_LEDGER_AUDIT"
```

在独立 CPU 归档步骤中，从固定执行代码读取回执，在授权服务器检查受限原始证据与校验值。归档工具的源码单独归入证据提交，四段运行均保留固定执行提交。归档工具可以通过 `PYTHONPATH` 使用该执行提交的数值模块，且没有模型调用。

```bash
PYTHONPATH="$PRIVATE_EXECUTION_CHECKOUT" python -B "$PRIVATE_ARCHIVE_TOOL" \
  --run "$PRIVATE_RUN" --output "$FRESH_REDACTED_EXPORT"
python -B -m "$m.estimate_exec01_resources" \
  --results "$FRESH_REDACTED_EXPORT/numerical_results.json" --output "$FRESH_RESOURCE_ESTIMATE"
```

[执行补件](../../research/S3_parameter_realizability/REF_SAMPLER_PILOT01/EXEC01_PROTOCOL.md) · [种子承诺](seed_commitment.json) · [授权范围](approval_scope.json)
