# 复算与分段启动命令

本轮可复跑的命令只用 CPU 人工输入和固定 Git 证据。运行环境为 Python 标准库；测试不加载 Torch、不执行真实模型或梯度。

```bash
m=research.S3_parameter_realizability.REF_SAMPLER_PILOT01
python -m unittest discover -s tests -p 'test_s3_ref_sampler_pilot01.py' -v
python -m "$m.review_exec02" --output "$FRESH_R1_JSON"
python -m "$m.plan_resources" --output "$FRESH_RESOURCE_JSON"
python -m "$m.bench_intervals" --output "$FRESH_CPU_VOCAB_TIMING"
python -m "$m.pilot" --help
```

以下四个命令的 GPU 执行权各自独立。审批为 PENDING 时保持未启动。批准后从对应提交检出，核验工作区与设计摘要，先在受限环境记录 nvidia-smi 设备数、空闲显存、负载与其他计算进程的去标识化计数。批准文件实际 SHA 与阶段回执一起保留。设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，使已批准的 `CUDA_VISIBLE_DEVICES` 物理索引与 nvidia-smi 一致。驱动作为 `EXEC01_DRIVER` 环境变量复用已审核的运行时。审批引用 UTC 边界和正的最大秒数；下列外层 timeout 另行限制受批作业时限。

```bash
m=research.S3_parameter_realizability.REF_SAMPLER_PILOT01
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
git diff --quiet HEAD -- || exit 2
execution_commit="$(git rev-parse HEAD)"
sha256sum research/S3_parameter_realizability/REF_SAMPLER_PILOT01/design.json

# 私有变量指向已授权的冻结资产、Python 运行时、空结果目录和各自审批文件。
# sample / replay 使用相同私有种子及其批准 SHA-256。其余阶段不使用种子。
case "$APPROVED_STAGE" in
  certify|score) seed_args=() ;;
  sample|replay) seed_args=(--seed-file "$PRIVATE_SEED_FILE") ;;
  *) exit 2 ;;
esac
timeout --kill-after=5s "$APPROVED_TIMEOUT_SECONDS" "$AUTH_PYTHON" -m "$m.pilot" "$APPROVED_STAGE" \
  --authorization "$PRIVATE_STAGE_APPROVAL" --execution-commit "$execution_commit" \
  --result-root "$PRIVATE_PILOT_RESULTS" --e001-source "$AUTH_E001_SOURCE" \
  --model-snapshot "$AUTH_MODEL_SNAPSHOT" "${seed_args[@]}"
```

在四段工作目录中逐段检查 `execution_status.json`、`COMPLETE.json`、原值证据、运行前后权重哈希与计算分母。完成凭证锁定设计、源码及阶段证据哈希。跨阶段不自动推进，已领取的同阶段目录不会被覆盖。未决保留同一历史与随机位坐标；若确需接续，先在新的获准记录下核对已有证书、停止点与同一位游标。脱敏导出仅包含相对索引、哈希、成本、覆盖与判定，权重、种子、完整词表及所有原始 token 留在授权目录。[权限字段模板](stage_approval_template.json) · [协议](../../research/S3_parameter_realizability/REF_SAMPLER_PILOT01/PROTOCOL.md)
