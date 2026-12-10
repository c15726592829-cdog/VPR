# EXEC02 执行报告

**CANONICAL_SCORE_VALIDATION_COMPLETE_PENDING_REVIEW**。原 EXEC01 始终为 STOPPED_REFERENCE_KERNEL_GATE_FAILED，批处理替代等价性仍为 BATCH_EQUIVALENCE_FAILED。EXEC02 限定在固定 FP32 eager、单条、无 padding、无 cache 的实际历史前缀核。数学审核、历史审核、限定参考、Score、FD、人工采样器准备分别记载。

1. 原 EXEC01 的 37,116 个逐 token 差、96 项累计配对、48 项同卡重复、6,186 对行哈希及 576 项形状数据已独立复算。四项 O5 batch TV 失败永久保留。[原实验复核](../RQ03_S3_PRE02_EXEC01/REVIEW01.md)
2. 限定参考为 CANONICAL_REFERENCE_VALIDATED_WITHIN_RESTRICTED_SCOPE。执行 18/18 个位置，完整词表原值精确匹配 162 项。[限定核报告](RESTRICTED_REFERENCE_KERNEL_REPORT.md)
3. 624/624 个 AD 位置、144/144 对 FD、44928/44,928 次 FD 前向已归档。VJP/JVP 一致性 16/16，连续差分窗口 16/16，完整主项 16/16。[Score](SCORE_VALIDATION_REPORT.md) · [有限差分](FINITE_DIFFERENCE_REPORT.md)
4. 人工采样器完成 4,096 格精确枚举和 8,192 次合成抽样。真实新生成、训练、持久参数更新和正式 Fisher 均未执行。[采样器准备](SAMPLER_READINESS_REPORT.md)

获批共享 1 张 H20，限时 4 小时，PyTorch allocator 上限 24 GiB。实际设备为 NVIDIA H20-3e 物理 6 号，驱动 595.71.05。程序耗时 3151.83 秒，CUDA 峰值分配 6.80 GiB、保留 6.93 GiB，主机峰值 RSS 9.47 GiB。153 项 CPU 回归、CFVO 数学核验与独立数值复核通过。[设备与资源](gpu_resource_summary.json) · [CPU 测试](pytest.log) · [数学日志](math_check.log) · [复算](INDEPENDENT_VERIFICATION.md)

冻结协议 `77a5ba9c672958a8562604d07917ab58ebae91ae`，实际执行 `6061a2e9fa4b346ae3deea35cb4ad656afbf1df9`。结论待独立科研审核。[执行状态](execution_status.json) · [清单](artifact_manifest.json)
