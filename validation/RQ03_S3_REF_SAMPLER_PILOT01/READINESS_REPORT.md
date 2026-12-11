# PILOT01 CPU 准备状态

**CPU_PREPARATION_PENDING_SEPARATE_APPROVALS**。以 EXEC02 固定归档为证据基线，复算 144 个 FD 工作包、44,928 次前向记录、144/144 恢复哈希和 16 个连续窗口；88 项单档通过，56 项单档超限完整保留。R1 已关闭，整体科学审核为 CONDITIONAL_PASS。原始权重与受限资产未在本轮重算。[补充审核](../RQ03_S3_PRE02_EXEC02/REVIEW01_SUPPLEMENT.md)

生产 Score 先验证全路径证据，再在每次反传前比较同一次 VJP 前向的完整 FP32 词表原值与 FP64 logp 字节。16 项 CPU 测试使用人工原值和假的反传闭包验证失配可阻止当前反传、后续路径和部分提交。目标 logp 保持相同的非目标 logit 置换、FP64 末位差、错误历史与词表长度、缺失回放、非有限投影、错误批准、被改动的前置证据与执行源码均有测试。[CPU 测试日志](cpu_tests.log) · [源码](../../research/S3_parameter_realizability/REF_SAMPLER_PILOT01/primal_gate.py)

人工 151,936 词逐项通过 Q30 与 96 位有理数包络包含性核对。边界测试覆盖完整尾部、未决区间和同游标延续。人工非均匀大词表的 256 个测试区间中 250 项可由快速包络认证，6 项保持未决。这些数值不是实词表或 GPU 性能测量。[合成计时](synthetic_vocab_timing.json) · [真实词表协议](../../research/S3_parameter_realizability/REF_SAMPLER_PILOT01/CERTIFICATION_PROTOCOL.md)

C1 真实 H20 词表认证、C2 最小新采样、C3 独立概率回放、C4 真实 64 方向 Score 均等待各自批准，均为 NOT_RUN。本轮真实模型调用、GPU 占用、真实生成和梯度计算均为 0。固定的两前缀、独立 A/B 各一条是本次登记的最小工程配额。G32/G64/G128 仅有资源方案。[资源计划](RESOURCE_PLAN.md) · [审批清单](APPROVAL_CHECKLIST.md)
