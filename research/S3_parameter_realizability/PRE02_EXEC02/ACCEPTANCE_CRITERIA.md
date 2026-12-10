# 执行验收

限定核须完整核验 18 个位置。无梯度重复、与 EXEC01 canonical 行哈希的匹配、启用梯度条件下的直接函数式前向、VJP 原值、四方向 JVP 原值以及前缀有效位置均必须逐值一致。保留任何词表误差，gate FAIL 时保留全部探针并停止正式 Score。方向与基础 FP32 权重校验均必须通过。原 EXEC01 batch 验收独立保持 FAIL。

正式 Score 的 16 个主项使用原 VJP/JVP 阈值 $10^{-4}+0.01\max(|v|,|j|)$。所有九档都执行并检查正负扰动的非零坐标及中心方向相对偏差 ≤1e−2。有效窗口至少三档连续，每档相对 VJP 和相邻差分均满足原 $5\times10^{-4}+0.02|v|$ 门槛。恢复后的全权重及目标权重哈希须匹配基准。缺失档位、未完成工作包和超限均独立记录，不以总体摘要覆盖。

状态按实际取得证据记为 RESTRICTED_REFERENCE_GATE_FAILED、STOPPED_SCORE_GATE_FAILED、RESOURCE_BLOCKED 或 CANONICAL_SCORE_VALIDATION_COMPLETE_PENDING_REVIEW。原 EXEC01 维持历史停止状态。采样器仅在人工分布验收，对真实生产栈的证书、性能和新生成授权另立。
