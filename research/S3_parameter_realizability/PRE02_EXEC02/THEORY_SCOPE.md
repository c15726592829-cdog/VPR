# EXEC02 科学范围

正式条件核只在固定设备与数值栈的单条实际前缀上计算。输入是 B=1、无填充、无缓存、eager attention 的 FP32 前向。输出采用最后有效位置的全词表 logits 和原 PRE02 的 FP64 归一化。停止树、BF16 同源权重的 FP32 提升、方向库及锚定可微延拓均沿用。TF、KV、批处理及 padding 算法仅作旧实验的工程对照。

数学独立审核证明了条件核和有限停止树的归一化，推导了同族 Score 的零均值，并用反例说明批实现不等价时单路径测度仍可成立。[数学必要性审核](../../../validation/RQ03_S3_PRE02_EXEC02/MATHEMATICAL_NECESSITY_REVIEW.md)

EXEC02 的经验证范围由指定模型、数值栈、有效前缀及有限 probes 界定。历史 EXEC01 形状失败、Score 未运行和后验限定范围全部保存。
