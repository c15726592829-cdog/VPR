# 参考概率核三路回放

两轮均完成全部 16 条路径，其中 14 条为原生 EOS，2 条为 1,024 token 长度截断。每轮每种方法均计算 6,186 个目标 token。Canonical 逐前缀每步使用真实有效形状、单批、无 padding、无缓存，KV 由原生 DynamicCache prefill 后逐步推进，TF 使用整段有效输入和 `logits_to_keep=T`。三种方式均对 FP32 模型 logits 执行 FP64 log-sum-exp。分别保存 FP64 路径和及基于同一 logp 的 FP32 归约。[冻结计划](../RQ03_S3_PRE02/REFERENCE_KERNEL_VALIDATION_PLAN.md) · [逐条数值](numerical_results.json)

两轮配对数值相同。以下累计差为整条有符号差之和的绝对值，并取 16 条路径中的最大值。

| 每轮配对 | p99（nat） | 逐 token 最大差（nat） | FP64 累计差最大值（nat） | FP32 累计差最大值（nat） |
| --- | ---: | ---: | ---: | ---: |
| Canonical–KV | 1.01152e−5 | 2.47912e−5 | 8.19121e−5 | 9.15527e−5 |
| Canonical–TF | 2.50983e−5 | 6.11832e−5 | 1.61555e−4 | 1.52588e−4 |
| KV–TF | 2.70632e−5 | 5.66146e−5 | 1.92657e−4 | 1.98364e−4 |

6 个轮次×配对单元全部通过原门槛，逐路径最大差及累计差超限均为 0/16。对同一参考点的已观察路径而言，三路选中 token 的概率近似一致；词表分布在 shape 干预下另有独立门槛且未通过。允许继续研究严格定义的单条前缀调用，但本协议的组合门槛已停止，无法据此认定批形状等价或进入 Score。[形状报告](CAUSAL_SHAPE_VALIDATION_REPORT.md)
