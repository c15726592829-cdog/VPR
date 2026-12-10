# RQ03-T001-SUPPLEMENT01 研究交接

M1 和 M2 已完整执行，填补 [PR #17](https://github.com/c15726592829-cdog/VPR/pull/17) 确认的两项 RQ03-T001-F 有限样本缺口。协议提交 `c00ca0c669ca0f9a7db6d960c11e8258327d2d6d` 早于科学运行。结果与独立复算在同一补做分支归档，待下一轮独立科研审核。

| 项目 | 主要结论 |
| --- | --- |
| **M1 跨维度** | 精确可行能量单调。有限样本的总体成本改进可下降，G8 中心等值 5→6 维的配对下降为 −166.45，按 A 的 KL 重标后仍下降 0.123。升维也可能增加改进和正确率风险。坏条件数出现在满秩格，单看秩不足以解释异常。 |
| **M2 共享参数** | G512 总体等值的 160 对均至少有一个前缀负导数，其中 84 对总体正确率方向非负。逐前缀等值在本二维模型无实质下降方向；逐前缀单边有正成本导数，但仍有 79/160 对真值违反一项局部约束。单边负导数幅度随 G 下降，符号频率仍受零边界影响。 |
| **复算与工程** | M1 640 对、4,480 维度对、49,280 方向；M2 640 对、2,560 方向。全量独立核对通过，Linux 143 项和 CFVO 数学核验通过。 |
| **历史勘误与归档** | E001 为 22,117 条 EOS、923 条触顶，原文保留，勘误和独立审核索引已追加。旧 BPO v2 找到运行日志并定位 36 个缺失槽，仍为 PARTIAL；Stage 2B 保持 UNKNOWN。 |
| **S3-PRE01** | 固定 64 个外积方向，16/32/64 维来自严格嵌套，已归档内容哈希、回放指标、秩及退化回退规则和资源边界。协议可提交审批，状态仍为 PROPOSED_PENDING_PI。 |

本轮证据支持人工参考模型中的几何约束代价和有限样本失配。未支持“升维保证真总体收益递增”“有限样本约束能保证总体正确率”或“阻尼总能兼顾安全与效用”。共享 GPU 适用于下一阶段获批的真实模型回放。S3-PRE01 实际模型的 replay 一致性、score、有限步收益和 H3.1–H3.3 仍缺真实证据；PRE01 的 56 条及 E001 的 192 条人工裁决仍 PENDING。

[执行报告](validation/RQ03_T001_SUPPLEMENT01/EXECUTION_REPORT.md) · [M1](validation/RQ03_T001_SUPPLEMENT01/M1_NESTED_FINITE_SAMPLE_REPORT.md) · [M2](validation/RQ03_T001_SUPPLEMENT01/M2_SHARED_PREFIX_FINITE_SAMPLE_REPORT.md) · [独立复算](validation/RQ03_T001_SUPPLEMENT01/INDEPENDENT_RECOMPUTATION.md) · [S3-PRE01 审批准备](validation/RQ03_T001_SUPPLEMENT01/S3_PRE01_APPROVAL_CHECKLIST.md)
