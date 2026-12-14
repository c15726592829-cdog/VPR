# S3 · 参数空间可实现性

[GEOMETRY-E001-CALDIAG01](GEOMETRY_E001_CALDIAG01/PROTOCOL.md) 以 G32 固定证据执行 CPU 事后诊断。原审核 CONDITIONAL_PASS，H3.1–H3.3 仍无定论。65 条原候选已核验，真人判定 PENDING。保留原实验与历史失败。[诊断与决策](../../validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/SCIENTIFIC_DECISION_REPORT.md) · [统计术语更正](../../validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/BOOTSTRAP_INTERPRETATION_ERRATUM.md)

部分理论完成。结合 S1 的目标分布和 S2 的统计条件，复核参数化模型的可实现性、投影误差与适用范围。为 S4 明确参数更新可检验的条件。

[RQ03-T001](T001/README.md) 已完成 CPU 机制验证及 M1/M2 补做。[S3-PRE01](PRE01/PROTOCOL.md) 获准在共享 H20 上回放既有路径，8 条哨兵回放均完成，随后因一致性门槛失败停止。Score 提取为 NOT_RUN，等待独立审核。[回放执行报告](../../validation/RQ03_S3_PRE01/EXECUTION_REPORT.md)

[S3-PRE01-DIAG01](PRE01_DIAG01/PROTOCOL.md) 完成获批的原路径四格精度和后端诊断，报告 ROOT_CAUSE_PARTIALLY_IDENTIFIED。后续 score 保持 NOT_RUN。[诊断证据](../../validation/RQ03_S3_PRE01_DIAG01/EXECUTION_REPORT.md)

[S3-PRE02](PRE02/PROTOCOL.md) 完成统一 FP32 参考概率核的数学定义与后续验收设计。[独立复算](../../validation/RQ03_S3_PRE01_DIAG01/REVIEW01.md)保留原 D0 的定量复现偏差。真实模型计算及新采样为 NOT_RUN。

S3-PRE02-EXEC01 的单设备三路回放和重复性通过，shape 门槛有四项 TV 超限，Score 保持 NOT_RUN。[执行证据](../../validation/RQ03_S3_PRE02_EXEC01/EXECUTION_REPORT.md)

[S3-PRE02-EXEC02](PRE02_EXEC02/PROTOCOL.md) 完成限定单路径参考和同族 Score 验证，等待独立科研审核。EXEC01 批形状失败保持原状，未启动新采样或几何估计。[执行证据](../../validation/RQ03_S3_PRE02_EXEC02/EXECUTION_REPORT.md)

[S3-REF-SAMPLER-PILOT01](REF_SAMPLER_PILOT01/PROTOCOL.md) 完成 CPU 硬门槛修订与真实词表认证预登记。EXEC02 补充审核仍为 CONDITIONAL_PASS。资源和实际研究阶段等待独立批准。[审批清单](../../validation/RQ03_S3_REF_SAMPLER_PILOT01/APPROVAL_CHECKLIST.md)

S3-REF-SAMPLER-PILOT01-EXEC01 已完成分段批准的 H20 工程验证。新参考路径与独立回放逐位置一致，全部 64 方向的生产 Score 和 D8/D48 的局部 JVP 已产生完整证据，等待独立科研审核。正式 G 规模与 Fisher 待另行批准。[执行证据](../../validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01/EXECUTION_REPORT.md)

PILOT01-EXEC01 的四路径工程范围已获独立 PASS。S3-GEOMETRY-E001 完成固定前缀混合几何、统计和双验证器规则预登记，CPU 向量区间与断点验证通过。多设备资格与正式样本和科学分析待分阶段授权。[GEOMETRY-E001 协议](GEOMETRY_E001/PROTOCOL.md) · [CPU 准备](../../validation/RQ03_S3_GEOMETRY_E001/EXECUTION_REPORT.md)

GEOMETRY-E001-EXEC01 在 PR #26 固定基线上完成 CPU 补件，增加次要预测量、KL 匹配、重采样诊断及生产身份校验。双设备资格和正式 G32 保持分阶段待授权。[执行补件](GEOMETRY_E001/EXEC01_PROTOCOL.md)

[研究路线](../../roadmap/README.md)
