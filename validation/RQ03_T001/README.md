# RQ03-T001 审核交接

状态为 EXECUTED_PENDING_REVIEW。基线为 T003 的 [REVIEW01](../RQ02_T003/REVIEW01.md) 归档提交 `bc4aecb3f84cd273bcdc9851cdbb4baedc100bc2`。本轮计算和最终 Linux 测试均使用 `1961ec7726fe127b0a2f42d08058436c0ca67773`。保持 S2 两项未达标的实用性结果。

| 验收项目 | 审核材料 |
| --- | --- |
| McLachlan 参数投影与同 KL 比较 | [理论](../../research/S3_parameter_realizability/T001/THEORY.md) · [几何分解](../../research/S3_parameter_realizability/T001/GEOMETRIC_DECOMPOSITION.md) · [证明条件](../../research/S3_parameter_realizability/T001/PROOF_CONDITIONS.md) |
| 反例、嵌套与数值交叉验证 | [三组反例](COUNTEREXAMPLES.md) · [数值报告](NUMERICAL_VALIDATION_REPORT.md) · [精确结果](numerical_results.json) |
| 独立 A/B、共享前缀及有限样本误差 | [有限样本分析](FINITE_SAMPLE_PROJECTION_ANALYSIS.md) · [逐方向记录](projection_summary.json) |
| 真实模型机制候选与资源估算 | [S3-PRE01 候选](S3_PRE01_CANDIDATE_PROTOCOL.md) · [资源预算](RESOURCE_ESTIMATES.md) · [只读数据核验](e001_replay_metadata.json) |
| 相关工作、预登记与猜想 | [文献与原创性](../../research/S3_parameter_realizability/T001/RELATED_WORK.md) · [协议](../../research/S3_parameter_realizability/T001/PROTOCOL.md) · [猜想状态](../../research/S3_parameter_realizability/T001/HYPOTHESES.md) |
| 确认结果及复现性 | [Linux 测试](pytest.log) · [CFVO 核验](math_check.log) · [重跑](reproduction.log) · [归档复核](archive_verification.json) · [命令](reproduction_commands.md) · [校验清单](artifact_manifest.json) |
| 待审边界 | [局限](LIMITATIONS.md) |

一维冲突例中，自由方向的正确率导数为 −0.15，而等值和单边约束下成本方向都为零。等值约束下也存在正确率随有限步长下降的例子。已复跑 137 项 Linux CPU 测试。E001 的全部续写原始 token 已在授权环境完成只读核对，未来可在不重新生成路径的情况下提取 score。真实模型的计算仍需单独批准，全部人工标注保持 PENDING。
