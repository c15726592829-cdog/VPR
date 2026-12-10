# VPR-RQ02-T001 科研审核交接

固定提交上的 T001 独立科研审核为 PASS。[审核决定与独立枚举](REVIEW01.md)。CPU 计算基于 E001 审核通过的去文本结果 e001-g128-001。本次未生成新路径，E001 历史证据和冻结协议均保留。

| 验收内容 | 审核材料 |
| --- | --- |
| 固定 u 影响函数、有限内部根、独立 A/B 漂移与随机成功数 | [数学证明](../../research/S2_finite_sampling/THEORY.md) · [条件与边界](../../research/S2_finite_sampling/PROOF_CONDITIONS.md) |
| 指数倾斜、经验似然、DRO、渐近理论、有限风险控制与强化学习相关工作 | [文献核查](../../research/S2_finite_sampling/RELATED_WORK.md) |
| 六个已知总体的 154 个独立流模拟单元 | [数值报告](NUMERICAL_VALIDATION_REPORT.md) · [逐格结果](numerical_results.json) |
| E001 逐路径复算、四档 G、四种预测对照 | [真实数据报告](E001_FINITE_SAMPLE_ANALYSIS.md) · [逐前缀结果](finite_sample_summary.json) · [与 E001 归档对照](reconciliation.json) |
| H1.2 按题交叉验证和重拟合不确定性 | [稳健性分析](H1_2_SENSITIVITY.md) · [预测与区间](h1_2_sensitivity.json) |
| E001 双验证器盲审准备 | [候选方案](VERIFIER_CALIBRATION_CANDIDATE.md) · [去文本抽样清单](calibration_candidate_sample.json) · [空白表单](review_form.json) |
| 运行状态和可复现性 | [运行日志](analysis.log) · [回归测试](pytest.log) · [CFVO 核验](math_check.log) · [重复运行校验](reproduction.log) · [命令](reproduction_commands.md) · [哈希清单](artifact_manifest.json) |
| 仍需验证事项 | [限制](LIMITATIONS.md) |

E001 指定事实逐项复现。154 个合成单元中，影响函数的有限差分与解析结果最大差 2.92e-9。局部公式在具有稳定支持的较大成功样本中较接近蒙特卡洛方差，在稀有低成本、近饱和及 G16 若干前缀上有明显差距。归档保留所有偏差与失配。E001 再分析和 H1.2 对照为探索性。人工校准继续 PENDING。
