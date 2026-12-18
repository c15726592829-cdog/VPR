# VPR-S3-E002-LLMVAR01 · 审核入口

`llmvar01-001` · **EXECUTED_PENDING_REVIEW** · 2026-12-18 · [独立 PR #42](https://github.com/c15726592829-cdog/VPR/pull/42)

主比较节省 4.56% token，V0 成功差区间跨零，V1 点估计下降。维持 **INSUFFICIENT_EVIDENCE**。工程执行完成，独立科研审核待进行。

| 审核问题 | 证据 |
| --- | --- |
| 如何确定优化对象、预算及门槛 | [协议](../../research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01/PROTOCOL.md) · [设计](../../research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01/design.json) |
| 成功变化、成本、方法归因 | [科研报告](REPORT.md) · [效果区间](paired_effects.svg) · [全量聚合](results.json) · [逐题表](per_question.csv) |
| 样本隔离与选路锁定 | [资产及版本](export/preflight.json) · [题单](export/roster.json) · [拟合概率](export/policies.json) · [选路](export/choices.json) · [提交前哈希](export/commitment.json) |
| 全路径复算 | [1,024 条拟合记录](export/fit.json) · [3,072 条测试记录](export/test.json) · [V0/V1 事后诊断](label_diagnostics_posthoc.json) |
| 两卡记录与吞吐 | [执行说明](EXECUTION.md) · [核算](compute.json) · [拟合日志](fit.log) · [留出日志](test.log) · [完整批次和监测记录](export/) |
| 可复核性 | [数值独立实现](../../research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01/verify.py) · [复算结果](independent_verification.json) · [受限文件哈希索引](export/restricted_audit.json) · [复现命令](REPRODUCE.md) · [制品清单](artifact_manifest.json) |
| 回归测试 | [完整 Linux 结果](pytest_full.log) · [CFVO 核验](math_check.log) · [历史完整性](historical.log) · [Windows 首轮](pytest_windows_initial.log) · [精简 Linux 首轮](pytest_linux.log) |

## 提交链

- [#41 研究起点](https://github.com/c15726592829-cdog/VPR/commit/353bfd7225dc0c96df2e0af2181f6b4b3adb4e3a)
- [事前协议 fcb1f871](https://github.com/c15726592829-cdog/VPR/commit/fcb1f8716accfb4dd91e25aa8e925568841f9c81)
- [实际执行源码 793392d8](https://github.com/c15726592829-cdog/VPR/commit/793392d84f556d21c879598cdce24628b9717f41)
- [拟合归档、测试选路承诺和统计程序 a4ca4939](https://github.com/c15726592829-cdog/VPR/commit/a4ca4939f5a4650f9d5aaf87f680b178579a071b)
- [数字证据和独立复算 b0357545](https://github.com/c15726592829-cdog/VPR/commit/b035754505b1636889d222de66e62bdb98cee6b2)

## 数据字典

一条记录对应一个题号、一个重复、一个动作。用 `id`、`rep`、`a` 连接，`key` 和 `pos` 定位该批内样本。动作 0 至 3 依次为标准、仅降温、仅精简、精简并降温。重复 0、1 对应物理卡 4、3。成本为 `input + out`。若原生 EOS 终止，输出长度含该 EOS。每个回答有输出 ID 序列的 SHA-256、终止状态、双验证器的二元标签及详细状态。相同文本或输出哈希均保留，绝不按内容去重。

在 results.json 中，expected 为按承诺概率积分，drawn 为已抽签决策实际命中的路径。policies 提供总体、分库、分重复均值，KL_minus 和 versus_standard 的差值顺序分别为 KL 减比较对象、各策略减标准。saving 为正表示节费。各成功率及其差值均为比例，报告中的差值换算成百分点。
