# 阶段研究与科学猜想管理

[工作稿与复算](../papers/VPR_trajectory_transfer/README.md) · [S3 可发表性初审](S3_parameter_realizability/PUBLICATION_REVIEW.md)。下一步用新问题和独立随机流检验成功路径的效率偏好能否迁移到下一次生成。

[当前研究问题与方法判据](S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md) · 在保持求解能力的条件下减少完整推理成本，检验计算价值学习、变分目标和共享参数实现各自的贡献。

## 2026-12-15 起的测量口径

根据研究负责人决定，从 SIGNAL01 起不再安排真人正确性校准。固定自动验证器版本、判分和异常处理规则，分别给出主口径、敏感性及分歧。不得从自动通过率直接推断真实数学正确性或完整推理链有效性。既往盲审任务维持历史快照，不代填标签。协议、代码、统计与科学结论继续独立审核。

## 阶段记录

每个阶段按需建立下列文件，附对应研究任务和证据链接。

| 文件 | 内容 |
| --- | --- |
| `README.md` | 研究问题、依赖、当前状态和入口 |
| `HYPOTHESES.md` | 猜想、唯一编号和状态变更历史 |
| `THEORY.md` | 数学对象、假设、证明、反例和适用范围 |
| `RELATED_WORK.md` | 相关工作、核实的出处及原创性比较 |
| `PROTOCOL.md` | 实验方案、冻结记录和修订记录 |
| `REPORT.md` | 实验结果、统计分析、失败案例和协议偏差 |
| `ACCEPTANCE.md` | 验收标准、证据与决定 |
| `PUBLICATION_REVIEW.md` | 独立科学贡献及正式论文计划的审查 |

## 科学猜想

使用全仓唯一编号，例如 `S1-H01`。记录科学问题、数学依据、基本假设、可证伪预测、实验控制变量、评价指标、支持与否决条件、实验结果、理论边界和潜在论文价值。状态变更附日期与证据。

| 状态 | 含义 |
| --- | --- |
| `PROPOSED` | 已提出 |
| `UNDER_REVIEW` | 正在审查 |
| `THEORETICALLY_PROVEN` | 在明确假设下已证明，须关联定理或证明 |
| `EXPERIMENT_PENDING` | 等待实验 |
| `EXPERIMENT_RUNNING` | 实验执行中 |
| `SUPPORTED` | 得到实验支持 |
| `REJECTED` | 被实验否决 |
| `INCONCLUSIVE` | 证据不足 |

定理证明状态记录在理论文件，工程任务状态记录在 Issue 与项目状态文件，科学猜想状态记录在 `HYPOTHESES.md`。数学证明、数值一致性检查和真实模型实验分别附证据。阶段验收依据见 [研究路线](../roadmap/README.md)。
