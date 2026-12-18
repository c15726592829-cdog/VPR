# VPR 研究路线

2026-12-18 · [论文工作稿与研究思路](../papers/VPR_trajectory_transfer/REVIEW.md)。先区分同次轨迹节费与换次可重复的信号，再判断固定生成核的可执行性与跨题学习价值。不同试验的基线和成本分母单列。保留历史路线与全部负结果。

2026-12-18 · [S3 研究思路更新](../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md)。围绕让模型自主学会高效求解，区分计算价值、路线选择、完整轨迹评价与共享参数实现。以配对消融验证变分组件的独立贡献，允许其他方法在相同条件下胜出。

2026-12-16 · S3 新增[条件化决策的机制研究](../research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/RESEARCH_DIRECTION.md)。在完整路径上追踪成功率、计算成本与资源限制。先用可精确求解的系统检验固定路线、相反需求、约束切换与状态反馈。保留原 S0–S6 依赖和历史研究问题编号。

按算法实际实现顺序推进。进入下一阶段前，登记前置阶段的证据、未决问题与适用范围。

| 阶段 | 研究任务 | 初始状态 | 依赖与阶段产出 |
| --- | --- | --- | --- |
| [S0](../research/S0_foundation/README.md) | 基础数学建模及实验协议 | 基础建模已完成，协议待冻结 | 复核数学基线，确定后续阶段使用的定义、证据分类和实验管理协议 |
| [S1](../research/S1_path_frontier/README.md) | 理想推理路径及压缩前沿 | 待开展新实验 | 依赖 S0 的建模与协议管理基线，核查理想路径前沿及其验证范围 |
| [S2](../research/S2_statistical_estimation/README.md) | 有限采样与统计估计 | 待研究 | 依赖 S1 的目标与理想参考，评估估计误差和采样条件 |
| [S3](../research/S3_parameter_realizability/README.md) | 参数空间可实现性 | 部分理论完成 | 依赖 S1 的目标与 S2 的统计条件，评估参数化模型可实现范围 |
| [S4](../research/S4_constrained_optimization/README.md) | 正确性约束参数优化 | 待实现与验证 | 依赖 S2、S3 的结论，验证有限步长、采样和数值近似下的更新 |
| [S5](../research/S5_local_path_optimization/README.md) | 局部推理路径优化 | 候选增强模块 | 依赖 S1 的路径结论与 S4 的受约束更新，审查局部条件与全局目标的关系及额外成本 |
| [S6](../research/S6_integrated_algorithm/README.md) | 完整算法与综合验证 | 长期目标 | 依赖 S1–S4 的核心证据和对 S5 适用性的评审，按证据决定是否纳入 S5 |

[CFVO 研究路线原件 v1.0](CFVO_RESEARCH_ROADMAP_v1.0.md)提供历史研究设计及候选协议。现行 VPR 阶段、正式实验编号及门槛以本路线、[当前状态](../PROJECT_STATUS.md)和逐阶段冻结的协议为准。待在 S0 核对并记录版本间的编号或条件差异。
