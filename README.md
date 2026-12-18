# VPR · Variational Principles of Reasoning

**推理变分原理**

> Correctness First: Finding Optimal Reasoning Paths between Solving Utility and Computational Cost.
>
> 正确性优先，在求解收益与计算成本之间寻找最优路径。

VPR 是研究大语言模型推理效率的长期科研项目。项目结合变分法、概率论、信息几何、量子变分理论、离散数学和强化学习，研究推理路径的选择及其计算成本，逐步构建有数学依据和可复现实验证据的优化算法。学术目标是形成具有独立科学贡献的 ICML 主会级研究成果。

**当前核心问题**　[模型能否学会管理自己的推理过程？](research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md) 在新问题上选择路线、判断继续计算的价值并适时作答。以平均求解能力保持和全部路径成本降低为共同目标，同时追踪逐题损失与跨训练稳定性。

CFVO（Correctness-First Variational Optimization）是候选方法之一。项目将其与直接成本惩罚、动态规划、反事实估值及元推理同条件比较。单独检验成功路径重加权能否产生可迁移的额外收益，分别记录理想测度、共享网络与真实模型层面的证据。

## 当前研究进度

2026-12-18 · [COMPARISON01 结果](validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/REPORT.md)。用同样的训练起点和配对反馈，单独加入成功条件指数倾斜。两种学习器都减少查询，同时损失约 1 个百分点的成功率。四项主比较均未达标。仅限小型合成环境，待独立科研审核。

**当前研究问题**　[学习受约束的推理决策规则](research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/RESEARCH_DIRECTION.md)。借鉴最速降线，在完整推理路径上定义成本和求解要求。检验同一个决策机制能否随问题、可用资源与中间状态改变路线。[C1–C4 实验设计](research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/PROTOCOL.md)从可精确求解的小系统开始。

截至 2026-12-17，研究推进到 **S3 参数空间变分可实现性（Variational Parameter Realizability）**。核心问题是，如何从完整推理轨迹中提取能跨样本重现、跨题共享的变分信号，以及共享参数能否据此降低求解成本并维持指定自动验证器的通过率。后续不再安排真人正确性校准，保留独立科研审核。

| 阶段 | 可复核的结论 | 原始证据 |
| --- | --- | --- |
| S1 路径空间 | RQ01 E001 已完成 23,040 条续写，得到自动判定下的经验压缩前沿 | [E001 探索性结果](https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/SCIENTIFIC_RESULTS.md) |
| S2 有限采样 | 置信集证书的理论研究完成，两项实用性门槛未达到 | [S2 收尾判断](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ02_T003/S2_FINAL_SUMMARY.md) |
| S3 真实模型几何 | 768 条固定参考路径完成采样、回放和 Score 测量。四项主检验区间均跨零，H3.1–H3.3 无定论 | [G32 正式结果](https://github.com/c15726592829-cdog/VPR/blob/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0/validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/SCIENTIFIC_RESULTS.md) |
| S3 校准与复核 | CPU 事后诊断已完成，真人双审 0/65。当前不能从自动判定推断真实正确率 | [CALDIAG01 科研决策](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/SCIENTIFIC_DECISION_REPORT.md) |
| S3 同题压缩与成功构成 | E002 已执行，待审核。同题目标相对混合目标的 B 批读数提高 0.388，自身仍为 −0.424。四项主要区间均跨零 | [E002 事后探索](validation/RQ03_S3_GEOMETRY_E002/REPORT.md) |
| S3 方向迁移诊断 | 在原划分中，其他题的信号贡献 −0.401。同题同设备交换后，评价读数正负都有。复用原样本，待审核 | [TRANSFER01 报告和图表](validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/REPORT.md) |
| S3 信号与噪声 | 已知真值的控制表明零信号时也可有较大拟合能量。真实 12 题目标不可估，10 题次要结果待审核 | [SIGNAL01 报告和图表](validation/RQ03_S3_GEOMETRY_E002_SIGNAL01/REPORT.md) |
| S3 度量稳定性 | 固定 10 题、V0、64 维的三种正则化均缩小局部尺度偏差，未见稳定的同题正收益。复用已有 G32，待审核 | [STABILITY01 报告和图表](validation/RQ03_S3_GEOMETRY_E002_STABILITY01/REPORT.md) |
| S3 跨题迁移 | 在 G32 留出整题后，固定 10 题的共享筛选法只有 1/4 折满足联合条件。全 12 题条件目标不可估，待审核 | [GENERALIZATION01 报告和矩阵](validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01/REPORT.md) |
| S3 信号分离 | 10 题上同题方向较常指向降本。留题迁移缺乏稳定证据，4 种原幅度预测的题均误差均高于零预测。12 题主目标不可估，待审核 | [SEPARATION01 报告和图表](validation/RQ03_S3_GEOMETRY_E002_SEPARATION01/REPORT.md) |
| S3 条件决策 | 在可精确求解的合成系统中，学习成功概率后按已知约束选路线。四种情形均有未达标记录。没有新增大模型计算，待审核 | [CONDITIONAL01 结果](validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01/REPORT.md) · [交互页](validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01/explore.html) |
| S3 策略学习 | 小型合成策略只凭终局反馈学习取证和选路。学到部分价格与线索信号，未超过最优固定深度基准，待审核 | [POLICY01 结果](validation/RQ03_S3_GEOMETRY_E002_POLICY01/REPORT.md) · [交互页](validation/RQ03_S3_GEOMETRY_E002_POLICY01/explore.html) |
| S3 探索与价值 | 三种探索安排下，价值控制均提高合成题成功率，也增加费用。主比较未达到降本要求，待审核 | [EXPLORATION01 结果](validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/REPORT.md) · [交互页](validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/explore.html) |

### 从已有数据检查 S3

在包含上述提交历史的本分支根目录，用 Python 3.10+ 运行。第一条只依赖标准库和 Git，第二条另需 NumPy。均无需模型或服务器权限。

```bash
python -B scripts/verify_s3.py --check-current
python -B -m scripts.recheck_s3_costs
```

[复核报告与命令](validation/RQ03_S3_G32_REVIEW/README.md)区分同题成本变化和成功样本构成变化，并列出已核验的文件、统计口径和局限。所有新增分解均为事后探索。未执行实际参数更新，尚不能确认训练收益。

## 研究入口

| 文档 | 用途 |
| --- | --- |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | 当前阶段、证据和待办 |
| [AGENTS.md](AGENTS.md) | 后续 AI Agent 与 Codex 的科研工作规范 |
| [roadmap/](roadmap/README.md) | S0–S6 的顺序、依赖与推进条件 |
| [theory/](theory/README.md) | 理论版本、推导和独立数学复核 |
| [research/](research/README.md) | 阶段记录、科学猜想和验收 |
| [experiments/](experiments/README.md) | 实验编号、协议冻结、运行与复现记录 |
| [papers/](papers/README.md) | 独立科学贡献与正式论文计划的审查条件 |

历史 EL-GRPO 资料归入 [archive/](archive/README.md)。引用实验时请给出阶段、Run ID 和归档提交。S1 的 `e001-g128-001` 与 S3 的 `geometry-e001-g32-001` 使用不同的参考概率模型，不能合并为同一批样本。
