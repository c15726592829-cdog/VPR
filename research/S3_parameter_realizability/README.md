# S3 · 参数空间可实现性

## 当前研究入口

2026-12-19 UTC · [E003 跨生成复验](GEOMETRY_E003_REPRODUCIBILITY/PROTOCOL.md) · [首轮封存](../../validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY/AB_SEAL.md) · [证据与状态](../../validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY/README.md)。先固定同题的动作偏好和逐题预报，再用新回答检验节省与自动成功率。

2026-12-18 · [LLMVAR01 双 H20 协议](GEOMETRY_E002_LLMVAR01/PROTOCOL.md) · [真实 Qwen 成本与成功率](../../validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/REPORT.md) · [复核入口](../../validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/README.md)。在可执行选路集合中直接约束拟合成功率。384 道留出题上成本下降，能力保持及变分增量均未建立。

2026-12-18 · [COMPARISON01 预登记](GEOMETRY_E002_COMPARISON01/PROTOCOL.md) · [理论与事后诊断](GEOMETRY_E002_COMPARISON01/THEORY.md) · [结果](../../validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/REPORT.md) · [证据](../../validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/README.md)。当前强度的指数附加项未达到效率要求。把理想目标投影到固定环境下的动作表后，成功质量保持未能延续。证据限于合成系统。

2026-12-18 · [研究主线与对照原则](GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md)。以模型的可迁移求解策略为研究对象，保留最速降线的完整过程视角，单独验证成功轨迹变分重加权的贡献。

2026-12-18 · [ROBUST01 逐题分配与回退](GEOMETRY_E002_ROBUST01/PROTOCOL.md) · [数学推导](GEOMETRY_E002_ROBUST01/THEORY.md) · [结果](../../validation/RQ03_S3_GEOMETRY_E002_ROBUST01/REPORT.md) · [证据](../../validation/RQ03_S3_GEOMETRY_E002_ROBUST01/README.md)。64 次配对训练中，逐题控制与分半检查使同时达标从 SAFE 的 12 次提高到 ROBUST 的 41 次。整套回退 23 次，仍有 9 个题次退步。合成平均效率获得支持，稳定性证据不足。

2026-12-17 · [CONSTRAINED01 成功率约束与资源分配](GEOMETRY_E002_CONSTRAINED01/PROTOCOL.md) · [数学推导](GEOMETRY_E002_CONSTRAINED01/THEORY.md) · [留出结果](../../validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01/REPORT.md) · [复算](../../validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01/README.md)。原选路网络固定后，配对反馈学习继续收益，独立开发题选择费用系数。主测试平均成功率提高 0.0315 个百分点，平均费用下降 3.08%。43/64 次回退，12/20 题成功率下降。独立科研审核待完成。

2026-12-17 · [EXPLORATION01 探索与显式价值](GEOMETRY_E002_EXPLORATION01/PROTOCOL.md) · [推导](GEOMETRY_E002_EXPLORATION01/THEORY.md) · [六种组合及未达标证据](../../validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/REPORT.md)。三种训练安排下，按估值决定停步均提高了合成题的平均成功率和探查费用。主比较未满足降本要求，待独立审核。

2026-12-16 · [POLICY01 付费取证与终局反馈](GEOMETRY_E002_POLICY01/PROTOCOL.md) · [推导与事后分解](GEOMETRY_E002_POLICY01/THEORY.md) · [结果与纠错说明](../../validation/RQ03_S3_GEOMETRY_E002_POLICY01/REPORT.md)。小型合成策略从终局信号和真实价格获得部分净收益。16 次训练中有 8 次几乎不主动探查，双次额度下低于最优固定深度基准。独立科研审核待完成。

2026-12-16 · [CONDITIONAL01 研究动机](GEOMETRY_E002_CONDITIONAL01/RESEARCH_DIRECTION.md) · [四组受控实验](GEOMETRY_E002_CONDITIONAL01/PROTOCOL.md) · [信息价值推导](GEOMETRY_E002_CONDITIONAL01/THEORY.md) · [结果及审计](../../validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01/README.md)。合成系统可用同一套概率模型配合已知约束改变路线。交互表示、状态可见性和估计误差均影响选择。真实模型迁移仍未验证，待独立科研审核。

2026-12-16 · [SEPARATION01 分解与整题留出](GEOMETRY_E002_SEPARATION01/PROTOCOL.md) · [交叉能量、精确重分和负向控制](GEOMETRY_E002_SEPARATION01/THEORY.md) · [合成与历史数据结果](../../validation/RQ03_S3_GEOMETRY_E002_SEPARATION01/REPORT.md)。用同题跨批、异题对齐及零向量预测分别检查可重复性、共享与幅度。固定 10 题上低维同题方向较常指向降本，留出整题后的统一方向缺乏稳定证据。全 12 题条件成本仍不可估，待科研审核。

2026-12-16 · [GENERALIZATION01 留整题设计](GEOMETRY_E002_GENERALIZATION01/PROTOCOL.md) · [完整续写与可迁移方向](GEOMETRY_E002_GENERALIZATION01/THEORY.md) · [成本、通过率和题对矩阵](../../validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01/REPORT.md)。仅从来源题提取方向和度量。主比较未见稳定正向迁移，保留敏感性分析中的正向组合与方向缺失。待独立科研复查。

2026-12-15 · [STABILITY01 冻结对照](GEOMETRY_E002_STABILITY01/PROTOCOL.md) · [约束与尺度](GEOMETRY_E002_STABILITY01/THEORY.md) · [结果和独立复算](../../validation/RQ03_S3_GEOMETRY_E002_STABILITY01/README.md)。按相同原始度量匹配局部二次量后，稳定尺度与保持正向同题迁移仍需分别检验。全 12 题目标不可估，固定 10 题结果仅作事后诊断。

G32 使用固定 FP32 单路径参考核和 64 个嵌套参数方向。12 个固定前缀各有 A、B 两批，每批 32 条。A 拟合，B 独立评价。四项主检验未能确定效应符号。历史真人双审 0/65，后续不再安排真人校准。

2026-12-15 · [SIGNAL01 冻结设计](GEOMETRY_E002_SIGNAL01/PROTOCOL.md) · [分解与适用条件](GEOMETRY_E002_SIGNAL01/THEORY.md) · [结果与限制](../../validation/RQ03_S3_GEOMETRY_E002_SIGNAL01/REPORT.md)。12 题的等权题内信号缺少支持，固定 10 题的跨批信号尚无稳定正向证据。CPU 诊断已执行，待科研审核。

| 要核对的问题 | 入口 |
| --- | --- |
| 如何定义混合目标、题均目标及可实现率 | [局部几何](GEOMETRY_E001/THEORY.md) · [H3 原假设](GEOMETRY_E001/HYPOTHESES.md) · [统计补件](GEOMETRY_E001/EXEC01_STATISTICAL_ADDENDUM.md) |
| 如何生成、回放、提取 Score 及统计 | [生产](GEOMETRY_E001/production.py) · [路径](GEOMETRY_E001/path_pipeline.py) · [几何](GEOMETRY_E001/geometry.py) · [分析](GEOMETRY_E001/analysis.py) |
| 哪些研究结论可以引用 | [G32 固定结果](https://github.com/c15726592829-cdog/VPR/blob/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0/validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/SCIENTIFIC_RESULTS.md) · [CALDIAG01 固定报告](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/SCIENTIFIC_DECISION_REPORT.md) |
| 如何复核平均成本变化来自哪里 | [事后分解、算法和核查记录](../../validation/RQ03_S3_G32_REVIEW/README.md) |
| 直接优化题内信号能否在另一批路径缩短同题推理 | [E002 冻结方案](GEOMETRY_E002/PROTOCOL.md) · [数学推导](GEOMETRY_E002/THEORY.md) · [跨批结果与限制](../../validation/RQ03_S3_GEOMETRY_E002/REPORT.md) |
| 题内目标跨批失配与哪些信号和划分有关 | [TRANSFER01 方法](GEOMETRY_E002_TRANSFER01/PROTOCOL.md) · [贡献矩阵与交换诊断](../../validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/REPORT.md) · [技术复核](../../validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/TECHNICAL_REVIEW.md) |

E002 使用上述 G32，按六种目标与约束组合重拟合。V0 的 18 个 B 批同题点估计均为负，四项主要区间跨零。共享投影可以重新耦合正交信号，其实际迁移和风险效果仍无定论。此次事后探索待独立审核。

统计口径按[区间更正](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/BOOTSTRAP_INTERPRETATION_ERRATUM.md)解释。98.75% 为调整后单项名义水平，四项族目标为 95%。有限样本覆盖未获保证。

## 历史任务记录

以下准备状态保留各自时点的审批范围和停止结论。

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
