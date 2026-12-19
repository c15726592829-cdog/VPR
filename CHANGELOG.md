# VPR 变更记录

## 2026-12-19 UTC · VPR-S3-E003-REPRODUCIBILITY

- 在 [#43](https://github.com/c15726592829-cdog/VPR/pull/43) 先归档工作稿、研究思路和发现数据复算，再登记两模型、双面板的[独立生成复验](research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/PROTOCOL.md)。
- 保存 [AB 的承诺和逐题预测](validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY/AB_SEAL.md)、验证工具、源码换行差异的处理依据及完整 Linux 回归。

## 2026-12-18 · VPR-S3-E002-LLMVAR01

- 从 #41 接续到 [#42](https://github.com/c15726592829-cdog/VPR/pull/42)，先提交双卡协议并在留出前锁定选路。补充真实模型执行、独立复算、制品清单和 [科研结论](validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/REPORT.md)。
- 主比较有 token 节省，未证实成功率不下降。保留简单策略对照、辅助标签下降、失败测试与完整 Linux 回归结果。

## 2026-12-18 · VPR-S3-E002-COMPARISON01

- [研究思路更新](research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md)将可迁移的推理决策作为目标，分别检验成功条件重加权、简单线性项、价值学习与共享参数更新。
- [预登记](research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/PROTOCOL.md)后完成九组 64 次配对训练。四项主比较未达标。[完整报告](validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/REPORT.md)保留所有负结果、按题风险、事后投影分析与 385 项 CPU 测试。真实大模型训练未执行。

## 2026-12-18 · VPR-S3-E002-ROBUST01

- [预登记](research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/PROTOCOL.md)在 40 个新合成题特征上比较六种查询控制，分开检验平均效率与稳定性。[报告](validation/RQ03_S3_GEOMETRY_E002_ROBUST01/REPORT.md)保留 23 次整套回退、9 个受损题次、名义下界未超过 50% 的结果及事后机制诊断。
- [证据](validation/RQ03_S3_GEOMETRY_E002_ROBUST01/README.md)包括 64 次配对训练、58,880 个局部优化问题的对偶核验、两次复算失败记录、同种子重建、365 项 CPU 回归和离线交互表。未执行真实模型更新。

## 2026-12-17 · VPR-S3-E002-CONSTRAINED01

- [冻结设计](research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/PROTOCOL.md)分离训练、费用规则校准与新合成留出题。64 次配对训练、130 个候选和 7 个对照或部署方式。平均成功率不降与费用下降的联合判据满足。
- [证据](validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01/README.md)保留 43 次回退、逐题退步、复核程序修订与新增反馈成本。独立重建选择及 128 个线性规划，14 份非计时文件同种子一致，347 项 CPU 测试通过。未执行真实模型更新。

## 2026-12-17 · VPR-S3-E002-EXPLORATION01

- 依照[先行冻结的方案](research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/PROTOCOL.md)，在常规、早期集中与全程分散三种训练安排下进行配对实验。主比较成功率提高，费用上升，未达联合标准。
- [完整归档](validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/README.md)包含六种部署组合、估值训练计数、反事实核验、逐题风险与离线交互页。32 次配对训练的 13 份非计时文件复跑一致。CPU 回归 332 项通过，保留 4 条历史警告。没有真实语言模型更新，独立科研审核待完成。

## 2026-12-16 · VPR-S3-E002-POLICY01

- [预登记](research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/PROTOCOL.md)后用 3 个训练臂、16 个配对重复学习合成环境中的取证、停步和选路。终局信号和价格两项正向，线性对比未决，双次额度下的固定深度对比为负。
- [隔离首次错误](validation/RQ03_S3_GEOMETRY_E002_POLICY01/initial/STOP.md)，利用原动作概率修正固定价格输入，保留原始输出与失败日志。[审核证据](validation/RQ03_S3_GEOMETRY_E002_POLICY01/README.md)包含 48,000 行逐格评价、独立复算、事后分解与离线交互页。修正后 CPU 回归 311 项通过，保留历史 4 条警告。未训练真实语言模型，待独立审核。

## 2026-12-16 · VPR-S3-E002-CONDITIONAL01

- 先发布[受约束推理决策的研究方向](research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/RESEARCH_DIRECTION.md)与 C1–C4 协议，后执行小型合成实验。基于 1,638,400 个模拟终局拟合概率模型，保留全部工具限制、可靠性缺口与回退。
- [完整证据](validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01/README.md)覆盖 90 个留出条件、157,440 项决策和独立复算。保留执行前一次错误的测试预期及更正日志。CPU 回归 292 项通过，保留 4 条历史警告。未启动真实模型实验，待独立科研审核。

## 2026-12-16 · VPR-S3-E002-SEPARATION01

- 从 #34 [登记分解、精确重分、已知真值和整题留出预测](research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/PROTOCOL.md)。编程与执行前勘误正反向分母，共 2,304 组、4,608 条记录。
- [数值证据和报告](validation/RQ03_S3_GEOMETRY_E002_SEPARATION01/README.md)保留不可估项、负结果与逐题差异。CPU 独立实现核对通过，273 项测试通过，保留 4 条历史警告。无新增模型计算、训练或真人校准，待独立科研审核。

## 2026-12-16 · VPR-S3-E002-GENERALIZATION01

- 从 #33 [冻结按题隔离、跨数据集与同题对照](research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01/PROTOCOL.md)，复用脱敏历史 G32，不增加模型计算或真人校准。
- [研究报告和证据](validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01/README.md)包含来源权重、整题留出结果、题对余弦、共同支持、双向迁移和事后逐题贡献。独立数值复算完成，255 项 CPU 测试通过，保留 4 条历史警告。科研审核待定。

## 2026-12-15 · VPR-S3-E002-STABILITY01

- 从 #32 固定提交[冻结四种同样本度量对照](research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01/PROTOCOL.md)。CPU 复用既有 G32，不新增模型计算或真人校准。
- [独立数值核查与报告](validation/RQ03_S3_GEOMETRY_E002_STABILITY01/REPORT.md)记录完整分母、负结果、16 维无截断时的平局更正及原始记录。238 项相关测试通过，保留开发时的手算预期错误和 4 条既有警告。科研审核待定。

## 2026-12-15 · VPR-S3-E002-SIGNAL01

- 按负责人决定，后续实验以自动验证为准，不安排真人校准。保留历史状态与独立科研审核。
- 从 #31 建立[信号分解与合成参考](research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01/THEORY.md)，用互不重叠的度量折与两批信号复核 G32。归档原口径对照、固定 12 题和 10 题目标及所有缺失记录。
- [证据与复核入口](validation/RQ03_S3_GEOMETRY_E002_SIGNAL01/README.md)。222 项 CPU 测试通过，保留 4 条警告。未启动模型计算。

## 2026-12-14 · S3 E002 跨批方向诊断

- 从 [PR #30 固定归档](https://github.com/c15726592829-cdog/VPR/commit/1f7c103f27a5d212d01488341d78878d18d06303) 复算原有结果，再冻结 [TRANSFER01](research/S3_parameter_realizability/GEOMETRY_E002_TRANSFER01/PROTOCOL.md)。
- 新增范数和方向分解、12 × 12 题对贡献、标签替换、条件置换精确矩和 512 次成对交换。独立方程复算 6,156 个格，相关测试 206 项通过，保留 4 条历史警告。
- [事后诊断报告](validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/REPORT.md)保留原划分和全部负结果。未接触受限文本或更新模型，真人校准和外部科学审核仍待完成。

## 2026-12-14 · S3 E002 同题成本和成功构成

- 在 [PR #29 基线](https://github.com/c15726592829-cdog/VPR/commit/ac4f221f01dcddfd19b1334c74a29103ededc443) 上单独冻结 [E002 分析](research/S3_parameter_realizability/GEOMETRY_E002/PROTOCOL.md)。保留 G32 原始资料与结论。
- 归档精确例证、六方向投影、逐题明细、2,000 次配对重抽和嵌套子集。独立数值实现复算 82,944 个重抽与嵌套格。相关 CPU 测试 196 项通过，4 条警告。
- [本轮报告](validation/RQ03_S3_GEOMETRY_E002/REPORT.md)保留全部跨零结果。未采样、训练或更新模型。真人双审和科学审核待完成。

## 2026-12-14 · S3 证据和复现入口

- 在 README 和项目状态中分开记录 G32、CALDIAG01、后续科研交接与真人校准，并保留早期记录。
- 新增按固定 Git 提交核查的 [S3 工具](scripts/verify_s3.py)、可独立运行的[成本来源复算](scripts/recheck_s3_costs.py)及 22 项 CPU 回归。修复新检出目录的 pytest 导入路径。
- [脱敏复核报告](validation/RQ03_S3_G32_REVIEW/README.md)保留六组事后分解、校验局限和原跨零结论。未改变冻结协议和原始证据。

## 2026-12-07 · VPR-RQ01-LEN01-R1

- 使用单次 T1024 父轨迹和确定性 T512 token 截面，完成 69 次 GPU 新生成和三条历史父轨迹复用。双截面和来源均离线复核。
- 补齐跨 G 绝对 KL 漂移、超预算及分位数。提交探索性 E001 的 1024 cap 建议及 G64/G128 预算，协议仍为 draft / NOT_RUN。

## 2026-12-07 · VPR-RQ01-LEN01

- 建立独立的 512/1024 配对入口、阶段账本、token 耦合停止条件及去文本归档。CPU 预检通过。GPU 授权后完成 6 次请求，第 3 对分叉触发停止，LEN01 为 EXECUTED_INCOMPLETE。
- 接入 E001 的 V0 主判、CAL01-V1.0 辅助判和完整 assistant 上下文，用 288 条 PRE01 存量续写复核。新增跨 G 共同题级 Bootstrap 和配对覆盖。
- 归档预算、最终候选、CPU 测试及复现材料。E001 保持 draft / NOT_RUN。

## 2026-12-07 · VPR-RQ01-CAL01

- 独立核验 PRE01 原始记录、题目隔离和四档经验前沿，归档 288 行匿名逐条统计、V1 候选敏感性、截断和 KL 漂移诊断。
- 准备 56 条盲审文件和逆入样概率加权工具。人工判定 PENDING，V1 仍为候选。
- 提出 E001 v2 的 G128 嵌套和预算设计，接入阶段请求账本，保留草案状态和原验收候选阈值。正式采样 NOT_RUN。

## 2026-12-07 · VPR-RQ01-PRE01

- 建立 PRE01 独立准备和授权入口、非根前缀完整盲审上下文、双前沿描述性汇总和请求预算账本。
- 在 model196 核验固定模型和数据，独立环境的服务器回归全部通过。在获准共享的 0 号 H20 完成 288 条 PRE01 真实续写并归档证据，正式 E001 仍为 NOT_RUN。

## 2026-12-07 · VPR-RQ01-REV01

- 分开固定倾斜独立验证与同条件 KL 的独立经验前沿，并补充计划前缀覆盖、选择分层和二项计数分析。
- 统一 H1.1–H1.3 的指标，新增盲审校准协议与内部前沿导数的数值核验。
- 记录 model196 只读检查和服务器部署预案，归档 CPU 日志、合成样例及校验清单。E001 正式结果为 NOT_RUN。

## 2026-12-07 · VPR-RQ01 和 E001 准备

- 记录正确性约束下的条件 KL 前沿、数学复核和三个待实验的猜想。
- 建立 E001 协议草案、双批采样与分析入口、CPU 数值核验、逐条 Rollout schema 和复现说明。
- 核对固定公开数据及 tokenizer。正式模型实验仍待负责人验收和协议冻结。

## 2026-12-07 · 仓库初始化

- 建立 VPR 项目说明、科研协作规范和初始状态记录。
- 建立 S0–S6 阶段结构、猜想状态规则、从 `E001` 开始的正式实验登记规范与论文审查流程。
- 原样迁移 CFVO v4.1 理论、v1.0 路线和 v4.1 数学核验脚本，记录 SHA-256。
- 建立八类 GitHub Issue 模板。正式模型实验和论文计划尚待启动。
