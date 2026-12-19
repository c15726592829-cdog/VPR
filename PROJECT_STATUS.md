# VPR 项目状态

## 2026-12-19 UTC · S3 复验进度

[E003-REPRODUCIBILITY](validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY/README.md) · `e003-reproducibility-001` · AB_SEALED。已先发布[论文工作稿](papers/VPR_trajectory_transfer/VPR.pdf)和[研究思路](research/S3_parameter_realizability/PUBLICATION_REVIEW.md)。在两模型、512 题上完成首轮 8,192 条，封存 1,024 份预测并在 GitHub 回读核验。CD 等待同一组设备的共享显存。主结果 PENDING，单面板不作结论。

## 2026-12-18 · S3 当前结论

[LLMVAR01 真实模型双卡实验](validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/REPORT.md) · `llmvar01-001` · EXECUTED_PENDING_REVIEW。冻结 Qwen2.5-1.5B-Instruct 完成 4,096 条回答，128 题拟合，384 题留出。KL 选路的全路径 token 减少 4.56%，V0 成功率差 +0.66 个百分点（95% 区间 −2.06 到 +3.39），V1 差 −0.67。主判定 INSUFFICIENT_EVIDENCE。尚未证明成功率不降或指数形式有额外收益。未训练模型。[可复核证据](validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/README.md)

[COMPARISON01 已执行](validation/RQ03_S3_GEOMETRY_E002_COMPARISON01/REPORT.md) · `e002-comparison01-001` · EXECUTED_PENDING_REVIEW。按[更新的研究思路](research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md)，比较 9 组、64 次配对合成训练。成功条件指数倾斜相对原自主与元推理组分别节费 63.18% 和 59.05%，成功率分别下降 0.992 和 0.961 个百分点。四个预登记比较均为 NOT_MET。保留理想测度与可执行动作策略的差距及事后解释。未开展真实模型训练或真人校准。

## 2026-12-18 · S3 前轮结果

[ROBUST01 已执行](validation/RQ03_S3_GEOMETRY_E002_ROBUST01/REPORT.md) · `e002-robust01-001` · EXECUTED_PENDING_REVIEW。[训练前登记](research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/PROTOCOL.md)的 H1 平均效率获得支持。相对原网络，平均查询费下降 2.2371%，成功率提高 0.014315 个百分点。同批配对的 SAFE 与 ROBUST 分别有 47 和 23 次回退，受损题次为 219 和 9（各 2,560）。ROBUST 达标 41/64，单侧 99% 下界等于 50%，未满足严格多数。H2 及总体判定为 INSUFFICIENT_EVIDENCE。仅限合成实验，待独立科研审核。

## 2026-12-17 · S3 历史结论

[CONSTRAINED01 已执行](validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01/REPORT.md) · `e002-constrained01-001` · EXECUTED_PENDING_REVIEW。[预登记的合成主比较](research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/PROTOCOL.md)达到联合均值判据（SUPPORTED）。费用下降 3.0751%，平均成功率提高 0.0315 个百分点。64 次训练中 43 次回退，9 次实际同时达标。20 道留出题中 12 道成功率下降。新价格下成功率未决。结论仅限固定合成环境，未证明逐题保护或真实模型收益，待独立科研审核。

[EXPLORATION01 已执行](validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01/REPORT.md) · `e002-exploration01-001` · EXECUTED_PENDING_REVIEW。[预登记](research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/PROTOCOL.md)的唯一主比较未达标（NOT_MET）。早期集中探索组中，价值函数控制停步相对自主策略的成功率提高 0.8075 个百分点，平均探查费用增加 59.70%。同一模型不同停步方式的选择与费用均已归档。保留 22/60 个条件下的成功率下降。仅限小型合成机制，待独立科研审核。

[POLICY01 已执行](validation/RQ03_S3_GEOMETRY_E002_POLICY01/REPORT.md) · `e002-policy01-001` · EXECUTED_PENDING_REVIEW。[协议](https://github.com/c15726592829-cdog/VPR/tree/aab49fc0d2b849fa36ab158673d73886fd7ba1a2/research/S3_parameter_realizability/GEOMETRY_E002_POLICY01)先于训练推送。小型合成策略在留出题上对终局信号和实际价格有正向响应。相对线性基准未决，双次额度下落后于真值最优固定深度。平均净回报 0.706246，16 次训练中有 8 次几乎不取证。[首次固定价格错误](validation/RQ03_S3_GEOMETRY_E002_POLICY01/initial/STOP.md)已隔离，用原概率离线修正并独立复算。未运行真实 LLM 或更改历史研究结论。

[CONDITIONAL01 已执行](validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01/REPORT.md) · `e002-conditional01-001` · EXECUTED_PENDING_REVIEW。先[上传冻结协议](https://github.com/c15726592829-cdog/VPR/tree/6d5ae0b434d5893334126731ca4b0a962f7aefb2/research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01)，再运行合成决策实验。m=256 的四项预登记对比均为正。C4 观察中间状态后有 597/640 项命中可行最优，13 项未达标。学习器估计成功概率，约束规划由程序给定。未验证真实 LLM 的迁移、更新或训练收益。

研究负责人决定从 SIGNAL01 起不再安排真人正确性校准，也不将校准列为后续实验前置条件。按固定 V0 的自动通过率和 CAL01-V1.0 敏感性分别报告。此前 56 条与 65 条记录保留历史状态，未补写裁决。科研方法、代码及统计证据仍需独立审核。

| 对象 | 执行与审核 | 科学范围 |
| --- | --- | --- |
| [G32 正式归档](https://github.com/c15726592829-cdog/VPR/tree/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0/validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final) | Q/A/B/C/D/S 已执行，独立审核 CONDITIONAL_PASS | 四项主要比较均跨零，H3.1–H3.3 维持 INCONCLUSIVE |
| [CALDIAG01 归档快照](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/execution_status.json) | CPU 已执行，归档时自身审核为 PENDING，后续科研交接报告 CONDITIONAL_PASS | 事后探索。真人双审 0/65，原判 0/130，仲裁需求未知 |
| [跨版本校验和成本复核](validation/RQ03_S3_G32_REVIEW/README.md) | 复查两个固定提交和六组已有方向，新增代码待独立审核 | 同题成本改进和成功构成贡献反号。没有新模型实验或真人标签 |
| [E002 同题压缩与成功构成](validation/RQ03_S3_GEOMETRY_E002/README.md) | `geometry-e002-001` · EXECUTED_PENDING_REVIEW，CPU 复用 G32，独立数值实现复算通过 | 事后探索。H3.4 给出耦合存在性例证，H3.5、H3.6 四项名义区间均跨零。真人双审仍为 0/65 |
| [E002 跨批诊断](validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/README.md) | `geometry-e002-transfer01-001` · EXECUTED_PENDING_REVIEW，复算 6,156 格 | V0 D3 原划分 −0.424。512 次同题同设备交换后 310 正、202 负。原划分中的题间负贡献随划分变化，不能据此确认总体负迁移 |
| [SIGNAL01 信号与噪声](validation/RQ03_S3_GEOMETRY_E002_SIGNAL01/README.md) | `e002-signal01-001` · EXECUTED_PENDING_REVIEW，100 个合成格与 19,746 个历史数据格，未安排真人校准 | 12 题主目标不可估。固定 10 题的次要读数受标签与划分影响。64 维 B 的局部 KL 二次量对度量估计样本敏感 |
| [STABILITY01 度量稳定性](validation/RQ03_S3_GEOMETRY_E002_STABILITY01/README.md) | `e002-stability01-001` · EXECUTED_PENDING_REVIEW，复核 25,152 格及 253 个代数相等配对 | 12 题目标仍不可估。固定 10 题、V0、64 维下，三种方法均在四折降低尺度偏差，联合满足同题收益和风险条件各为 0、1、0 折 |
| [GENERALIZATION01 跨题信号](validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01/README.md) | `e002-generalization01-001` · EXECUTED_PENDING_REVIEW，复核 1,728 个整题划分、10,368 条方向记录及 6,912 个题对 | FULL12 条件成本仍不可估。TEN 的主口径联合条件达到 1/4 折。REPEAT 的一项双向正向观察对口径、尺度和个别题敏感 |
| [SEPARATION01 信号分离](validation/RQ03_S3_GEOMETRY_E002_SEPARATION01/README.md) | `e002-separation01-001` · EXECUTED_PENDING_REVIEW。24,576 次小型模拟、216 条分解、4,608 条正反向预测已独立数值复算 | 12 题条件目标仍不可估。10 题的 108 项单批噪声估计均超过同题跨批内积绝对值。低维同题方向有降本迹象，留题共享与未缩放预测未见稳定收益 |

优先审核有限题集均值与留题迁移的区别、两批独立性、单题噪声集中及原幅度预测误差。继续区分条件成本、全路径成本和失败风险，保留 S2 实用性门槛未达、PRE01 回放失败、PRE02 批形状失败和 EXEC02 有限差分单档超限。真实 G64/G128、模型更新与训练没有在本轮启动。

## 历史交接与执行快照

下列条目按各自记录时点保留。“待审批”“未执行”等状态只适用于对应快照。

2026-12-14，G32 独立审核为 CONDITIONAL_PASS。CALDIAG01 已完成事后 CPU 诊断并等待独立复查，真人校准 HUMAN_PENDING（双审 0/65）。三组各 2,000 次 Bootstrap 与归档一致，原四项主要区间均跨零。98.75% 是单项名义水平，族目标为 95%。135 项分歧均在终答提取阶段出现，自动标签优劣待真人判断。未扩样、未执行新模型计算。[科研决策](validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/SCIENTIFIC_DECISION_REPORT.md) · [证据索引](validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/PROTOCOL.md)

GEOMETRY-E001-EXEC01 运行 geometry-e001-g32-001 已到达 EXECUTED_PENDING_REVIEW。封账采样 768/768 条，已生成 277653 个认证 token，独立回放 768/768 条，生产 Score 768/768 条。人工校准保持 PENDING。[实际执行归档](validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/EXECUTION_REPORT.md)

2026-12-11，GEOMETRY-E001-EXEC01 已获负责人六项条件执行授权。运行 geometry-e001-g32-001 的两张 H20 已通过 Q，独立复算已归档。已冻结 G32 的 768 条路径、资源计划及公开种子承诺，此提交为生成前快照。人工校准仍为 PENDING。[正式运行证据](validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/README.md)

更新于 2026-12-10。当前工作为 S3 的 [VPR-RQ03-T001](research/S3_parameter_realizability/T001/README.md)，候选算法仍为 CFVO。REV01 独立二审为 CONDITIONAL PASS，PRE01 的 ChatGPT 独立工程审核为 ENGINEERING PASS，CAL01 探索性主验证器获 CONDITIONAL APPROVAL。E001 探索性结果在 RQ02-T001 交接中被记录为独立审核 PASS。RQ02-T001 已获独立审核 PASS，精确枚举已归档。T002 独立科研审核 PASS，实际优化效用有限。T003 独立审核 PASS。S2 理论专项完成，实用估计器未验收，T004 未授权。S3-T001 已完成独立数学与数值复核，实验完整性为 PARTIAL。S3-PRE01 经批准执行共享 H20 回放，状态为 STOPPED_REPLAY_GATE_FAILED，score 为 NOT_RUN。S0 共用基础其余验收继续跟踪。

本次 [历史审计及独立科学交接](RESEARCH_HANDOVER_AUDIT01.md) 确认 RQ03-T001 有限样本跨维度与共享前缀验证两项缺口，CPU 补做待批准。全部已执行的合成格可独立复算。PRE01 与 E001 人工裁决保持 PENDING。

RQ03-T001-SUPPLEMENT01 已完成获批的 M1/M2 CPU 补做，原有限样本覆盖缺口已填补，独立复算和 143 项 Linux CPU 回归通过。S3-PRE01 依候选协议 v2 完成 8 条哨兵回放，三项一致性门槛均失败，已按协议停止，等待独立审核。[回放执行报告](validation/RQ03_S3_PRE01/EXECUTION_REPORT.md)历史 BPO v2 仍为 PARTIAL，人工裁决状态为 PENDING。[补做任务交接](RESEARCH_HANDOVER_SUPPLEMENT01.md)

S3-PRE01-DIAG01 已独立复核原失败，并完成获批的 D0–D3 四格共享 H20 诊断、逐层定位和重复性检查，根因为 ROOT_CAUSE_PARTIALLY_IDENTIFIED。原回放仍为 FAIL，score 为 NOT_RUN，等待科研复核。[诊断执行报告](validation/RQ03_S3_PRE01_DIAG01/EXECUTION_REPORT.md)

S3-PRE02 已独立复算 DIAG01 并核对 M1/M2 归档，完成 FP32 参考测度、Score 与新采样候选设计。DIAG01 根因为 ROOT_CAUSE_PARTIALLY_IDENTIFIED，D0 仅定性复现。PRE02 真实前向、梯度、扰动和采样等待各自审批，几何估计为 NOT_RUN。[PRE02 协议](research/S3_parameter_realizability/PRE02/PROTOCOL.md) · [独立审核](validation/RQ03_S3_PRE01_DIAG01/REVIEW01.md)

S3-PRE02-EXEC01 已在共享 H20 完成两轮三路回放和 576 项形状干预。三路与同卡重复性通过，四项 batch 形状 TV 超限，状态为 STOPPED_REFERENCE_KERNEL_GATE_FAILED。Score 和 Fisher 均为 NOT_RUN。[执行证据](validation/RQ03_S3_PRE02_EXEC01/EXECUTION_REPORT.md)

S3-PRE02-EXEC02 已独立复核并保留 EXEC01 的 batch 失败，限定单路径 canonical 参考和 16 个 Score 主项均通过，144 对有限差分全部执行。当前状态为 CANONICAL_SCORE_VALIDATION_COMPLETE_PENDING_REVIEW。人工采样器已通过合成验证，真实新采样和 Fisher 仍为 NOT_RUN。[执行报告](validation/RQ03_S3_PRE02_EXEC02/EXECUTION_REPORT.md)

2026-12-11，EXEC02-REVIEW01 的 R1 归档复算缺口已关闭，整体仍为 CONDITIONAL_PASS。EXEC01 batch FAIL 与 EXEC02 的 56 项有限差分单档超限继续保留。PILOT01 已完成 CPU 原值停止闸门、真实词表证书设计及分段资源准备。真实前向、生成、回放、64 方向 Score 和正式 Fisher 仍未执行。[PILOT01 准备报告](validation/RQ03_S3_REF_SAMPLER_PILOT01/READINESS_REPORT.md)

2026-12-11，PILOT01-EXEC01 完成共享 H20 的 C1–C4，18 个词表位置认证通过，四条工程路径共 854 个 token 全量回放一致，854 次生产反传的原值门槛与 16 项 D8/D48 JVP 均通过。状态为 PILOT_EXECUTED_PENDING_REVIEW。自动验证标签、人工裁决待执行，正式 H3、Fisher、训练及更新保持 NOT_RUN。[PILOT01 执行报告](validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01/EXECUTION_REPORT.md)

2026-12-11，PILOT01-EXEC01 已获四路径范围内的独立工程 PASS。GEOMETRY-E001 完成数学、统计、标签与 G32/G64/G128 预登记，CPU 逐值通过 38 份受限词表和接续故障测试。多卡资格和正式 G32 六项执行权限待批，当前正式路径 0/768。历史负面证据和人工 PENDING 保留。[独立审核](validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01/REVIEW01.md) · [正式预登记](validation/RQ03_S3_GEOMETRY_E001/EXECUTION_REPORT.md)

2026-12-11，GEOMETRY-E001-EXEC01 已完成 CPU 统计及证据门槛补件。四项主检验沿用，增加 A 侧 KL 匹配、非正则诊断、设备分层和实际 64 方向身份闸门。双 H20 资格与 G32 正式阶段授权待批，正式样本 0/768。[本轮状态](validation/RQ03_S3_GEOMETRY_E001_EXEC01/EXECUTION_REPORT.md)

## 数学理论与复核

项目已完成基础数学建模及理想路径空间中的主要数学推导。现有理论文件记录了离散推理路径、正确性约束的路径变分问题、解析解、正确性保持与成本单调下降、变分动力学及其量子虚时间对应、McLachlan 投影、Fisher 信息几何，以及前缀树与 Doob 变换。

针对 RQ01，有限支持下的条件 KL 对偶、指数倾斜、局部渐近式、边界和完整路径 KL 已独立复核，详见 [THEORY_REVIEW.md](research/S1_path_frontier/THEORY_REVIEW.md)。原理论的其他结论和实际参数策略的可实现性仍各自需要相应证据。

## 科学猜想

[RQ01-H1.1–H1.3](research/S1_path_frontier/HYPOTHESES.md) 已预登记。E001 已取得探索性结果，确认性研究仍待设计。PRE01 真实路径用于工程检查与 CAL01 测量诊断。

## 工程、实验与论文

- 已建立 S0–S6 阶段目录、实验管理规范、论文审查规则和八类 Issue 模板。
- VPR-E001 已完成一次正式探索性运行。研究定义见 [协议草案](research/S1_path_frontier/PROTOCOL.md)、[验收标准](research/S1_path_frontier/ACCEPTANCE.md) 和 [结果 schema](results/E001/schema.json)。
- 基线 32 项、REV01 修订后 49 项 CPU 测试通过，原 CFVO 数学检查复跑通过。完整合成流程验证了 432 条 Rollout，缺失压力场景另核对计划分母。研究分支归档完整日志、残差与代码 SHA。[REV01 证据](validation/RQ01_REV01/README.md)
- E001 人工校准为 PENDING。REV01 期间服务器直连 Hugging Face 超时，PRE01 随后完成了固定快照制品准备。E001 已使用经核验的固定资产执行。[部署准备](research/S1_path_frontier/SERVER_READINESS.md)
- PRE01 在经批准共享的 model196 0 号 H20 上完成 6 题、18 前缀、288 条真实续写，候选质量门槛诊断覆盖有限。服务器 59 项测试通过，ChatGPT 工程审核已通过。[PRE01 报告](research/S1_path_frontier/PRE01_REPORT.md)
- CAL01 在 CPU 上逐文件验证 716 件 PRE01 原始制品并独立复算四档 KL。56 条盲审样本继续保留，人工校准为 PENDING。[CAL01 历史证据](https://github.com/c15726592829-cdog/VPR/tree/24ffa2708f45472efcecd90df25e06803077f0e5/validation/RQ01_CAL01)
- CAL01 的 E001 探索性验证器选择获 CONDITIONAL APPROVAL。V0 为主验证器，CAL01-V1.0 用于辅助敏感性分析，人员校准仍待完成。[审批决定](validation/RQ01_CAL01/APPROVAL_DECISION.md) · [E001 候选协议](research/S1_path_frontier/E001_PROTOCOL_CANDIDATE_v2.md)
- LEN01 获授权在一张 H20 执行，完成 3/72 对、6/144 请求。同 seed 第 3 对在 token 186 分叉，按预登记条件停止，状态为 EXECUTED_INCOMPLETE。CPU 复核 288 条 PRE01 及 6 条 LEN01 续写的两版标签，新增共享题级 Bootstrap 的跨 G 配对分析。G128 为 E001 优先候选，G64 为资源备选，正式长度未定。[LEN01 证据](validation/RQ01_LEN01/README.md) · [E001 最终候选](experiments/LEN01/e001_final_candidate.yaml)
- LEN01-R1 在一张 H20 完成 69 次新 T1024 生成，按全部一致原则复用三条历史 T1024，共完成 72 个父轨迹和 144 个确定性截面。T512/T1024 触顶为 14/72、0/72，两版验证器均观察到八条 MATH 终答恢复，平均增加 31.17 token。建议 E001 探索性 pilot 采用统一 1024 cap，待负责人批准。跨 G 已补齐绝对 KL 漂移和超预算统计。原 LEN01 分叉原因仍未解决。[R1 证据](validation/RQ01_LEN01_R1/REPORT.md)
- E001 正式探索性运行 e001-g128-001 已按 G128、1024 token 冻结协议完成 23,040 次续写和 120 次参考生成。两版自动验证结果及统计制品已归档。RQ02-T001 交接记录了 E001 探索性审核 PASS，人工校准仍为 PENDING。[冻结协议](validation/RQ01_E001/APPROVED_PROTOCOL.md) · [执行与科学报告](validation/RQ01_E001/README.md)
- RQ02-T001 完成影响函数、内点根及独立 A/B 漂移推导；CPU 验证 154 个合成配置，并从 23,040 条既有审计记录复算 E001。新增 H1.2 探索性分析和 192 条 E001 盲审候选。两批人工标注仍为 PENDING。[RQ02 证据](validation/RQ02_T001/README.md) · [REVIEW01](validation/RQ02_T001/REVIEW01.md)
- RQ02-T002 完成已知支持安全界、DKW 置信集证明、稀有尾部收益下界、124 个合成单元和 E001 CPU 对照。已在授权环境生成 192 条私有盲审材料，真实人工标注继续 PENDING。[T002 证据](validation/RQ02_T002/README.md) · [REVIEW01](validation/RQ02_T002/REVIEW01.md)
- RQ02-T003 完成精确 DKW 对偶、有向数值证书、顺序统计量置信带对照和 S2 总结。实验未达到预登记收益门槛，人工校准继续 PENDING。[T003 证据](validation/RQ02_T003/README.md) · [S2 收尾](validation/RQ02_T003/S2_FINAL_SUMMARY.md) · [REVIEW01](validation/RQ02_T003/REVIEW01.md)
- RQ03-T001 归档 score 空间几何分解、三个反例、3,200 对独立 A/B 和 E001 既有 token 元数据检查。真正的模型 score 回放与 H3.1–H3.3 实证仍待审批验证。[S3-T001 证据](validation/RQ03_T001/README.md)
- 历史 EL-GRPO 实验作为历史资料，不计入 VPR 的正式实验和阶段验收。
- 当前无正式论文计划。

## 原始资料迁移

三份原件已从本机下载目录复制，文件名、版本和 SHA-256 均保留。若需录入新版本，应保留版本来源及审查记录。

| 资料 | 迁移位置 | SHA-256 |
| --- | --- | --- |
| 理论 v4.1 | [PROJECT_THEORY_v4.1_CFVO.md](theory/foundations/PROJECT_THEORY_v4.1_CFVO.md) | `c85e0d7c99bb6af2bcab197ff565193e53040c483ccb193b1476b7b7ed5bb99c` |
| 路线 v1.0 | [CFVO_RESEARCH_ROADMAP_v1.0.md](roadmap/CFVO_RESEARCH_ROADMAP_v1.0.md) | `a48056ae160b7e541f9adfeae9d2c4eeedda30066823b48b97cfa6a1471eb0a9` |
| 数学核验脚本 v4.1 | [CFVO_v4.1_math_check.py](validation/CFVO_v4.1_math_check.py) | `1aedee8cc20628fddebbe54c609fd588e3c3459ab1f108b6d6f6c8654e5e202b` |

## 研究待办

| 任务 | 工作 | 初始状态 |
| --- | --- | --- |
| S0-T01 | 迁移并复核现有数学理论 | 已迁移并完成 RQ01 相关独立复核，其他理论及阶段验收待办 |
| S0-T02 | 迁移研究路线文件 | 已迁移，待核对原有编号与 VPR 阶段对应关系 |
| S0-T03 | 建立正式实验管理规范 | 规范已建立，待结合 S0 协议审阅 |
| S1-T01 | 复核正确性保持的理论压缩前沿 | REV01 补充边际收益与曲率，待独立二审 |
| S1-T02 | 开展相关工作与原创性审查 | 已完成首轮定向核查，原创性边界待评审 |
| S1-T03 | 制定并冻结 E001 实验协议 | 已冻结并完成首次执行，探索性审核 PASS |
| RQ02-T001 | 有限样本变分估计理论与 E001 再分析 | 独立审核 PASS，人工校准 PENDING |
| RQ02-T002 | 有限样本风险控制与收益代价 | 独立审核 PASS，实际优化效用有限 |
| RQ02-T003 | 精确置信集优化与 S2 收尾 | 独立审核 PASS，预登记效用门槛未达到 |
| RQ03-T001 | 参数空间变分可实现性 | 数学与既有格复算通过，完整性 PARTIAL |

研究顺序和阶段依赖见 [VPR 研究路线](roadmap/README.md)。
