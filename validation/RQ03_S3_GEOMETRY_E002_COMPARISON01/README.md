# COMPARISON01 · 审核入口

[项目思路](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/RESEARCH_DIRECTION.md) · [预登记协议](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/PROTOCOL.md) · [配置](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/design.json) · [理论与适用边界](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/THEORY.md) · [报告](REPORT.md) · [复现](REPRODUCE.md) · [清单](artifact_manifest.json)

[PR #41](https://github.com/c15726592829-cdog/VPR/pull/41) · [执行状态](execution_status.json)为 EXECUTED_PENDING_REVIEW。[数值摘要](numerical_results.json)的四项主检验均为 NOT_MET。[总览图](overview.svg)按训练重复绘制，下载 [交互表](explore.html) 后可离线筛选对照组、价格、新规律与失败案例。合成成败为模拟器的定义，未测试真实 LLM。

## 核对顺序

1. [原始回执](receipt.json)保留执行结束时尚未验证的状态。[来源](provenance.json)记录提交链、软件与协议哈希。[复跑](replay_check.json)核验所有 15 份非计时文件及原回执非计时字段。[原始运行](execution.log)与[同种子重建](replay.log)均为同一批 64 次训练。
2. [独立程序](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/verify.py)不导入训练和生产统计代码，从种子重建反馈，显式枚举终止路径、祖先动作的得分、初始投影梯度及 576 个第一步 Adam 更新，另算 256 个校准决策、全部 368,640 行留出结果和四对主区间。严格计数以核验后的存档浮点精度为准。后续 127 步没有另写第二套优化器，使用同种子重建与最终网络输出交叉核对。[复算结果](independent_verification.json)和[日志](audit_1.log)。
3. [事后投影](../../research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/diagnose.py)另行比较同一来源格上的理想测度与不共享任何参数的逐历史动作表。已知模拟规律仅用于诊断和留出评价。原始执行文件不依赖该程序。[明细](projection.csv)含 7,680 行，[汇总](posthoc.json)标记为 POST_HOC_DIAGNOSTIC_ONLY。

## 数据字典

所有成本以模拟费用表示，fee_units 与 cost_units 以千分之一模拟费为单位。差值按配对编号第一个方法减第二个方法计算，ds 为成功概率差，dc 为费用差，rel_saving 为费用均值相对降幅。重复编号为 0 到 63，方法顺序为 ABCDEFGHI。压缩表使用 UTF-8。NPZ 均可用 numpy.load(path, allow_pickle=False) 读取。

| 文件 | 复算所需信息 |
| --- | --- |
| [warm.csv.gz](warm.csv.gz) | 8,192 个共用起点更新批次，含安排查询、自主查询、成功与费用 |
| [feedback.npz](feedback.npz) | counts 轴为重复、拟合或校准、60 格、首线索 −1/0/+1、次线索 −1/+1、左右结果码。码为左成功加两倍右成功。仅一查时第二个线索轴折叠到索引 0 |
| [locks.csv](locks.csv) | 64 组初始化、随机流、起点、第一步和最终网络指纹 |
| [synthetic_actors.npz](synthetic_actors.npz) | 仅用于复算的 6→32→3 合成控制器数值。各层依次为输入权重、隐藏偏置、输出权重、输出偏置。snapshot0 至 3 为起点，4 至 7 为第一步，final0 至 3 为末步。前两轴为重复和组别，起点只有一组 |
| [training.csv.gz](training.csv.gz) | 73,728 行。每格重加权和梯度统计为更新前，success 和 cost 为该步更新后的训练均值。每组都计算同样候选量，仅按分组应用 |
| [gates.csv](gates.csv) | 256 个次要校准决策。主检验不应用回退 |
| [main.npz](main.npz)、[price.npz](price.npz)、[weak.npz](weak.npz) | cells 是题特征、千分价格单位、额度。outcomes 的轴为重复、方法、格、量。末轴为成功、费用、查询数、成功指示乘费用、一查到达率、二查到达率 |
| [summary.csv](summary.csv)、[contrasts.csv](contrasts.csv) | 27 行组均值和 33 行配对比较。仅 main 的 CA、GF、CH、GI 是主比较 |
| [paired.csv](paired.csv)、[item_risk.csv.gz](item_risk.csv.gz)、[strata.csv](strata.csv) | 2,112 行整次配对、84,480 行逐题差值和 154 行分层结果。Harm 先逐次算负差比例，pooled_harms 先跨重复平均再计题数 |

## 预算与记录

- 单数值线程 CPU。首次运行 CPU 62.36 秒、墙钟 63.12 秒，同种子复跑 CPU 65.73 秒、墙钟 66.58 秒。一次完整运行的预热共 5,898,240 条模拟轨迹，使用 169,796,700 个千分费用单位。每组随后完成 8,192 次全批更新。各组在同一向量化程序中计算，不单独估计方法耗时。
- 配对反馈包括 7,864,320 个共同世界，在每个合法深度评价左右两动作，共 39,321,600 个相关标签。原始回执的 simulator_queries=15,728,640 按每个停止深度单独计算从头查询、两种终止共用历史。若复用同一世界的所有已购前缀则为 11,796,480，若每种终止完全分开则为 31,457,280。这三种模拟记账口径不能相加。训练代码一次性生成共同随机数，没有调用真实模型。
- [预检](preflight.log) 88 项通过。[关联回归](postcheck.log) 93 项通过，包含在 [32 个 CPU 模块](pytest.log) 的 385 项中。原 test_frontier 的 SciPy 求解器出现 4 条边界裁剪警告。[数学核验](math_check.log)和[历史 S3 完整性](integrity.log)通过。仅清除日志中的本机绝对目录，保留历史结果和警告。没有使用受限样本、服务器资产或真人标签。
