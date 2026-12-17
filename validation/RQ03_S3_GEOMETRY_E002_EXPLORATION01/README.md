# EXPLORATION01 · 证据索引

**EXECUTED_PENDING_REVIEW** · **NOT_MET** · `e002-exploration01-001` · [PR #38](https://github.com/c15726592829-cdog/VPR/pull/38)

[科学报告](REPORT.md) · [冻结方案](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/PROTOCOL.md) · [推导](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/THEORY.md) · [复算与提交链](REPRODUCE.md) · [文件清单](artifact_manifest.json)

主比较中，价值控制停步提高了合成题成功率，平均探查费用增加 59.7%，未满足降本条件。完整输出保留未达标、成功率下降和低频历史。数值核验与独立科学审核分开记录。

![主分析与次要对照](overview.svg)

## 如何查看

[交互式逐题观察页](explore.html)可下载后在浏览器离线打开。可切换 3 种训练安排、10 个题目特征、5 档单价、2 个额度和 32 次训练重复或其均值。分支中的预测值与核验值对齐同一后续规则。显示保留有限小数，以表格精度为准。

## 数据字典

编号 `i` 除以 10 为特征，`l` 除以 1000 为单价，`b` 为探查上限。`arm` 是探索安排，`rep` 是从 0 开始的配对重复。`mode` 为停步规则。`seen` 和 `unseen` 只区分价格，题目特征全部留出。

| 表 | 行数 | 说明 |
| --- | ---: | --- |
| [逐次训练](training.csv.gz) | 49,152 | 每轮 720 条。`forced`、`voluntary` 为安排与自主首查。`second_after_forced` 为安排首查之后的再查次数。费用单位为千分之一 |
| [模型与随机流回执](receipts.csv) | 96 | 初始化、外生流、阶段权重和价值模型摘要，不上传权重 |
| [估值训练计数](interventions.csv.gz) | 14,400 | 每个干预组的分母、胜数、额外探查数及回归目标，能重建全部核回归 |
| [冻结策略历史概率](policies.csv.gz) | 67,200 | `t` 为已查次数，`h` 和 `z_seen` 为可见线索。`ask` 为自主探查概率，`stop_left` 为停下后选左的条件概率 |
| [部署表现](deployments.csv.gz) | 19,200 | 每个重复、题格、训练安排及决策方式的完整期望。`second` 是查两次的联合概率。`flat_net` 和 `timing` 为等费用对照净回报与相对增益 |
| [决策与价值校验](decisions.csv.gz) | 24,000 | `gain` 以 VALUE 为后续，`auto_gain` 以 AUTO 为后续。`weight` 是固定历史权重，`reach_auto`、`reach_value` 是实际到达概率 |
| [逐格配对变化](effects.csv.gz) | 9,600 | VALUE 减 AUTO 的成功率、费用、次数、净回报和两步贡献 |
| [配对训练汇总](replicates.csv) | 384 | 直接重抽的单位。`positive_ask` 记录强制首查有正收益的格数 |
| [六种组合汇总](summary.csv) | 12 | 两个价格集合下的等权均值。`rare_repeats` 是首次探查率低于 0.1% 的重复数 |
| [全部对比](contrasts.csv) | 14 | 只有 `primary=1` 一行用于主判读。`joint` 为同时满足两个均值条件的训练重复数 |
| [价值误差](calibration.csv) | 36 | 首步及第二步，分别按固定历史与两种实际到达频率加权。零到达时留空。此处校验的是净收益预测 |
| [逐题风险](risk.csv) | 360 | `item` 按题汇总，l、b 记 0 表示合并全部条件。`cell` 按题、价格及额度单列。`drop` 指平均成功率降低 |
| [额外费用归因](attribution.csv) | 48 | 事后分解，按时点、实际增益与预测增益符号交叉。各项为有符号贡献，分母为同组题格与重复的总数 |

## 执行记录

- [执行状态](execution_status.json)汇总最终工程状态。[初始回执](execution_receipt.json)记录数值核验前的时点，[独立复算](independent_verification.json)随后完成。[环境与设计哈希](provenance.json)含全部冻结配置。
- [训练日志](execution.log)、[同种子复跑](replay.log)、[逐文件核对](replay_check.json)、[独立复核日志](independent_verification.log)、[构表计时](timing.csv)、[资源与事后分解核对](accounting.json)。
- [训练前检查](precheck.log)、[追加审核测试](postcheck.log)、[CPU 回归](pytest.log)、[CFVO 数学程序](math_check.log)、[历史 S3 身份核验](source_checks.json)。历史人工盲审状态为此前快照，本轮未安排人工校准。
