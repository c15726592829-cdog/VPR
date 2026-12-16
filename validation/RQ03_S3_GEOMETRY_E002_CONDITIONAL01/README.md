# VPR-S3-E002-CONDITIONAL01 · 审核入口

`e002-conditional01-001` · 2026-12-16 · 合成系统 · **EXECUTED_PENDING_REVIEW**

[结果与边界](REPORT.md) · [可交互的离线查表页](explore.html) · [理论说明](../../research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/THEORY.md) · [冻结协议](../../research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/PROTOCOL.md) · [复核命令](REPRODUCE.md) · [清单](artifact_manifest.json)

![条件路线的样本量与状态对照](overview.svg)

先在 GitHub 发布[研究方向与预登记版本](https://github.com/c15726592829-cdog/VPR/tree/6d5ae0b434d5893334126731ca4b0a962f7aefb2/research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01)，随后拟合与复算。这个系统用观察到的终局成败学习动作成功率，借助已知约束选择路线。真实模型实验、训练、反传和永久参数更新均为零。

## 数据账本

| 审核对象 | 文件与解释 |
| --- | --- |
| 源码与执行版本 | [版本和运行环境](provenance.json)、[执行状态](execution_status.json)、[资源记录](execution.log) |
| 来源反馈 | [64 个随机流摘要](draw_hashes.json)、[题 × 状态 × 动作分档成功数](source_counts.csv.gz)。同一流前缀嵌套，不累计三档样本量 |
| 学习器 | [全部动作预测](forecasts.csv.gz)按 $10^8$ 放大，包含五种拟合方法；[对真值的误差](prediction_error.csv)在原始概率单位 |
| 精确解 | [90 个留出条件](oracle.csv)列出可达状态、工具筛选后策略数、最优代表、全部等成本合格策略、最佳状态盲确定性成本及 C4 的状态盲随机混合下界。`rho` 与 `p1000` 使用千分数 |
| 真实选择 | [157,440 条决策](decisions.csv.gz)。`route` 按状态顺序编码。`forecast_sum` 是选中动作的量化预测值之和，除以可达状态数与 $10^8$ 得平均预测概率。固定策略无预测值。`success` 为真值概率，`shortfall` 为不足额，`gap` 含未达标时的有符号成本差，`switch` 仅 C4 有值 |
| 分母与区间 | [逐重复](seed_summary.csv.gz)、[全部汇总](summary.csv)、[配对区间](comparisons.csv)。`feasible_excess` 只对真实达标项计算，空白表示分母为零。`primary=1` 是冻结的主比较 |
| 预算响应 | [六个组合](budget_grid.csv)、[相邻预算切换](budget_switches.csv)。`both_switch` 同时出现理论与实际切换，`both_hit` 为切换前后均最优，与是否更换动作无关 |
| 数值与工程审核 | [独立实现结果](independent_verification.json)、[复算日志](verification.log)、[初次预检](precheck.log)、[更正预检](precheck_corrected.log)、[回归测试](pytest.log)、[CFVO](math_check.log)、[历史 S3 核对](source_checks.json) |

公共仓库仅归档代码、合成统计、图表、必要日志与校验值。保留 #35 的负面与不可估结论，不推断大模型行为。后续不安排真人校准。
