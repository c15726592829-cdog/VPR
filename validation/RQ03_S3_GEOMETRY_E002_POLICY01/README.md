# VPR-S3-E002-POLICY01 · 研究证据

**EXECUTED_PENDING_REVIEW** · `e002-policy01-001` · 合成策略学习 · [PR #37](https://github.com/c15726592829-cdog/VPR/pull/37)

[科学报告](REPORT.md) · [协议](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/PROTOCOL.md) · [数学解释](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/THEORY.md) · [复算命令和提交链](REPRODUCE.md) · [全量清单](artifact_manifest.json)

**以本目录顶层经复算的表为准。** [initial](initial/STOP.md) 为隔离的首次输出，固定价格对照误用 0.065。顶层结果用原动作概率按预登记的 0.060 重建该对照。[更正范围](correction.json)中的 `CORRECTED_PENDING_CHECK` 记录复算前时点，随后[独立核验](independent_verification.json)通过。科学审核仍待完成。

## 先看结论，再看每次训练

- [概览图](overview.svg)显示训练间差异和仅改善第一步的理论上限。下载[离线交互页](explore.html)并在浏览器打开，可选择训练轮次、题目特征、价格与探查上限。页面内含 300 个组合的展示数据，无外部依赖。精确值以对应的 CSV 为准。
- [四项主检验及次要对比](contrasts.csv)中筛选 `primary=1`。[各条件均值](summary.csv)和[各次训练汇总](seed_summary.csv.gz)可用于重算。`seen` 与 `unseen` 只区分是否见过价格，所有评估题特征均未出现在训练中。`sample` 为按部署概率对整棵树求期望，`greedy` 为逐步选最大概率。
- [逐格评价](evaluations.csv.gz)含 48,000 行。键为策略、重复、轮次、部署方式、特征编号、价格单位及上限。`first` 与 `second` 是实际路径发生第一次与第二次购买的概率。`empty` 和 `informative` 是给定首线索为空或非空时的再查倾向，未按实际到达率加权。`shortfall` 用成功率计算，`regret` 用净回报计算。
- [历史动作概率](policies.csv.gz)含三个训练臂的 100,800 行，可重建全部干预。[100 个题格真值](oracle.csv)仅供离线评价。[每轮训练统计](training.csv.gz)共 24,576 行。[训练回执](receipts.csv)记录外生流与三个阶段的参数摘要，未发布权重。
- [事后损失分解](loss_accounting.csv)覆盖 FULL 的 4,800 个随机策略组合。[分组汇总](loss_summary.json)和[只控制第一步的上界](root_only.json)分开记录，未参与预登记对比。

## 程序和审计入口

| 内容 | 证据 |
| --- | --- |
| 身份与资源 | [状态](execution_status.json) · [配置与环境](provenance.json) · [原始运行日志](initial/execution.log) |
| 训练与评价 | [执行程序](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/run.py) · [训练](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/train.py) · [策略梯度](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/actor.py) · [修正后评价](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/evaluate.py) |
| 同种子复跑 | [日志](initial/replay.log) · [字节核对](initial/replay_check.json) · 此复跑也复现了初版错误 |
| 失败及修正 | [阻断原因与失败日志](initial/STOP.md) · [重算代码](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/correct.py) · [修正日志](correction.log) |
| 独立复算 | [第二套评价代码](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/verify.py) · [运行日志](independent_check.log) · [归档校验](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/check_archive.py) |
| 事后分析 | [分解程序](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/diagnose.py) · [展示程序](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/views.py) |
| CPU 回归 | [测试代码](../../tests/test_e002_policy.py) · [原预检](precheck.log) · [原回归](pytest.log) · [修正后预检](precheck_fixed.log) · [修正后回归](pytest_fixed.log) |
| 历史数学与来源 | [初次 CFVO](math_check.log) · [最终 CFVO](math_final.log) · [初次 S3](source_checks.json) · [最终 S3](source_final.json) |

仅包含合成环境代码、脱敏研究证据与复核说明。未改写历史实验结果。
