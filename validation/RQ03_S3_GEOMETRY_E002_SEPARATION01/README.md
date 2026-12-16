# VPR-S3-E002-SEPARATION01

**已执行，待独立科研审核。** 2026-12-16 · `e002-separation01-001` · [结果与边界](REPORT.md) · [冻结设计](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/PROTOCOL.md) · [推导](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/THEORY.md) · [复算命令](REPRODUCE.md)

![分批敏感性和局部降本方向](overview.svg)

固定 10 题下，所有 108 个分解读数的估计单批噪声能量均大于同题跨批内积的绝对值。16、32 维同题方向常有降本迹象。严格留出整题后仍缺少稳定共享方向。全 12 题主目标不可估。历史数据事后探索，不改变任何历史结论。无新模型计算、训练、参数更新或真人校准。

## 复查顺序

1. [运行状态](execution_status.json)、[配置与输入指纹](provenance.json)、[原 G32 证据检查](source_checks.json)、[独立数值复算](independent_verification.json)和[全增量清单](artifact_manifest.json)。
2. [小样本枚举](enumeration.json)、[真值与模拟摘要](simulation.csv)、[24,576 次模拟](trials.csv.gz)。`negative` 是严格小于零的次数，可能包括接近机器精度的负数。
3. [成功数与支持](support.csv)、[216 个分解读数](components.csv)、[逐题贡献](by_question.csv)、[10,800 个有序题对](cross.csv.gz)。I 的折号 −1 使用全批次原坐标。OBS 与 EXACT 在同一几何中计算。逐题分摊使用矩阵与转置的平均，题对表保留原始方向。
4. [4,608 条正反向预测](predictions.csv.gz)、[分母与汇总](prediction_summary.csv)。`eligible` 是满足通过数规则的来源题，`domain` 是同集来源题。`fit` 为预测向量平方范数，`inner` 为与评价向量的内积。`delta_` 表示方法减 GLOBAL，`n_` 为有效记录数，`positive_` 按单向记录数计。`complete=0` 不可解释为全体条件结果。空白表示缺失。
5. [事后描述统计](readout.json)与[可折叠逐题图表](review.html)由[单独程序](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/review.py)读取数值档生成。将 HTML 下载后在本地浏览器打开，无脚本或外部服务。图表中的正号按设置的**两向题均值**计。
6. 日志含[专项测试](precheck.log)、[CPU 回归](pytest.log)、[CFVO](math_check.log)、[执行](execution.log)、[复算](verification.log)。代码和报告的 Git 版本、测试范围与预登记勘误见[复现页](REPRODUCE.md)。

本次依据负责人授权在当前公开仓库提交代码与脱敏证据。无原题文本、推理文本、私有随机位、模型权重、服务器地址或真人裁决材料。历史真人校准状态按原归档保留。
