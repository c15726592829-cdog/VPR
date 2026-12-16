# VPR-S3-E002-GENERALIZATION01

[科研报告](REPORT.md) · [冻结方案](../../research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01/PROTOCOL.md) · [公式与适用范围](../../research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01/THEORY.md) · [复现](REPRODUCE.md) · [Git 文件清单](artifact_manifest.json)

运行 `e002-generalization01-001`，状态 `EXECUTED_PENDING_REVIEW`。从 [#33 固定归档](https://github.com/c15726592829-cdog/VPR/tree/c6bc6d56a6bf6ca2fef77be010f723cf32cda970) 开始，CPU 复用 G32，外部科研审核待定。全 12 题目标不可估，固定 10 题的留题联合条件仅一折满足。

![训练题与评价题的梯度方向及局部效果](generalization.svg)

## 从哪里开始核对

| 核对项 | 文件 |
|---|---|
| 运行依据 | [配置与版本](provenance.json) · [状态](execution_status.json) · [执行日志](execution.log) · [历史证据校验](source_checks.json) |
| 已知解对照 | [反向大幅度来源、批次反转、完全对立及反向目标](controls.json) |
| 来源与隔离 | [1,728 个训练划分](splits.csv) · [12,672 个来源权重](source_weights.csv.gz) |
| 逐题及汇总 | [10,368 个留题结果](holdouts.csv.gz) · [5,184 个方法与子集汇总](summary.csv.gz) |
| 方向冲突 | [6,912 个有向题对](question_pairs.csv.gz) · [288 个关系汇总](relations.csv) |
| 跨数据集 | [72 个预定组合](bidirectional.csv) · [576 个方向与折的分项](domain_detail.csv) · [事后单题影响检查](target_influence.csv) |
| 独立实现 | [复核结果](independent_verification.json) · [运行日志](verification.log) |
| 回归 | [针对性测试](precheck.log) · [CPU 测试和警告](pytest.log) · [CFVO 数学核验](math_check.log) |
| 可视化 | [主图](generalization.svg) · [离线交互页](explore.html)，可切换全部 12 个标签、维度与度量组合，悬停矩阵格查看四折读数 |

## 字段约定

- 共同键为 `fold,label,d,metric`。`LOO` 为其余 11 题，`SAME` 为同数据集其余 5 题，`OTHER` 为另一数据集全部 6 题。`dataset` 与 `subset` 均指评价侧。分组只在方向拟合后执行。`scope=TEN` 不等同于删掉两题重新训练。
- `train_sha256` 按来源题号依序拼接该题两批的 Score 前 d 维、成本、当前自动标签，全部转为小端 FP64 行主序。`direction_sha256` 是标定后向量的小端 FP64 摘要，跨机器末位可变化。原始样本、模型权重、受限路径和私人信息不在本次归档内。
- `nA,nB` 是来源梯度各 24 条中的通过数。`eligible` 仅表示样本支持。`r,h` 为同题、跨题训练一致性。`UNIT,REPEAT,SHARED` 保存归一化之前的权重。`NO_WEIGHT` 表示没有正权重，`NO_SUPPORT` 表示训练或同题对照资料不足，`ZERO_DIRECTION` 表示合成向量退化。
- `T` 为自动通过条件的题内成本下降，`U` 为全路径下降，`s` 为自动通过率方向导数，`L` 为通过率导数的负部，`k` 为局部 KL 二次量，`D` 为 k 与 0.01 的绝对差。`Tstar` 先按目标批次的 k 换算再平均。`_A,_B` 指评价批次。SELF 两批的方向相互交叉。`both_pos` 计两批都为正的题，`mixed` 计异号题。
- **报告完整目标请读取 `complete_T`。** 汇总中 `T` 是具备双批成本梯度和可用方向的题均值，`complete_T` 只有 `valid=planned` 才有值。`L,s,U,k,D` 按所有能形成方向的题平均，分母为 `directions`。`n_vs_*` 与 `delta_*_vs_*` 是双方都有双批 T 时的配对数与平均差。联合判据 `joint` 仅用于 LOO 的 SHARED。
- `relations.csv` 同时限制题对两端属于指定集合，`cosine` 是可定义余弦均值，`conflict` 统计负余弦。`domain_detail.csv` 的 T 采用 TEN 子集，`k6,L6,s6,U6` 使用各数据集全部 6 道题，须同时查看 `all6_directions`。`other_targets_mean` 只对完整 TEN 子集逐一计算不计指定目标贡献的算术均值，没有参与拟合和判定。
- 历史文件 `source_checks.json` 中关于校准的字段来自旧快照。现行决定为不再加入真人校准。科研方法、证据与统计结论仍需独立复查。
