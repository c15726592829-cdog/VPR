# E002-TRANSFER01 · 跨批方向诊断

`geometry-e002-transfer01-001` · CPU · POST_HOC_EXPLORATORY · EXECUTED_PENDING_REVIEW

[科学报告与限制](REPORT.md) · [交互图](explore.html) · [技术复核](TECHNICAL_REVIEW.md) · [冻结协议](../../research/S3_parameter_realizability/GEOMETRY_E002_TRANSFER01/PROTOCOL.md) · [复现命令](REPRODUCE.md) · [校验清单](artifact_manifest.json)

V0 总体等值方向 D3 的原始评价读数为 −0.424。按题拆开，−0.022 来自同一题的拟合信号，−0.401 来自其他题在共享参数上的贡献。这里的读数均为局部导数。重组同一批资料时正负都有，不足以识别总体方向或确认风险下降。

![题间贡献和重分批范围](transfer.svg)

| 文件 | 内容 |
|---|---|
| [执行状态](execution_status.json) · [来源](provenance.json) · [进度](run.log) | 固定提交、输入 SHA-256、程序版本、运行分母与计时。进度日志依次是交换编号、累计格数和进程 CPU 秒 |
| [原格和交换格](cells.csv) · [汇总](summary.json) | `rep=-1` 为原划分，0–511 为配对交换。键为标签、方法、维度。`mean` 为同一划分中三维等权平均，`q` 为分配分布的 2.5/50/97.5 分位 |
| [交换掩码](masks.csv) | 每行 384 位，X00 至 X11，各题编号 0–31，按字节高位优先，1 表示 A 和 B 互换 |
| [矩阵](pairs.csv) · [行列汇总](prefix.csv) | 12 个原分批格，每格 144 个题对和 12 个前缀。`A_source` 代表矩阵行或行和，`B_target` 代表列或列和。`same` 为对角项，`B_other` 为列内其余项之和 |
| [交叉标签](cross_labels.csv) · [精确置换矩](permutation.json) | 前者固定拟合标签和方向，仅切换评价标签。后者不进行真实重抽，标准化差无检验含义 |
| [复算](independent_verification.json) · [CPU 日志](pytest.log) · [数学核验](math_check.log) | 覆盖核心结果和全部划分的技术核查。外部科研审核和人工校准另行进行 |

D3 使用 A 批混合成功率导数等值约束，D1 无该约束。V0 为主口径，V1 指 CAL01-V1.0。原模型、题目、Score、成本、自动判断、停止条件和样本均未改动。未扩展到 G64/G128。无训练、实际参数更新或真实正确性保证。
