# VPR-S3-GEOMETRY-E002

**geometry-e002-001 · EXECUTED_PENDING_REVIEW · POST_HOC_EXPLORATORY**

[科研结果](REPORT.md) · [限制与待审事项](LIMITATIONS.md) · [协议](../../research/S3_parameter_realizability/GEOMETRY_E002/PROTOCOL.md) · [推导](../../research/S3_parameter_realizability/GEOMETRY_E002/THEORY.md) · [复现命令](REPRODUCE.md) · [文件清单与 SHA-256](artifact_manifest.json)

只使用历史 G32 脱敏表。V0 下 D3 比 D0 的同题估计高 0.388，D3 自身的同题读数为 $W_3=-0.424$。四个主要区间均跨零。H3.4 具有数学存在性例证，H3.5、H3.6 无定论。真人双审 0/65。

## 从哪里复算

| 文件 | 结构及口径 |
|---|---|
| [执行](execution_status.json) · [输入核查](input_checks.json) · [来源](provenance.json) · [日志](run.log) | 原始归档、运行提交、输入及协议校验值、计算范围和进度。运行日志四列为阶段、编号、进程 CPU 秒及当时输出目录字节数 |
| [分数枚举](exact.json) · [原始点估计](points.json) | `variant → label → grid → d`。每格有 `geometry` 和 `methods`。未缩放 `direction` 乘 `scale` 后评价 A、B。能量顺序为混合、同题、构成 |
| [方向表](point_summary.csv) · [逐题表](prefix_summary.csv) | 每种口径 2 标签 × 3 维度 × 6 方向，合计 108 行。逐题另分两批 × 12 题，共 2,592 行。`raw` 为主分析，`loo` 和 `centered` 为单独敏感性 |
| [配对读数](paired_intervals.csv) · [重抽汇总](bootstrap_summary.json) | 共 64 行。无维度后缀表示同一重复内三维等权平均。四项主要读数及同口径 V1 使用 98.75%，各格与次要读数为描述性 95% |
| [重抽格](bootstrap.csv.gz) · [同次差值](paired.csv.gz) | 2,000 次 × 36 格及每次每标签一行的 4,000 行差值。`rep` 从 0 开始，见协议随机流 |
| [嵌套汇总](nested_summary.json) · [嵌套明细](nested.csv.gz) | `rep=-1` 为原顺序，其他为设备平衡排列。4 个顺序 G 加 100 × 3 个子集，共 10,944 格 |
| [点核对](point_verification.json) · [交叉复算](independent_verification.json) | T001 活跃集对照，Cholesky 与有界最小二乘重拟合。缩放误差分母为 $1+\lvert reference\rvert$ |
| [CPU 回归](pytest.log) · [CFVO 数学检查](math_check.log) | 21 个相关测试文件，196 项通过，保留 4 条历史 SLSQP 边界裁剪警告。数学脚本退出码 0 |

逐题 `n` 为该题该批 32 条中的自动成功数，`gain` 为条件题内下降率，`W`、`J` 为对该批混合量的加权贡献。`dp` 使用原始 Score，`centered_dp` 使用题内中心化版本，中心化敏感性本身已改变 Score。`negative` 在方向表为比例，在 `risk_groups` 中为计数。`kl` 为局部二次量。CSV 空格位对应 JSON null。完整题均缺少分母时保持缺失。
