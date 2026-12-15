# SIGNAL01 · VPR S3 证据入口

`e002-signal01-001` · **EXECUTED_PENDING_REVIEW** · CPU · 2026-12-15

[科学报告](REPORT.md) · [可切换验证器的离线图](explore.html) · [协议](../../research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01/PROTOCOL.md) · [数学论证](../../research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01/THEORY.md) · [命令与资源](REPRODUCE.md) · [文件清单](artifact_manifest.json)

**全 12 题估计不可得。** 原有路径中的两题支持不足。固定 10 题的跨批方向没有显示对划分和自动判分均稳定的正向信号。合成分布提供正、反、零信号和稀疏对照，不能代替新模型样本。未安排真人校准。

![合成噪声解析值与历史路径信号对照](signal.svg)

## 复算入口

| 文件 | 含义 |
|---|---|
| [执行状态](execution_status.json) · [程序来源](provenance.json) · [输入核验](source_checks.json) · [日志](run.log) | 主运行指纹、输入资产、计时及历史审核状态。日志列为阶段、进度编号、累计进程 CPU 秒及该时刻已落盘字节 |
| [精确枚举](exact.json) · [合成摘要](synthetic_summary.csv) · [完整统计](synthetic_summary.json) | 5 × 5 × 4 个格。`truth` 为在可估条件下的期望，`se`、`ci` 为均值的 Monte Carlo 标准误及 95% 近似区间，`q` 是重复值的分位数 |
| [合成重复](synthetic_trials.npz) | NumPy 无对象数组。每个 `场景_G` 的 `_m` 是 (2048,2批,2题) 成功数，`_valid` 标示有效行。`_values` 只保留掩码为真的行，形状 (有效数,4维度,5指标)，依次为 EA、EB、S、N、对角 S。维度按 8/16/32/64 排列。无填零替代 |
| [历史口径](historical_w.csv) | 3,078 行。#31 的 D3，保留每批成功质量权重。原分配和 512 次交换均从固定输入重新计算 |
| [原分配格](observed.csv) · [全部支持](support.csv) · [逐题](prefix.csv) | 1,314 个格，1,050 组支持，7,914 行有定义的逐题读数。`fold=-1` 用原始 G32 的单位度量。`rep=-1` 不交换。`ids` 和 `unsupported` 为用点分隔的零起始题号，请按文本读取 |
| [交换明细](exchanges.csv.gz) · [描述统计](exchange_summary.json) | 18,432 个格，覆盖 `rep=0..127`。`q` 为有效读数的 2.5/50/97.5 分位，详见 [原始掩码](https://github.com/c15726592829-cdog/VPR/blob/3a556ae294f5110a604fc8b0ebca1496ccbf41e6/validation/RQ03_S3_GEOMETRY_E002_TRANSFER01/masks.csv) |
| [独立实现复算](independent_verification.json) · [CPU 测试](pytest.log) · [CFVO 残差](math_check.log) | 代码交叉核对已通过，独立科学审核另行进行 |

## 读数约定

- FULL12 为全部固定前缀，TEN 固定排除历史已知支持不足的 X09、X11，AVAILABLE 随格改变。后两者均为次要读数。三者的风险和度量均保留全部题。缺失项不参与分位数计算。
- I 为单位度量，F 为 Fisher 逆，EQ 为独立 C 折下的通过率等值约束逆度量。EQ_LEFT / EQ_RIGHT 用 C 的两个半折，REUSE_A 用拟合资料估计度量，仅属对照。
- `ratio` 是 S/E。`diagonal` 与 `off` 分解 S。逐题 `source` 和 `target` 是各题交叉内积矩阵的行列和，`self_term` 是自身项。`B_gain` 为等权成功条件成本下降导数，`B_dp` 为混合通过率导数，`B_L` 为逐题负部均值，`B_all` 为全路径成本下降率，`B_kl` 为局部二次量。`condition` 表示相应 Fisher 条件数，I 的条件数为 1。
- 请以实际提交 SHA 引用证据。历史人工进度只在历史源校验记录中保留。当前口径是指定验证器通过率，`NOT_PLANNED` 不表示校准通过。
