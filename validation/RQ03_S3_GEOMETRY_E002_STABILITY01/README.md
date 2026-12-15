# VPR-S3-E002-STABILITY01

[科学报告](REPORT.md) · [冻结协议](../../research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01/PROTOCOL.md) · [数学条件](../../research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01/THEORY.md) · [复现](REPRODUCE.md) · [提交与校验值](artifact_manifest.json)

运行 `e002-stability01-001`，CPU 复用既有 G32，状态 `EXECUTED_PENDING_REVIEW`。基线 [#32](https://github.com/c15726592829-cdog/VPR/tree/d114a5c79a6e301110e5827eaea2ffca89ee024c)。独立数值实现复核完成，独立科研审核待定。固定 12 题条件目标不可估。固定 10 题上，三种正则化在 V0 64 维均更接近目标二次量，未能一致实现同题正收益和下行不增。

![V0 四折对照](stability.svg)

## 审核文件

| 范围 | 文件与读法 |
|---|---|
| 输入与执行 | [来源、版本、冻结参数及哈希](provenance.json) · [状态与计时](execution_status.json) · [执行日志](execution.log) · [历史归档检查](source_checks.json) |
| 矩阵反例 | [两个 B 度量 × 四个算法](control.json)，case 0 为单位矩阵，case 1 为 C |
| 支持 | [每题每批通过数](support.csv)，1,032 行。A00 和 B00 对应 X00，依此类推 |
| 原分配 | [所有方法与状态](observed.csv) 共 576 格 · [逐题贡献](prefix.csv) 共 3,456 行 · [左右半折的 B 余弦](left_right.csv) 192 格 |
| 交换 | [24,576 格压缩 CSV](exchanges.csv.gz) · [主程序原始汇总](exchange_summary.csv) · **[独立复核后的 96 组汇总](audited_exchange_summary.csv)** |
| 数值审计 | [完全等价的 253 项配对](algebraic_ties.csv) · [独立复核及误差](independent_verification.json) · [复核日志](verification.log) |
| 测试 | [早期失败](precheck_failed.log) · [更正测试预期后](precheck.log) · [CPU 回归](pytest.log) · [CFVO](math_check.log) |
| 读图 | [主图](stability.svg) · [离线互动图](explore.html)，在本地浏览器打开即可切换两种标签与三种维度，不需要网络或脚本 |

## 读表约定

- 逐格键为 `fold,rep,label,d,scope,block,arm`。rep 为 −1 时使用原分配，0–127 对应 #31 同编号掩码。C 为 192 行，LEFT 和 RIGHT 为 96 行。每格 A、B 端每题各 24 条。FULL12、TEN 目标独立。`unsupported` 是以点号连接的前缀序号字符串。缺失数值留空。
- `rank` 是约束投影前的保留子空间维度，`condition` 为该子空间内拟合度量的谱条件数。`active` 记录混合通过率等式是否激活。`C_dp` 记录等式内积。`weak_share` 是原始 C 低谱段在方向欧氏长度平方中的比例。`cos_EQ` 为 C 余弦，基线自身留空，其值按定义为 1。
- `E,S,ratio` 为平均拟合能量、交叉能量、S/E。`B_kl,multiplier,drift,excess,D` 依次为二次量、相对目标倍数、有符号差、超额与绝对差。`T,W,B_all` 为 TEN 等权题内下降、全 12 题按自动通过质量加权的题内贡献、全路径下降。`B_dp,B_worst,L` 为通过率导数均值、最小值与负部均值。`T_star,L_star` 仅在报告端按 B 的尺度换算。
- `diff_` 列为同格方法减 EQ。`H1,T_improves,T_positive,L_ok,H2` 依次为 D 减小、T 改进、T 为正、L 不增及联合判据。EQ 自比标记不作胜率。逐题 `T` 需 B 题内通过数至少为 2，`in_objective` 决定是否参与等权平均。`W_part` 按题求和，`dp,harm,all_gain,kl` 按 12 题求平均得到相应总量。
- 汇总后缀 `_lo,_median,_hi` 分别为 2.5%、50%、97.5% 经验分位。`_positive,_negative,_zero` 记录符号分母。原始浮点标记按文件保留。引用时按同键连接 `algebraic_ties.csv`，使用 `exact_` 标记并把相等项的配对差置零，或直接使用复核后汇总。仅第 0 折完整 C、16 维、TEN 的 CUT 受影响。
- [历史归档检查](source_checks.json)中的真人状态只描述先前快照。按照后续测量政策，本轮不安排真人校准。没有发布题目、生成文本、原始参数、采样私钥或受限路径。
