# ROBUST01 · 配对训练与逐题风险证据

[科研报告](REPORT.md) · [逐项判定](execution_status.json) · [汇总数据](numerical_results.json) · [图示](overview.svg) · [离线交互表](explore.html) · [复现命令](REPRODUCE.md) · [文件清单](artifact_manifest.json)

本目录来自 [PR #40](https://github.com/c15726592829-cdog/VPR/pull/40)。[协议](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/PROTOCOL.md)和[种子、划分与预算](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/design.json)先于训练发布。状态为 EXECUTED_PENDING_REVIEW。平均效率 H1 获得支持，稳定性 H2 证据不足。所有题和轨迹均由小型模拟环境产生。可下载 HTML 在本地打开，表格不访问网络。

## 复算入口

- [原始执行回执](execution_receipt.json)保留生成时的 EXECUTED_PENDING_VERIFICATION。[执行环境](provenance.json)绑定提交、协议摘要和配置。[同种子复跑](replay_check.json)校验原始 12 张表及环境文件。原始回执含计时，单独核对非计时字段。
- [独立复算](independent_verification.json)从网络概率、随机流和模拟频数重建训练反馈、估值、校准、动作与配对区间。沿用 [PR #39 核验模块](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/verify.py) 的读表、核回归及规则函数。路线差使用增广最小二乘，局部最优值使用对偶，未另写神经网络优化器。使用已核验的存档精度判定接近零的符号。
- 共 3,130,360 项数值和身份检查，最大缩放差约 9.96 × 10⁻¹³，预定容差 10⁻⁸。核对 58,880 个局部解、16,832 个校准候选和 153,600 行部署记录。数值复算和独立科学审稿分别记录。
- [最终状态](execution_status.json)汇集判定和复核状态。[数值汇总](numerical_results.json)按 [summary.csv](summary.csv) 增补计数和均值之比。两者为归档索引，判据以原始回执为准。

## 数据字典

r 为 0 至 63 的训练编号。i 为合成题特征，l 为千分之一费用单位的价格，b 为最多可查询次数。seen 和 unseen 均为新题，分别使用原价格和新价格。所有差值均对同次 AUTO 计算，费用差负值为节省。比例使用小数。压缩文件为 UTF-8 CSV。

| 表 | 行数 | 含义 |
| --- | ---: | --- |
| [training](training.csv.gz) | 32,768 | 64 × 512 个更新批，含被安排和自主的查询、成败、费用 |
| [routes](routes.csv.gz) | 232,960 | 各合法假想历史上网络的查询和停止后选路概率 |
| [frequencies](frequencies.csv.gz) | 15,360 | 每行一个半样本的 512 个世界。列号为 8(h+1)+Y₀+2Y₁+4Y₂，一次额度的 Y₂ 位填零 |
| [local](local.csv.gz) | 58,880 | 校准和测试各格的两种估值、最优值、首查与条件次查提案、完整与两半样本检查 |
| [candidates](candidates.csv.gz) | 16,832 | 每次训练含两组各 130 个全局方案、3 个局部方案。记录成功差、标准误、费用差和准入 |
| [locks](locks.csv) | 64 | 初始化、随机流和训练后指纹，校准选择（−1 表示回退）和锁定摘要 |
| [test](test.csv.gz) | 153,600 | 每次 400 格 × 6 方法，实际部署后的查询概率、成功与费用。win_cost 为成功指示量乘费用的期望 |
| [replicates](replicates.csv) | 768 | 每组价格 × 方法 × 重复。joint 为同时达标，material 增加 1% 节费要求，fallback 为整套回退，unchanged 为保持原动作的格占比 |
| [risk](risk.csv) | 2,880 | 先跨训练平均再按题、按格计算风险 |
| [summary](summary.csv) / [strata](strata.csv) | 12 / 78 | 全部重复等权均值与分层。harm 是先逐次计受损比例再取均值，harmed_items 是先跨重复平均的受损题数 |
| [intervals](intervals.csv) | 520 | 共用 20,000 组整次训练重抽的绝对量与配对差分位数 |
| [diagnostics](diagnostics.csv) / [item_repeats](item_repeats.csv) | 192 / 5,120 | 事后分析。逐次校准原因及真实可改进格数，ROBUST 的每题每次损失。[事后汇总](posthoc.json)未用于部署选择 |

## 异常及运行记录

- [首次预检](preflight.log)、[最终预检](preflight_final.log)各 164 项通过。执行前将训练编号检查绑定到冻结配置。[运行](execution.log)及[复跑](replay.log)各一轮。
- [复算第一次](audit_1.log)按错误顺序读取半样本记录，身份校验停止。[第二次](audit_2.log)发现 GLOBAL 校准差异。核验器把单次额度不适用的次查响应作为零特征的常数残差送入增广最小二乘，舍入会改变零费用系数下的严格符号。复算按协议排除不适用行。原正规方程中这些行对系数的贡献恒为零。[第三次](audit_3.log)通过。未改执行代码、主分析数据或容差。
- [事后统计初次](posthoc.log)因多余转置导致维度错误，修正后[复算通过](posthoc_final.log)。这些日志保留失败及修复顺序，不计为新的训练。
- [相关回归](postcheck.log) 169 项通过。[CPU 回归](pytest.log) 365 项通过，历史 test_frontier 的 SciPy 求解器有 4 条越界裁剪警告。[CFVO](math_check.log) 和[历史 S3 完整性](integrity.log)通过。没有运行历史真实模型或 AD 集成套件。日志中本地绝对目录已去除。
- 不含用户题目、模型权重、盲审内容或服务器原始资产。本轮未加入真人校准，历史档案原样保留。
