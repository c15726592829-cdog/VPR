# CONSTRAINED01 · 科研复核入口

[主报告](REPORT.md) · [主检验与范围](execution_status.json) · [训练前协议](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/PROTOCOL.md) · [公式与下界](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/THEORY.md) · [复现](REPRODUCE.md) · [校验清单](artifact_manifest.json)

**EXECUTED_PENDING_REVIEW**　按预登记规则，固定主题集的联合均值判据达到 SUPPORTED。独立科研审核待完成。[逐题交互页](explore.html)下载后用浏览器打开，无需联网。页面中的训练编号自 01 起，表内 rep 从 0 起。

## 从哪张表复算

| 证据 | 核查内容 |
| --- | --- |
| [执行环境与协议](provenance.json)、[原始运行回执](execution_receipt.json)、[计时](execution.log) | 回执生成时数值复核尚未执行，最终状态另列。配置和运行程序以提交固定 |
| [训练摘要](training.csv.gz)、[锁定记录](locks.csv) | 64 × 512 轮。actor_id 为 2000 加 rep。SAFE 和 POINT 为最终候选编号。−1 表示沿用原策略，129 立即停止，其余编号除以 8 得费用系数 |
| [各历史动作](routes.csv.gz) | 143,360 行。索引为 rep、分区、i、l、b、t、h 和已观察的符号。t 是已查次数。ask 为查询概率，left_if_stop 为条件左选概率。未访问历史也保留 |
| [配对反馈](frequencies.csv.gz) | 7,680 行，fit、cal 各 60 格 × 64。每行 1,024 个配对世界。列 n0 至 n23 的编号为 8(h+1) 加 Y0 加 2Y1 加 4Y2。单次额度无 Y2，最高位恒为 0。每个世界复用随机位 |
| [校准表](candidates.csv.gz)、[留出预测](predictions.csv.gz) | 8,320 个候选，记录每个候选相对 AUTO 的成功率差、分层标准误、费用差及两类准入判定。12,800 组预测记录首查收益及三类条件次查收益。单次额度次查项用 0 占位 |
| [部署](test.csv.gz)、[逐次均值](replicates.csv)、[总均值](summary.csv) | 89,600 行等于 64 × 200 × 7。first 是首查概率，second 是实际发生次查的概率，q 列为次查条件概率。win_cost 是成功指示与费用乘积的期望。单价为 l 除以 1,000，b 为额度 |
| [主检验和描述性区间](contrasts.csv)、[逐题风险](risk.csv)、[价格及状态分层](strata.csv) | seen 为主测试，unseen 为额外价格插值。仅 seen 的 SAFE 减 AUTO 是主比较。表内概率及差值以 1 为单位 |
| [每次支出与最低费用](account.csv) | 128 行。两个价格组分别计算。oracle_min 固定条件选路与该次 AUTO 成功率。每次达标与否须先看 meets_success |
| [事后核算](posthoc.json)、[事后逐次贡献](mechanism.csv) | 回退、两个指标的四种组合、同费用状态依赖与额外训练反馈成本。每类对总均值的贡献均除以 64。只用于解释 |
| [同种子复跑](replay_check.json)、[复跑日志](replay.log) | 14 份非计时文件 SHA-256，回执另去除计时再比对。复跑不扩样 |
| [独立复算](independent_verification.json)、[输出](independent_verification.log) | 独立于正式程序的频数重建、回归、候选选择、动作、结局、区间及 LP。原 actor 路线表作为输入，核对初始化与训练随机流摘要，未另写整个 Adam 训练器 |

## 复核过程与保留的异常

1. [初测](precheck.log)通过 146 项。执行前另用人工构造的全高特征夹具检查汇总，触发空分层均值警告。加入空组拦截和负向测试，[开跑前复测](preflight.log)通过 147 项。正式题格完整，不涉及改动研究阈值。
2. [第一次复核](audit_attempt1.log)按重复交替读取训练和测试行。原归档先锁定全部训练与校准结果，再写入全部测试。复核器改为先读完 64 次开发分区。
3. [第二次复核](audit_attempt2.log)检查 POOLED 对照时，联合次数之和除以首查次数之和为 0.75，原表两者均值相除为 0.7499999999999999。差 1.11 × 10⁻¹⁶。保留独立的比值检查，另按原归约顺序逐值核验动作。两次报错仅涉及复核工具。正式执行源、全部数据和判据保持原样。
4. [新增审核测试](postcheck.log)通过 151 项。[30 个 CPU 模块](pytest.log)共 347 项通过。保留 4 条既有 SLSQP 边界警告。历史模型或自动微分模块有 6 个未运行，详见复现命令。[CFVO](math_check.log)与[历史 S3 完整性核验](integrity.log)通过。历史 HUMAN_PENDING 字段为原始状态，本轮没有真人任务。
5. 日志移除了本地路径、规范化换行和行末空格。没有上传模型参数、真实推理文本、账户数据或盲审材料。原归档中的负面结果继续保留。
