# GEOMETRY-E001-EXEC01 执行报告

运行编号为 geometry-e001-g32-001，执行提交为 f3b5b0ca616becf4457626e619c7dceda1265d8f，归档状态为 EXECUTED_PENDING_REVIEW。
预生成承诺提交为 e046e72ef658767b9895ac529e1eb74864f4445e。负责人六项授权分别受冻结的阶段验收约束。Q 使用两张已登记 H20，GPU 计算保持 FP32 eager canonical，路径概率与 Score 累加为 FP64。阶段批准及窗口见执行状态。

## 阶段结果

| 阶段 | 状态 | 已核验分母 |
| --- | --- | --- |
| Q | PASS | 2×27 个探针，2×20 次 JVP，新增生成 token 为 0 |
| A | PASS | 768/768 条封账路径，277,653 个已提交 token |
| B | PASS | 768/768 条路径，277,653 个已独立核验位置 |
| C | PASS | 768/768 条路径，277,653 个已封账位置 |
| D | PASS | 768/768 条双标签，人工 PENDING |
| S | PASS | 四项冻结主检验及预登记敏感性分析 |

第一轮启动前检查因 Windows 写入的七位小数 UTC 时间无法被服务器 Python 解析而停止。修正外部调度器的解析后沿用同一冻结提交、计划和原种子启动。该次预检中生成请求为 0。

## 实测资源

Q 合计 0.0306 H20·h，资格范围为 DEVICE_IDENTITY_ONLY。
A 阶段设备作业窗口合计 21.5561 H20·h。共享 GPU 负载、CPU 等待及路径成本见可机读资源归档。
B 阶段设备作业窗口合计 7.7458 H20·h。共享 GPU 负载、CPU 等待及路径成本见可机读资源归档。
C 阶段设备作业窗口合计 6.0082 H20·h。共享 GPU 负载、CPU 等待及路径成本见可机读资源归档。

## 核验与数据边界

独立 CPU 审计读取保存的 SQLite、样本封条、随机位坐标及区间见证，重算实际覆盖、路径 log-prob 和已封账的路径 Score。有限探针及自动标签的科学适用范围沿用冻结协议。原始文本、逐词表原值、权重、随机位和种子留在授权服务器。

G64/G128、实际参数扰动和优化、训练及持久权重更新均为 NOT_RUN。项目保留原 CPU 回归日志及历史负面证据。

[探索性科学结果](SCIENTIFIC_RESULTS.md)

[逐路径审计](rollout_audit.csv) · [实际状态](execution_status.json) · [独立核验](independent_verification.json) · [资源](gpu_resource_summary.json) · [原始数据索引](raw_data_index.json)

B 的独立标量抽查为 96 个位置。C 的 277,653 次反传均有原值前置记录，两个设备均验证实际 64 方向哈希。共核验 1,536 个路径首末位置的独立 CPU 投影，最大绝对误差为 1.63e-16。正式路径的最大输入历史为 1,190 token。[阶段证据复算](production_audit_summary.json)

[复算命令](reproduction_commands.md) · [科学边界](LIMITATIONS.md)
