# VPR-E001 结果与数据索引

正式结果尚未生成。合成数据核验记录见 [准备阶段核验](../../research/S1_path_frontier/VALIDATION.md)。

| 产物 | 内容 |
| --- | --- |
| run_manifest.json / completion.json | 运行与冻结 Git SHA、命令、配置、环境、实际 token 和时间、数据校验值 |
| data_manifest.json / questions.jsonl | 8 个来源分片的 SHA-256、按题选样索引与所选数据 SHA-256 |
| prefix_construction.jsonl | 前缀构造的恢复检查点 |
| prefixes.jsonl / prefix_references.jsonl | P0/P1/P2 及缺失记录、参考轨迹花费与种子 |
| rollout_parts/ / rollouts.jsonl | 每批检查点及已验证逐条记录，终态记录满足 [schema](schema.json) |
| frontier.jsonl | A 经验前沿、独立字段的 B 固定倾斜与 B 同预算前沿、实际 KL、ESS、不可估计原因 |
| analysis.json | 双分析的计划前缀覆盖和分层、按题 Bootstrap、两目标双单位预测误差及相对收益配对 |

原始结果保存在批准的仓库外服务器目录。仓库只登记数据索引、复现命令、统计摘要和必要的研究记录。所用格式请参照 [协议](../../research/S1_path_frontier/PROTOCOL.md)。

单独的 [验证器校准](../../research/S1_path_frontier/VERIFIER_CALIBRATION_PROTOCOL.md) 使用 [盲审队列 schema](calibration_review_item.schema.json) 与 [人工标注 schema](calibration_annotation.schema.json)。真实人工标签状态 PENDING。
