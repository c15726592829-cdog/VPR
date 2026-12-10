# VPR-E001 正式探索性 pilot 审核目录

正式运行 e001-g128-001 已完成，状态为 **EXECUTED_PENDING_REVIEW**。本目录归档冻结文件、23,040 条去文本续写记录、统计结果、完整性校验和原始数据的元数据索引。独立科研审核及人工校准仍待完成。

| 入口 | 证据 |
| --- | --- |
| 冻结和执行 | [APPROVED_PROTOCOL.md](APPROVED_PROTOCOL.md) · [EXECUTION_REPORT.md](EXECUTION_REPORT.md) · [正式 YAML](../../experiments/E001/formal.yaml) |
| 正式结果与限制 | [SCIENTIFIC_RESULTS.md](SCIENTIFIC_RESULTS.md) · [LIMITATIONS.md](LIMITATIONS.md) |
| 复算和完整性 | [逐路径表](rollout_audit.csv) · [计划前缀](prefix_summary.json) · [原始数据索引](raw_data_index.json) · [SHA-256 清单](artifact_manifest.json) · [归档校验](handoff_validation.json) · [独立复算](recompute_table.log) |
| 两类估计和敏感性 | [前沿](frontier_summary.json) · [覆盖](coverage_summary.json) · [嵌套 G](nested_sampling_summary.json) · [KL](kl_drift_summary.json) · [验证器比较](verifier_sensitivity.json) |
| 计算、环境与复现 | [性能](performance.json) · [环境](environment.json) · [CPU 回归](pytest.log) · [数学](math_check.log) · [GPU 日志](generation.log) · [命令](reproduction_commands.md) |
