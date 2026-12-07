# VPR-E001 正式探索性 pilot 审核目录

正式运行 e001-g128-001 已在 model196 的一张共享 H20 上启动。此提交的制品状态以执行报告为准。运行期间只归档冻结文件、资产与测试证据以及请求账本快照。科学结果等待完成记录和离线审核。

| 入口 | 证据 |
| --- | --- |
| 冻结和执行 | [APPROVED_PROTOCOL.md](APPROVED_PROTOCOL.md) · [EXECUTION_REPORT.md](EXECUTION_REPORT.md) · [正式 YAML](../../experiments/E001/formal.yaml) |
| 正式结果与限制 | [SCIENTIFIC_RESULTS.md](SCIENTIFIC_RESULTS.md) · [LIMITATIONS.md](LIMITATIONS.md) |
| 复算和完整性 | [逐路径表](rollout_audit.csv) · [计划前缀](prefix_summary.json) · [原始数据索引](raw_data_index.json) · [SHA-256 清单](artifact_manifest.json) |
| 两类估计和敏感性 | [前沿](frontier_summary.json) · [覆盖](coverage_summary.json) · [嵌套 G](nested_sampling_summary.json) · [KL](kl_drift_summary.json) · [验证器比较](verifier_sensitivity.json) |
| 计算、环境与复现 | [性能](performance.json) · [环境](environment.json) · [CPU 回归](pytest.log) · [数学](math_check.log) · [GPU 日志](generation.log) · [命令](reproduction_commands.md) |
