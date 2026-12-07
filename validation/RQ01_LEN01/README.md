# VPR-RQ01-LEN01 审核证据

LEN01 在获批的单张 H20 上完成 6/144 次请求。第 3 对在 token 186 分叉，按协议停止，状态 EXECUTED_INCOMPLETE。原已验 18 个前缀的 72 个配对种子与 23,473 个已用或预留 seed 无碰撞。CPU 复核 PRE01 的 716 个文件和 288 条原标签，以及 LEN01 的 18 件停止后原始文件和 6 条双版标签。E001 保持 draft / NOT_RUN。

| 审核入口 | 文件 |
| --- | --- |
| 设计、状态和审核响应 | [LEN01_PROTOCOL.md](LEN01_PROTOCOL.md) · [LEN01_REPORT.md](LEN01_REPORT.md) · [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) · [LIMITATIONS.md](LIMITATIONS.md) |
| 配对计划和统计表 | [PAIRING_CHECK.md](PAIRING_CHECK.md) · [paired_rollouts_audit.csv](paired_rollouts_audit.csv) · [pairing_summary.json](pairing_summary.json) |
| 长度诊断结果状态 | [accuracy_comparison.json](accuracy_comparison.json) · [truncation_summary.json](truncation_summary.json) · [cost_summary.json](cost_summary.json) · [frontier_summary.json](frontier_summary.json) · [performance.json](performance.json) |
| 双验证器与跨 G | [VERIFIER_INTEGRATION_REPORT.md](VERIFIER_INTEGRATION_REPORT.md) · [PRE01 接线](integration_summary.json) · [LEN01 接线、账本复核和真实去文本示例](real_run_recheck.json) · [NESTED_ANALYSIS_REPORT.md](NESTED_ANALYSIS_REPORT.md) · [synthetic_nested.json](synthetic_nested.json) |
| E001 预算与最终候选 | [E001_FINAL_DESIGN_REVIEW.md](E001_FINAL_DESIGN_REVIEW.md) · [resource_estimates.json](resource_estimates.json) · [最终候选参数](../../experiments/LEN01/e001_final_candidate.yaml) |
| 实测日志 | [Linux 测试](pytest.log) · [Windows 测试](windows_pytest.log) · [Linux CFVO](math_check.log) · [Windows CFVO](windows_math_check.log) · [CPU 预检](preflight.log) · [合成](synthetic.log) · [导出](export.log) · [逐条表复算](standalone_audit_check.log) · [GPU 停止日志](generation.log) · [复核](recheck.log) · [采样机制](sampling_review.log) |
| 复现、溯源与清单 | [reproduction_commands.md](reproduction_commands.md) · [environment.json](environment.json) · [原始数据索引](raw_data_index.json) · [单卡授权摘要](authorization_summary.json) · [文件清单](artifact_manifest.json) |

Linux 94 项通过。Windows 93 项通过，1 项既有 POSIX 信号用例跳过。原 CFVO 数学两处通过。CPU 与 GPU 实际使用源码均为 92093431502816db390f37d201ad033fb431bfe9。GPU 运行退出码 1，为协议主动停止。两 cap 分别生成 732 和 774 个 token。模型加载约 1.10 秒，加载及配对阶段合计约 35.87 秒，峰值 reserved 约 3.12 GiB。逐阶段吞吐和暖机影响记录在 [性能证据](performance.json)。
