# VPR-RQ01-LEN01 审核证据

LEN01 真实 GPU 运行 NOT_RUN。CPU 反查已验证 PRE01 的 716 个文件，复核 18 个原始前缀、72 个固定配对及与 23,473 个已用或预留 seed 的隔离，重放 288 条真实 PRE01 路径的两版验证器。按照研究负责人给出的范围，实际 LEN01 配对等待单独 GPU 分配。E001 保持 draft / NOT_RUN。

| 审核入口 | 文件 |
| --- | --- |
| 设计、状态和审核响应 | [LEN01_PROTOCOL.md](LEN01_PROTOCOL.md) · [LEN01_REPORT.md](LEN01_REPORT.md) · [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) · [LIMITATIONS.md](LIMITATIONS.md) |
| 配对计划和统计表 | [PAIRING_CHECK.md](PAIRING_CHECK.md) · [paired_rollouts_audit.csv](paired_rollouts_audit.csv) · [pairing_summary.json](pairing_summary.json) |
| 长度诊断结果状态 | [accuracy_comparison.json](accuracy_comparison.json) · [truncation_summary.json](truncation_summary.json) · [cost_summary.json](cost_summary.json) · [frontier_summary.json](frontier_summary.json) · [performance.json](performance.json) |
| 双验证器与跨 G | [VERIFIER_INTEGRATION_REPORT.md](VERIFIER_INTEGRATION_REPORT.md) · [integration_summary.json](integration_summary.json) · [NESTED_ANALYSIS_REPORT.md](NESTED_ANALYSIS_REPORT.md) · [synthetic_nested.json](synthetic_nested.json) |
| E001 预算与最终候选 | [E001_FINAL_DESIGN_REVIEW.md](E001_FINAL_DESIGN_REVIEW.md) · [resource_estimates.json](resource_estimates.json) · [最终候选参数](../../experiments/LEN01/e001_final_candidate.yaml) |
| 实测日志 | [Linux 测试](pytest.log) · [Windows 测试](windows_pytest.log) · [Linux CFVO](math_check.log) · [Windows CFVO](windows_math_check.log) · [CPU 预检](preflight.log) · [合成](synthetic.log) · [导出](export.log) · [逐条表复算](standalone_audit_check.log) · [GPU 状态](generation.log) |
| 复现、溯源与清单 | [reproduction_commands.md](reproduction_commands.md) · [environment.json](environment.json) · [raw_data_index.json](raw_data_index.json) · [artifact_manifest.json](artifact_manifest.json) |

Linux 94 项通过。Windows 93 项通过，1 项既有 POSIX 信号用例跳过。原 CFVO 数学两处通过。CPU 被测源码为 92093431502816db390f37d201ad033fb431bfe9；LEN01 GPU 被测源码目前无。
