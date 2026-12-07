# VPR-RQ01-CAL01 审核证据

以 PR #8 已审核的 PRE01 工程数据做 CPU 离线复算。716 个原始文件的字节和 SHA-256 全部吻合，复核后缀 V0 的 288 条原判与先前四档条件 KL。人工盲审包已完成，独立标注 PENDING，主验证器审批 BLOCKED，长度未冻结，E001 和新 GPU 推理 NOT_RUN。

| 审核入口 | 文件 |
| --- | --- |
| 审核意见与响应 | [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) |
| 人工盲审、状态与权重 | [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md) · [calibration_summary.json](calibration_summary.json) · [annotation_status.json](annotation_status.json) |
| V0/V1 敏感性和 288 条复算表 | [VERIFIER_SENSITIVITY_REPORT.md](VERIFIER_SENSITIVITY_REPORT.md) · [verification_comparison.json](verification_comparison.json) · [pre01_rollouts_audit.csv](pre01_rollouts_audit.csv) · [公开表复算日志](standalone_table_check.log) |
| 生成截断与局部 KL | [TRUNCATION_REPORT.md](TRUNCATION_REPORT.md) · [truncation_summary.json](truncation_summary.json) · [KL_DRIFT_ANALYSIS.md](KL_DRIFT_ANALYSIS.md) · [kl_drift_diagnostics.json](kl_drift_diagnostics.json) · [图表](pre01_measurement.svg) |
| E001 候选采样与资源 | [E001_DESIGN_REVIEW.md](E001_DESIGN_REVIEW.md) · [sampling_design.json](sampling_design.json) · [resource_estimates.json](resource_estimates.json) |
| 数据索引及数值精度 | [raw_data_index.json](raw_data_index.json) · [numerical_results.json](numerical_results.json) |
| 最终运行 | [pytest.log](pytest.log) · [Windows 回归](windows_pytest.log) · [math_check.log](math_check.log) · [Windows 数学检查](windows_math_check.log) · [replay.log](replay.log) · [environment.json](environment.json) |
| 失败记录 | [development_attempts.log](development_attempts.log) |
| 复现、SHA 和限制 | [reproduction_commands.md](reproduction_commands.md) · [artifact_manifest.json](artifact_manifest.json) · [LIMITATIONS.md](LIMITATIONS.md) |

PRE01 被测提交为 9070c1e7eb49f60ecb831ae59ca796b60ac1f5e9，已审核证据为 11faecca1183c37ca0add04eabf2821517b4209d，最终 CAL01 被测源代码为 df1a2b69afbfd2886bf003adbe55cda4e8cd6e16。
