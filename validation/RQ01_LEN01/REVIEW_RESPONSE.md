# LEN01 审核事项及证据

基线为 CAL01 审批提交 e011b877bf1a45cdf30d1b2cf8bb7eef45606824。PR #7、#8、#9 开放，LEN01 的依赖分支以 PR #9 为基线。

| 审核事项 | 可追溯证据 |
| --- | --- |
| PRE01 原始数据、固定模型、题目及全部前缀 token | [原始数据索引](raw_data_index.json) · [CPU 预检](preflight.log) · [资产、上下文及独立标签](integration_summary.json) |
| 有界预算、双 cap 种子、轨迹匹配、提前 EOS 及中断 | [协议](LEN01_PROTOCOL.md) · [运行入口](../../experiments/LEN01/run.py) · [测试](../../tests/test_len01.py) |
| 真实配对、准确率翻转、成本、前沿和缺失 | [实测及停止报告](LEN01_REPORT.md) · [配对核对](PAIRING_CHECK.md) · [6 条实测和 138 条缺失](paired_rollouts_audit.csv) |
| CAL01 V0 主验证器及 V1 辅助接线 | [接线结果](VERIFIER_INTEGRATION_REPORT.md) · [schema](../../results/E001/dual_verification.schema.json) |
| 共同题级 Bootstrap 和配对覆盖 | [跨 G 报告](NESTED_ANALYSIS_REPORT.md) · [CPU 合成结果](synthetic_nested.json) |
| E001 资源情景及审批范围 | [最终候选](E001_FINAL_DESIGN_REVIEW.md) · [预算](resource_estimates.json) · [限制](LIMITATIONS.md) |
| 复现与文件校验 | [测试](pytest.log) · [数学核验](math_check.log) · [命令](reproduction_commands.md) · [清单](artifact_manifest.json) |
