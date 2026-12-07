# VPR-RQ01-LEN01-R1 审核目录

R1 将固定的 T1024 父轨迹与其确定性 T512 token 截面配对。原 LEN01 分叉记录及 PR #10 的证据保持原样。E001 保持 draft / NOT_RUN，人工盲审为 PENDING。

| 审核内容 | 文件 |
| --- | --- |
| 协议、实测结果及限制 | [PROTOCOL.md](PROTOCOL.md) · [REPORT.md](REPORT.md) · [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) · [LIMITATIONS.md](LIMITATIONS.md) |
| 逐截面与配对 | [paired_rollouts_audit.csv](paired_rollouts_audit.csv) · [pairing_summary.json](pairing_summary.json) · [题级 Bootstrap](question_clustered.json) |
| 自动判定、成本、触顶和前沿 | [accuracy_comparison.json](accuracy_comparison.json) · [truncation_summary.json](truncation_summary.json) · [cost_summary.json](cost_summary.json) · [frontier_summary.json](frontier_summary.json) |
| GPU 状况、E001 预算与环境 | [performance.json](performance.json) · [resource_estimates.json](resource_estimates.json) · [environment.json](environment.json) · [采样机制](sampling_audit.json) |
| 原始测试日志 | [Linux CPU](pytest.log) · [Windows CPU](windows_pytest.log) · [原 CFVO 数学](math_check.log) · [GPU](generation.log) · [跨 G 合成](synthetic_nested.json) |
| 文件、复现与原始数据索引 | [artifact_manifest.json](artifact_manifest.json) · [raw_data_index.json](raw_data_index.json) · [reproduction_commands.md](reproduction_commands.md) · [公开表复算](standalone_audit_check.log) |
