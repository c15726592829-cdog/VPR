# PRE02 审批清单

| 权限 | 当前状态 | 启动所需证据 |
| --- | --- | --- |
| 固定归档只读审计、元数据选样与设计 | COMPLETE | 本 PR |
| 真实模型前向与形状验证 | PENDING_APPROVAL / NOT_RUN | 负责人批准本阶段方法、GPU 数、资源窗口与时间显存上限 |
| 真实模型梯度 VJP/JVP | PENDING_APPROVAL / NOT_RUN | Task 3 PASS、冻结 Score 口径、单独梯度和资源批准 |
| 有限差分临时参数扰动 | PENDING_APPROVAL / NOT_RUN | Task 3 PASS、梯度及函数式扰动权限明确、步长和恢复校验冻结 |
| 新参考数据采样与在线概率记录 | PENDING_APPROVAL / NOT_RUN | 参考和 Score 验收，采样器证书及实现审核，G、随机流、审计、资源单独冻结批准 |
| 几何估计 | NOT_RUN | 已验收的参考核/Score，已获批并完成的新数据和独立 A/B 可用 |
| 真实模型训练、参数优化 | OUT_OF_SCOPE / NOT_RUN | 另立研究任务和审批 |

PR #19 的回放 FAIL 与 PR #20 的部分根因判定保留。先前批准的 DIAG01 GPU 资源适用于其自身。相同 checkpoint 并不自动继承前向、梯度、扰动或采样权限。执行证据中分别记录批准对象、审批记录、时间窗、配置哈希、预算和实际执行 SHA。
