# 六项分段执行审批

| 权限 | 资源和工作边界 | 推进条件 | 状态 |
| --- | --- | --- | --- |
| `MULTI_GPU_REFERENCE_AND_LOCAL_AD` | 候选两张共享 H20，每卡 30 分钟。每设备最多 54 次 B1 前向、10 个实际 VJP 位置和 20 个 D8/D48 局部 JVP。0 生成 | CPU 证据、固定执行提交及所选设备身份 | PENDING |
| `G32_GENERATE` | 768 路径，786,432 新 token 上限，纳入三段共 120 H20·h 候选 | Q 合格、公开哈希承诺、固定设备映射和资源时窗 | PENDING |
| `G32_INDEPENDENT_REPLAY` | 对已有位置用同一 B1 数值核独立重放，CPU 独立证明工作队列每卡两个进程四项在途 | 全部 G32 采样回执和原位路径身份 | PENDING |
| `G32_PRODUCTION_SCORE` | 对实际位置完成原值门槛、VJP 反传及全部 64 方向。0 新生成与扰动 | 全部采样和回放证书匹配 | PENDING |
| `DUAL_LABELS_AND_HUMAN_REVIEW` | 原 V0/V1 的 CPU 贴标和独立盲审准备。人工裁决由真人独立提交 | 数据身份验证和预登记标签协议 | PENDING |
| `FORMAL_FISHER_AND_H3` | 独立权限。固定 G32，严格 A 拟合和 B 评价 | Score 和标签验收、锁定统计规则 | PENDING |

候选单进程 allocator 24 GiB，启动空闲不少于 32 GiB，运行低于 4 GiB 停止。正式受限磁盘至少 20 GiB。选择设备时现场查库存、当前负载和现有计算进程数量。候选总量 120 H20·h 为 G32 生成、回放和 Score 共享预算，资格验证有单列时限。可一次回复分别批准，权限文件须记录范围、SHA、设备组、GPU 秒数及有效时窗。G64/G128 等另行批准。[资源摘要](resource_summary.json) · [执行入口](reproduction_commands.md)
