# EXEC01 独立阶段审批

| 阶段权限 | 请求范围 | 当前 |
| --- | --- | --- |
| MULTI_GPU_REFERENCE_AND_LOCAL_AD | 两张由现场资源选择的共享 H20，每卡至多 30 分钟。每卡 54 次固定 B1 前向、10 次 VJP、20 次 D8/D48 JVP，0 个生成 token | PENDING |
| G32_GENERATE | 双 Q 通过后，768 个固定坐标、最多 786,432 个新 token 与原位接续 | PENDING |
| G32_INDEPENDENT_REPLAY | 完整 A 后，B 重放全部位置，每卡两个 CPU 工作进程和最多四个在途包 | PENDING |
| G32_PRODUCTION_SCORE | A/B 全量一致后，全部实际位置通过原值闸门才反传和做 64 投影 | PENDING |
| DUAL_LABELS_AND_HUMAN_REVIEW | 已冻结 V0/V1 标签和盲审准备，真人裁决单列 | PENDING |
| FORMAL_FISHER_AND_H3 | 已校验 Score 与标签数据后，按冻结方案估计和评价 | PENDING |

真实执行申请的 A/B/C 累计候选上限 120 H20·h，Q 单列。每进程 allocator 24 GiB、启动空闲至少 32 GiB、共享空闲低于 4 GiB 停止，受限磁盘至少 20 GiB。启动前记录现场设备 UUID 摘要、驱动、获批时间窗口和逐阶段预算。可一次明确批准多个权限，执行仍受前置门槛约束。原 PILOT01 授权与前序 CPU 准备均未转换为本轮正式执行许可。
