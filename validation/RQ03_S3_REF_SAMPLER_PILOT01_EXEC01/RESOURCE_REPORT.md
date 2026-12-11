# 实测资源与吞吐

同一获批共享 H20。启动空闲门槛 32 GiB，共享停止线 4 GiB，allocator 24 GiB。各段按实际启动窗口计时，GPU 保留级别包含与 CPU 认证同步的时间。合计 0.3081 H20·h，批准上限 6.5 H20·h。[授权范围](approval_scope.json) · [数值归档](numerical_results.json)

| 阶段 | 外层秒 | PyTorch 峰值分配 GiB | 峰值保留 GiB | 最小已测空闲 GiB | 进程峰值 RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 词表认证 | 109.72 | 6.01 | 6.36 | 116.24 | 9.47 |
| C2 最小采样 | 281.17 | 5.84 | 5.98 | 126.51 | 9.47 |
| C3 独立回放 | 629.4 | 5.84 | 5.98 | 125.56 | 9.47 |
| C4 生产 Score | 89.02 | 7.33 | 8.12 | 131.24 | 11.03 |

C1 模型 1.8227 秒，H20 Q30 完整流水线 3.4007 秒，CPU 标量 Q30 14.1538 秒，单行 96 位参考 45.4284 秒。H20 Q30 时间含主机定点网格和数据传输。最长实测续写 251 token，最长已完整采样模型上下文 360 token。

| 阶段 | 实测段 | 秒 |
| --- | --- | ---: |
| sample | `canonical_forward_and_logp` | 32.523323 |
| sample | `certificate_total` | 206.436305 |
| sample | `certificate_Q30` | 162.01521 |
| sample | `certificate_FRACTION` | 44.42478 |
| replay | `canonical_forward_and_logp` | 32.270622 |
| replay | `certificate_total` | 557.025081 |
| replay | `certificate_Q30` | 512.192716 |
| replay | `certificate_FRACTION` | 44.836171 |
| score | `vjp_primal_and_record` | 38.258345 |
| score | `vjp_reverse` | 2.132879 |
| score | `64_direction_projection` | 1.97323 |
| score | `independent_cpu_projection` | 4.180557 |
| score | `jvp_local_check` | 1.004233 |

C2 平均端到端吞吐为 3.09 token/s，C3 为 1.37 位置/s，C4 为 10.13 位置/s。C1 最大实测有效前缀为 1210 token。受限索引覆盖 948 个文件、27,344,187 字节，远程元数据校验使用 SHA-256。[受限产物索引](raw_data_index.json)
