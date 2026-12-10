# S3-PRE01 回放执行报告

执行状态为 **STOPPED_REPLAY_GATE_FAILED**，等待独立审核。研究负责人批准使用一张共享 H20；8 条预登记哨兵路径均完成两种回放。逐 token 最大差、全体 token 差值 p99、逐路径累计差三项门槛均未通过。按协议停止，AD 检查和 score 提取均为 **NOT_RUN**。模型新生成请求为 0，训练步数为 0，有限差分未执行。[冻结执行协议](../../research/S3_parameter_realizability/PRE01/PROTOCOL.md) · [执行状态](execution.json)

## 输入与比较方法

输入为 E001 `e001-g128-001` 既有前缀与续写 token。校验源数据、固定 Qwen2.5-1.5B-Instruct 模型资产和方向库 SHA-256。模型 revision 为 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。192 条已选路径是后续 score 阶段的计划分母，本轮只回放其中预先指定的 8 条哨兵路径。计算使用 BF16 前向和 FP32 log-softmax、路径求和，比较整段 teacher-forced 和原生 DynamicCache 逐 token 回放在同一组已观察续写 token 上的对数概率。执行源码提交为 `3a8390359f50e3e3708e3284f6fe523847ce754f`，基线为补做 PR #18 的 `c0957828c1c5069e4b87318d880c9c9e1c568fe6`。[输入与校验值](inputs.json) · [实际计算配置](kernel.json)

## 回放结果

| 门槛 | 预登记限制 | 实测 |
| --- | --- | --- |
| 单条路径 token 最大绝对差 | ≤ 0.02 nat | 8/8 条超限，全局最大 0.223159 nat |
| 全部 token 绝对差 p99 | ≤ 0.01 nat | 0.114128 nat，覆盖 1,703 个 token |
| 单条路径累计 logp 绝对差 | ≤ 0.05 + 0.002T nat | 2/8 条超限 |

序号沿用实际执行顺序。162 个 token 的绝对差超过 0.02 nat。

| 哨兵 | 续写 token 数 T | 最大 token 绝对差（nat） | 累计绝对差（nat） | 该条累计差上限（nat） | 累计差门槛 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 310 | 0.196154 | 0.476841 | 0.670 | PASS |
| 2 | 429 | 0.199033 | 0.423302 | 0.908 | PASS |
| 3 | 183 | 0.184493 | 0.102016 | 0.416 | PASS |
| 4 | 174 | 0.162907 | 0.179804 | 0.398 | PASS |
| 5 | 145 | 0.114154 | 0.238848 | 0.340 | PASS |
| 6 | 178 | 0.123712 | 0.564384 | 0.406 | FAIL |
| 7 | 107 | 0.223159 | 0.343367 | 0.264 | FAIL |
| 8 | 177 | 0.199475 | 0.257385 | 0.404 | PASS |

脱敏证据保留逐 token 绝对误差、逐路径累计值和哈希化样本标识。归档后通过 CPU 独立复算确认八条哨兵身份、门槛、p99 和下游停止状态。E001 历史冻结结果保持原样。[误差明细](replay_gate.json) · [独立复算](independent_verification.json)

## 资源与限制

在 model196 的共享 H20-3e 物理 5 号卡执行。选择时空闲显存 125,493 MiB（约 122.55 GiB），本进程 PyTorch allocator 上限为 24 GiB。程序从输入校验到写入执行状态耗时 54.35 秒，PyTorch 峰值分配 3.51 GiB，峰值保留 4.10 GiB。环境为 PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 4.57.6，实际 attention 实现为 SDPA。退出码 0 表示程序按门槛受控退出。日志保留一条 `torch_dtype` 弃用警告。相关 CPU 回归测试 18 项通过。[设备快照](gpu_inventory.csv) · [运行环境](runtime.json) · [GPU 日志](s3-pre01-remote.log) · [CPU 测试日志](s3-pre01-cpu-smoke.log)

该结果记录两种回放在固定执行配置下的差异。差异成因及与 E001 原始采样时逐步 logits 的数值关系仍待验证。JVP/VJP 一致性、192 条路径的 score 及后续投影诊断均缺少本次实测结果。[复算与复现命令](reproduction_commands.md)
