# S3-PRE02-EXEC01 执行报告

**STOPPED_REFERENCE_KERNEL_GATE_FAILED**。两轮各 16 条路径、每轮三种回放均完整执行，三路配对、同卡重复性及权重完整性通过。576 个形状干预中 572 个通过，4 个因词表总变差（TV）超限而失败。协议要求全部通过后才能进入参数 Score 阶段；本次 VJP、JVP、有限差分和 Fisher 均为 **NOT_RUN**。[执行状态](execution_status.json) · [形状报告](CAUSAL_SHAPE_VALIDATION_REPORT.md)

固定基线为 PR #21 的 `97ac4868c6c7b87f3d8b07c3681e899e1dbf8783`，GPU 源码提交为 `7c23f9805e6e0ad2ff967b6a7125c43c74fc8a39`。资产校验与输入锁定覆盖 Qwen2.5-1.5B-Instruct 固定 revision、tokenizer、模型、方向库、E001 数据和冻结路径。两轮均先以 BF16 加载同一权重来源，再逐值提升至 FP32；运行前后 GPU 参数哈希一致。实际 eager、TF32 关闭、FP32 模型、FP64 概率归约。[资产预检](preflight.json) · [权重证据](reference_weight_manifest.json)

获批资源为 1 张共享 H20、allocator 上限 24 GiB、启动空闲至少 32 GiB、运行空闲低于 4 GiB 停止、从启动起最多 4 小时。实际选用物理 5 号 H20-3e，启动选卡时空闲 125,493 MiB，负载 48%，有 1 个既有计算进程。轮 1 耗时 661.77 秒，轮 2 耗时 596.33 秒。外层作业墙钟 **21 分 05 秒**。最高 CUDA allocated **8.55 GiB**、reserved **23.83 GiB**，主机峰值 RSS 约 11.01 GiB。轮 1 实际磁盘写入 382,226,432 字节，轮 2 为 2,031,616 字节。两轮在同一 GPU 独立进程执行，资源线未触发。[批准记录](forward_authorization.json) · [设备库存](gpu_inventory.json) · [实测资源](gpu_resource_summary.json)

152 项 Linux CPU 回归通过，SciPy SLSQP 有 4 条 bounds clipping 警告。原 CFVO 数学核验通过，相关残差及有限差分最大记录约为 $4.72\times10^{-9}$。启动 GPU 前首次校验因源码中的冻结路径摘要转录错误而停止；从固定 Git blob 重新计算摘要后修正，随后纠正启动命令的环境变量占位符。两次停止均发生在 GPU 初始化前。实际前向只启动一次。[启动前测试](pytest.log) · [实际源码提交上的 CPU 复跑](cpu_executed_source.log) · [数学日志](math_check.log) · [初次预检错误](preflight_error.log) · [实际 GPU 日志](forward.log)

新模型生成请求、训练步数、梯度提取、参数扰动以及持久参数更新均为 0。研究结论限于本次测量，交独立科研审核。[独立复算](INDEPENDENT_VERIFICATION.md)
