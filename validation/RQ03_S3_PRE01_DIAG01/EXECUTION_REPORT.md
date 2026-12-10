# DIAG01 执行报告

**根因状态为 `ROOT_CAUSE_PARTIALLY_IDENTIFIED`。** 原 BF16 SDPA 失败定性复现。两条 attention 路径均显示，同源 BF16 权重提升至 FP32 后，两种回放的误差大幅下降；在 BF16 下切换 eager 后，跨方式差异仍存在。已完成两轮、四个配置、每轮 8 条路径的回放，以及四格的逐层定位和 kernel 采样。[根因判定](ROOT_CAUSE_ANALYSIS.md) · [原失败的独立审核](../RQ03_S3_PRE01/REVIEW01.md)

| 配置 | 两轮 TF–KV p99 绝对差（nat） | 两轮累计路径超限 | 原门槛 | 运行秒数 | PyTorch 峰值保留 GiB |
| --- | --- | --- | --- | ---: | ---: |
| D0 BF16 SDPA | 0.112012 / 0.109229 | 2/8、1/8 | FAIL / FAIL | 80.32 | 4.12 |
| D1 FP32 SDPA | 0.00002634 / 0.00002634 | 0/8、0/8 | PASS / PASS | 78.45 | 6.94 |
| D2 BF16 eager | 0.108792 / 0.108792 | 1/8、1/8 | FAIL / FAIL | 93.56 | 4.12 |
| D3 FP32 eager | 0.00002703 / 0.00002703 | 0/8、0/8 | PASS / PASS | 84.92 | 6.95 |

每轮检查 1,703 个已观察 token，四格两轮共 13,624 个 TF–KV 误差记录。GPU 进程整段耗时 342.53 秒，包含输入和权重校验。使用一张共享 NVIDIA H20-3e（物理 6 号）。启动选卡时可用 108,127 MiB，负载 47%，记录到一个既有计算进程。诊断按独立批准的总时间 20 分钟、24 GiB allocator 上限、启动至少 32 GiB 的条件运行，达到 4 GiB 共享空闲停止线时的检查按冻结规则执行。本次无资源中止。运行环境为 PyTorch 2.13.0+cu130、Transformers 4.57.6、CUDA 13.0，TF32 关闭。[设备库存](gpu_inventory.json) · [资源与指标](numerical_results.json) · [运行状态](gpu_evidence/execution.json)

CPU 在屏蔽 CUDA 的情况下通过 26 项测试，包含原入口的首尾索引、人工因果模型、无 checkpoint 的极小随机 Qwen、原生 KV cache、位置和 mask、逐层探针以及关联回归。首次测试中一个合成输入恰好让正确与错误偏移得到相同概率，替换该合成输入后，冻结 GPU 执行提交上的测试全通过。[最终日志](pytest.log) · [初次测试日志](pytest-first-attempt.log) · [独立复算](independent_verification.json)

GPU 复算确认 24 个预登记词表条件分布比较位置。新生成请求、训练步数、参数扰动和梯度提取均为 0，score 和 Fisher 均为 NOT_RUN。诊断比较门槛的 PASS 不会改写原 PR #19 的 FAIL 或启动下游阶段。[逐层与局部分布](layerwise_error_summary.json) · [Kernel 库存](kernel_inventory.json)

协议独立冻结提交为 `ca1dbcee699b30040dbff989d7430e4a9d2c4e2b`，真实执行提交为 `4d4fe35636ebabb1bbd9d06c1b76ff198db25b65`。新增 GPU 诊断源码、启动脚本及设计与提交字节完全一致。部署包内沿用的三个历史 Python 源文件与 Git 内容只差 CRLF/LF。CPU 与 GPU 证据经校验后归档。本报告等待独立科研复查。[复现命令](reproduction_commands.md) · [执行源码核对](executed_source_verification.json) · [证据清单](artifact_manifest.json)
