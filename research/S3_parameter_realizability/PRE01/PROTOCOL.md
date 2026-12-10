# S3-PRE01 固定参考点回放执行记录

负责人批准选择一张显存充足的共享 H20，执行现有路径的回放一致性和条件触发的 score 提取。继承 [候选协议 v2](../../../validation/RQ03_T001_SUPPLEMENT01/S3_PRE01_CANDIDATE_PROTOCOL_v2.md)，本轮上限为单卡、24 GiB PyTorch 进程 allocator、20 分钟 GPU 运行时。启动前至少保留 32 GiB 可用，运行中若共享空闲低于 4 GiB 或超限则保存状态并停止。先读取实时显存，执行仅占一张物理卡。

使用同一已冻结的 Qwen 权重、tokenizer、BF16 模型、原版本 4.57.6 的模型默认 attention 实现及实际 E001 的恒等概率变换。对首段 prompt 输入完整原始前缀，续写固定取自原始 token。teacher-forced 指一次前向，cache replay 指带原生 DynamicCache 的逐 token 前向；均用显式连续位置、无 padding 和 FP32 log-softmax、FP32 路径求和。EOS 真实保留。每数据集按库存选前两个前缀，每前缀取 A 的序号 0、1；共 8 个 sentinel。预先固定门槛为逐路径 token 最大差 ≤0.02 nat、全体绝对差 p99 ≤0.01 nat、每条路径总差 ≤0.05+0.002T nat。八条齐备且均通过才可进入 AD；科学门槛失败后保留证据，不更改精度、后端或容差重试。

AD 条件触发时，使用 teacher-forced 路径定义 \(q_{\rm replay}\)。在原值的 FP32 自变量处用可微转换进入 BF16 权重和 BF16 计算，主模型其他参数冻结。使用同一个前向求 VJP 及方向 1、16 的独立前向模式 JVP。按 v2 容差验证后才采集 192 条路径的 score，FP64 低维投影。全部计算均在参考点，不修改权重；有限差分扰动未获单独批准。

GitHub 仅归档脱敏统计、模型/代码/输入哈希、日志和可能取得的匿名方向导数。不提交原 prompt、续写、逐 token ID、模型权重或账号路径。若门槛未通过，score 标为 NOT_RUN；既有 E001 和候选 v2 不覆盖。
