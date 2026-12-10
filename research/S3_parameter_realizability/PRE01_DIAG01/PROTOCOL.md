# DIAG01 冻结诊断协议

基线为 PR #19 的 `76035519a114bbb0b76852787a8ba96bfd1c5153`；原执行源码为 `3a8390359f50e3e3708e3284f6fe523847ce754f`。本任务优先独立核验原证据、用 CPU 检查概率索引与因果掩码，再执行获单独批准的 H20 诊断。既有分支、结果、模型 revision、样本、标签和原门槛照存。

## 实验顺序与资源

按 D0 BF16/SDPA、D1 FP32/SDPA、D2 BF16/eager、D3 FP32/eager 固定顺序执行。每个条件从同一经哈希校验的本地快照加载同一 BF16 参考权重。D1/D3 将 BF16 参数原值提升为 FP32 后再送入 GPU，关闭 TF32。全部 eval、inference mode、dropout 关闭。显式记录后端、确定性设置和实际 profiler 事件。严格保留请求 0、训练 0、参数扰动 0、梯度 0。使用一张共享 H20，结合设备列表、可用数、占用进程数、实时负载检查。启动最低空闲 32 GiB，运行低于 4 GiB 停止，allocator 上限 24 GiB，GPU 总时限 1,200 秒。资源或配置失败记 BLOCKED 并保留已完成的证据，不切换配置、不扩大预算。

每个条件先对原 8 条路径依照基线顺序完整执行两轮，轮内逐路径 TF 后 KV，均无钩子，使用新 cache。再在哨兵 1、5 上使用 TF 和 KV 比较预设的三个续写位置，偏移为 0、floor((T−1)/2) 和 T−1。TF 一次按原长度计算；KV 仍从原 prompt prefill 开始。最后对哨兵 1 的 TF 全前向、KV prefill 和首步 decode 单独采集 profiler kernel，profile 结果不进入数值重复性统计。每个配置先写结果再清理模型。记录逐配置时长、CUDA 峰值分配和保留量以及启动、结束显存。

## 指标与层级

逐 token 差定义为 `Δ=logp(TF)−logp(KV)`。FP32 log-softmax 和两端各自 FP32 路径和保持基线一致，另用 FP64 对逐 token 差求和，明确报告累计舍入差。对差值报告有符号均值、MAE、RMSE、绝对差分位数 p50/p90/p95/p99、最大值和超限比例。单路径保存按位置对齐的差值及累计有符号差、累计绝对差，比较头、中、尾与路径长度。TF–TF、KV–KV 和 TF–KV 使用同一统计定义。按相同样本计算配置对之间的差异。阈值仍为每路径逐 token 最大差 ≤0.02 nat、整体 p99 ≤0.01 nat、每路径累计差 ≤0.05+0.002T nat。

两条定位路径比较 embedding、attention 输入、未旋转 Q/K/V、实际 RoPE cos/sin 与旋转后 Q/K、缓存 key/value 与 TF 同一位置及其可见历史槽、attention 输出、两个残差连接、两次层内 RMSNorm、MLP、最终 RMSNorm、最后 hidden state、全词表 logits 和选中 token logp。每个组件保存 RMS 绝对差、归一化 RMSE 和最大绝对差。归一化用 TF/KV 较大 RMS，分母最小为 1e−12。首个归一化 RMSE ≥0.001 的站点定义为首次显著差异；至少翻倍且跨入该量级的站点记录为跳变。组件因装置限制未取得时记明原因。只保存统计量。

在相同定位点用 FP32 概率对数计算归一化条件概率，再以 FP64 汇总两个方向的局部 KL 及 TV；记录归一化残差。固定路径的概率比仅在支撑和停止规则一致时解释为两套回放对该路径的密度比。复算使用两端逐 token logp 的 FP64 差值之和。局部 KL 与固定哨兵概率比均无权替代完整路径分布 KL。

[D0–D3 机器可读方案](design.json) · [判定标准](ACCEPTANCE_CRITERIA.md) · [预登记假设](HYPOTHESES.md)
