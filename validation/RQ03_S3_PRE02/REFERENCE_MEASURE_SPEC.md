# S3 FP32 参考概率测度规范

冻结模型为 Qwen/Qwen2.5-1.5B-Instruct，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。模型资产和 tokenizer 使用锁定的本地快照及原 E001 校验清单。参考权重必须先取与 DIAG01 相同的 BF16 基础数值，再逐值提升为 FP32；禁止另外加载原始 FP32 checkpoint。校验方向库 SHA-256 `1753eb068a42b39feb8d232b5577ca3ed54c09086edd299b49e28b68ec4a8333`。[模型资产哈希](../RQ03_S3_PRE01_DIAG01/gpu_evidence/inputs.json) · [方向库](../RQ03_T001_SUPPLEMENT01/S3_PRE01_DIRECTION_BANK_MANIFEST.json)

## 参考条件调用

每次输入原样历史 token `[prompt, observed continuation prefix]`。固定 shape `[1,L]`，有效位置为 `0..L−1`，attention mask 为全 1；`position_ids` 与 `cache_position` 显式连续，`use_cache=False`，`logits_to_keep=1`。取最后有效位置的完整 logits。禁用滑窗、dropout、autocast 和 TF32，启用确定性算法，固定 eager、float32 matmul 最高精度和 :4096:8 cuBLAS workspace。当前候选运行栈为 PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 4.57.6。真实执行前锁定驱动、设备及完整数值配置，未经批准不得替换。对外报告用 FP64 稳定 log-sum-exp 与 FP64 路径求和。TF 和 KV 结果单独命名。相同历史而不同执行形状的比较见 [工程计划](REFERENCE_KERNEL_VALIDATION_PLAN.md)。

冻结 temperature=1、top-p=1、top-k=0、repetition penalty=1。全词表上无其他概率处理器或强制 EOS。原生 EOS 151645、151643 计入路径后停止；预算为 1,024 个新 token，无 EOS 的路径在预算处结束。同一 151643 可充当 padding，语义由有效长度与 mask 判定。上下文不足时报计划项不可执行，保持完整分母。

参数族在参考点的 logits 以实际 FP32 值为锚。方向 Score 对同一个归一化条件核的可微延拓求导。后续采样的条件权重也必须来自这些 logits；任何改变 logits 来源、固定温度、支持集、终止规则或归约契约的方案均需更新参考身份。[数学定义和归一化证明](../../research/S3_parameter_realizability/PRE02/THEORY.md)

## 采样质量与数值精度

新采样候选使用有证书的区间逆 CDF。在词表 ID 顺序上为 softmax 的累积分界提供定向上下界，随机单位区间中的均匀变量由已锁定、可复现的随机位流逐步细化。仅当位区间完整落入同一 token 的有证书分箱时提交选中值。可在 GPU 计算普通 FP64 候选和经过证明的快速界；界不能决策时，用固定任意精度库加精度，并在必要时消耗更多随机位。普通 FP64 的概率显示值和未经证明的界均无法代替认证。模型前向和批量数学优先在 GPU；小规模有向舍入复核可用 CPU。该机制目前是设计，待单独实现并验证后才可采样。

在理想独立无偏随机位和有效区间假设下，所得叶子概率正是上述归一化核，几乎处处可决策。实际固定种子的 PRNG 属于可重放的随机流实现，其独立随机流假设和版本须登记。在线记录实际 logits 所定义的 FP64 近似 logp、可复算的认证信息以及独立回放结果。预算中断时保留未决抽样与已消耗位，不以重新抽取替换。若今后提出固定网格、常规 multinomial 或其他不同采样法，须量化实际概率质量偏差，并重新审批对应的 Score 目标和推断口径。

[新采样和在线证据方案](NEW_SAMPLING_PROTOCOL.md)
