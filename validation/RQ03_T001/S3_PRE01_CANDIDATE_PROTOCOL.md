# S3-PRE01 · 固定参考点 score 回放候选

状态为 PROPOSED_PENDING_PI。目标是在实际模型的固定小切空间中获取全路径 score，诊断正确性与成本方向对齐。S3 PRE01 未执行。模型为 E001 的 Qwen2.5-1.5B-Instruct 固定 revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。

## 已有输入核验

只读校验两个不可变文件的 SHA-256。23,040/23,040 条路径有可连接的输入前缀和原始续写 token，前缀与 90 个原始前缀记录逐个相符。180 个 A/B 批完整。21,117 条以原生 EOS 结束，923 条以 1024 上限结束；最大总长度 1,416 token。V0/V1 标签和模型 revision、解码参数均可恢复。原始文件没有存档逐 token logits 或完整路径 log-prob。Qwen 配置文件及原生 generation_config 的 SHA-256 均与冻结记录一致。实际采样由显式 GenerationConfig 覆盖原生参数，且 use_model_defaults=False。[只读核验](e001_replay_metadata.json) · [模型元数据](e001_model_metadata.json) · [历史采样实现](../../src/vpr/sampling.py)

## 拟议的方向与抽样

在冻结 A/B 子集和分析前，定义最后一个 qwen2 层的 self_attn.o_proj 权重矩阵作为唯一切空间载体。由固定种子 2026121033 生成两套 FP64 正交向量基，QR 对角符号固定。第 i 个方向为两个第 i 列向量的外积，前 16、32、64 个是同一个方向库的嵌套子集。审批时可附方向矩阵 SHA-256 与层映射；参数点与权重保持 E001 参考值。

资源候选抽样以固定前缀类型循环和题目 ID 哈希选两数据集各 6 个不同题，选组后只使用 A、B 各自前 8 个既有 rollout_id。参考 V0/V1 标签、长度和成本都不用于选择子集。拟使用 A 估计切空间 F、b、g，B 测导数、路径残差和局部度量。若未来检验 H3.2 的预测力，需另行冻结题级留出与响应定义。样本稀疏和无法估计的前缀保留。[资源抽样库存](candidate_replay_inventory.json)

## 完整序列得分及实现对照

路径 log-prob 为在已有前缀条件下，逐个原始续写 token 的处理后 log-prob 之和。一条以 EOS 终止的路径包括实际生成的 EOS 项；长度封顶不引入额外 token 或概率项。前缀只构成条件，padding 不计入成本或 log-prob。对同一冻结 Transformers 版本、实际数值精度和处理器，先做 teacher-forced 与逐步缓存回放的 logit/log-prob 一致性核验。若回放计算与历史采样数值行为有显著差异，应明确它估计的是哪一精度下的参考律。现有原始 token 已满足这两种回放的输入，不需要重新生成路径。[Transformers v4.57.6 采样源码](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py)

| 候选 | 输出与用途 |
| --- | --- |
| 选定矩阵的一次标量 VJP | 每条路径完整 log-prob 对选定矩阵求梯度，再与一套方向库收缩，重用 16/32/64 全部方向。可只保留方向分数 |
| JVP | 逐个或向量化方向直接得到路径导数，用小样本和 VJP 核对。成本与方向宽度有关 |
| 中心差分 | 对极小的预选 sentinel 路径和少量函数式方向校验，至少两档步长判别舍入与截断。需要单独批准模型扰动计算 |

参考点分数实现不需要优化器或持久权重变更。Fisher 以至多 64×64 的 score 外积累加。任何模型前向、反向、扰动及真实参数步长测试需要负责人单独批准。[资源估计](RESOURCE_ESTIMATES.md)
