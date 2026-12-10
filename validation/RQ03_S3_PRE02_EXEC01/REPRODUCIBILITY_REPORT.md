# 重复性与跨设备

**同卡重复 PASS**。两轮使用同一张物理 H20、驱动 595.71.05、PyTorch 2.13.0+cu130、CUDA 13.0、Transformers 4.57.6、相同随机种子与确定性配置，在两个独立进程中分别装载经核对的参考权重。Canonical 的 6,186 对全词表 FP32 logits 行 SHA-256 全部一致。三条计算路线的两轮目标 logp 最大绝对差均为 0，路径 logp 和差均为 0。[重复性明细](numerical_results.json) · [两轮权重与设置](reference_weight_manifest.json)

获批卡数为 1，未合并跨 GPU 样本。跨设备探针状态为 `NOT_APPLICABLE_SINGLE_APPROVED_DEVICE`；跨设备数值身份仍未建立。当前结果只证明预登记输入覆盖中的同设备重复性，shape 变体另见 [形状报告](CAUSAL_SHAPE_VALIDATION_REPORT.md)。
