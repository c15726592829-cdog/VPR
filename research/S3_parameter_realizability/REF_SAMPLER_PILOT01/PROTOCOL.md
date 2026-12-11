# VPR-S3-REF-SAMPLER-PILOT01 · 执行协议

固定基线为 `babddd8a3ba38814a392bdcf6c1f34e72d8c3df2`。EXEC02 补充审核为 **CONDITIONAL_PASS**，归档 R1 已关闭。EXEC01 batch 等价性失败、EXEC02 后验限定范围及 56 个 FD 单档超限保留原判定。PILOT01 的状态为 **CPU_PREPARATION_PENDING_SEPARATE_APPROVALS**。[补充审核](../../../validation/RQ03_S3_PRE02_EXEC02/REVIEW01_SUPPLEMENT.md)

## 不变的参考核

只用 B=1、有效 token 的真实前缀、无 padding、无 KV cache、FP32 eager、TF32 关闭和固定 FP64 归一化。模型、tokenizer、EOS 与 1,024-token 停止规则、BF16→FP32 权重、参数块和冻结方向库继承 PRE02。只有首次实际 EOS 或到达原长度上限才能终止完整样本。第 1,024 个 token 若为 EOS，按 EOS 归类。跨 GPU 数值身份须另行验证。本最小试验四段沿用 C1 实际批准的同一 H20 和驱动。[PRE02 参考测度](../../../validation/RQ03_S3_PRE02/REFERENCE_MEASURE_SPEC.md) · [机器可读冻结设计](design.json)

| 段 | 冻结分母与入口 | 下游必要证据 |
| --- | --- | --- |
| C0 CPU 准备 | 144 份历史 FD 归档、人工词表与故障注入 | R1 状态、单路径生产 Score 门槛和认证设计 |
| C1 真实词表认证 `certify` | EXEC02 固定的 18 个实际前缀，151,936 词全量；不追加 token | 历史锚点哈希、H20/独立 CPU 的整数区间逐值相同，指定 O5 首点有理数包络核验 |
| C2 最小采样 `sample` | O1 对应 GSM8K 前缀、O5 对应 MATH 前缀；每前缀独立 A/B 各 1 条，固定 O1.A0、O1.B0、O5.A0、O5.B0 顺序 | 4 条计划路径，至多 4,096 新 token；完整原 token、概率、随机位、证书、停止原因与恢复坐标 |
| C3 独立概率回放 `replay` | 新进程从已提交路径重建每个真实前缀，H20 运行固定模型，CPU 独立算整数证书并重放域随机位 | 每位置的证书、token、哈希、FP64 目标 logp、路径和、停止及前缀身份逐项核对 |
| C4 全 64 方向 `score` | 全部已回放位置，至少且仅一条真实 B=1 VJP 原值，每个实际位置一次反传和 64 个投影 | 每位置都过原值硬门槛，全部计划路径完整、所有 64 维有限；首末位置独立 CPU 投影及起止模型权重指纹一致 |

最小样本使用现有 E001 两个锚前缀，旧续写只用于工程探针。C2 以采样前另行承诺的 32 字节种子，经任务、前缀哈希、A/B 和序号分域，完整记录逐 token 位游标。结果只用于工程验证。V0 和 CAL01-V1.0 各自标记，待独立 CPU 标签步骤时应如实保留 PENDING，标签不改变 path、原值 gate 或分母。完整 V0/V1 自动标签及人工校准规则继续适用于后续正式数据方案。全量 token、词表、逐位置 Score 明细在授权服务器，公开 PR 只提交脱敏汇总和 SHA-256。B 批不参与选择方向、正式维度、阈值和阻尼。

## 生产 Score 强制停止

对于整个计划路径，先核对生成和独立回放的证据覆盖、顺序、目标 token、前缀摘要、词表 logits SHA-256 及 FP64 logp 字节。随后在**真正用于反传的那次** VJP 前向用 `has_aux=True` 取完整 FP32 logits 和 FP64 目标 logp。每个位置都要求词表字节哈希和 FP64 标量位模式与采样及独立回放一致。先校验，再调用已返回的反传闭包。仅在消费完全部位置、每个位置都有完整的方向 1–64、独立首末投影复核成立且起止权重一致时，输出完整生产 Score。任一缺失、原值失配、错误形状、非有限值或投影失配触发失败；保留脱敏位置和原因，当前失配位不反传，不执行后续位置，不提交任何部分路径作为生产 Score。Functional W₀ 与方向采用原 EXEC02 形式，64 维共享一次反传，以 FP64 投影及累加。方向外积仍按原约定先 FP64、一次舍入成 FP32；8 方向块只用于矩阵投影，模型输入保持 B=1。[门槛实现](primal_gate.py) · [VJP 适配](score_backend.py) · [PyTorch VJP 接口](https://docs.pytorch.org/docs/stable/generated/torch.func.vjp.html)

首末位置做 CPU 全 64 维独立投影，方向张量由锁定式 `U_i V_iᵀ` 重建，允许误差为绝对 1e−10 或相对 1e−8 的较大者。原 16 项 EXEC02 与九档 FD 的验收门槛历史不变，PILOT01 不重跑旧 GPU 实验。生产 Score 不在本轮自动执行，也不触发 Fisher 或训练。

[区间认证](CERTIFICATION_PROTOCOL.md) · [资源计划](../../../validation/RQ03_S3_REF_SAMPLER_PILOT01/RESOURCE_PLAN.md) · [审批清单](../../../validation/RQ03_S3_REF_SAMPLER_PILOT01/APPROVAL_CHECKLIST.md)
