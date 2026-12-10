# 真实模型参考核验证计划 · NOT_RUN

## 固定样本与覆盖

使用 [脱敏冻结清单](engineering_paths.json) 的原 8 条哨兵和 8 条补充路径。补充分层仅使用数据集、续写长度与结束原因、prompt 长度和确定性哈希。每个数据集分别取短 EOS（1–128）、中 EOS（256–511）、长 EOS（768–1,023）；prompt 长度偏好依次为最短、最长和最短。固定 E001 只有 MATH 的 923 条达到 1,024 长度停止，另取不同题目的两条 MATH CAP，优先最短及最长 prompt，同长度按冻结身份哈希升序。未观测误差或正确性参与选样。清单共 14 条原生 EOS、2 条长度停止，prompt 长度 73–888，续写长度 57–1,024。

授权环境需重新把每条匿名身份与原始路径 token 及前缀索引连接，确认终止、有效槽、V0/V1 历史标签保持原值。检查模型及数据哈希、序列窗口和每条原始 token 质量。样本哈希错配或候选不齐即停止。

## 顺序与三路回放

两轮各用独立 Python 进程、相同固定模型、执行参数与随机状态，按清单顺序运行 canonical 前缀逐步、重置 cache 的标准 KV 回放、无 cache 的整段 TF。KV 先 prefill，再每次输入上一个目标 token，连续 cache position；TF 的目标 $t$ 取全路径中该 token 前一位置的 logits，使用 logits_to_keep=T，输入不包含最后目标 token。统一 FP64 log-normalizer，EOS 取实际原 token。不执行新 token 采样。

每轮对三个固定配对逐一报告有符号误差、MAE、RMSE、p50/p90/p95/p99、最大绝对误差、逐路径累计差、终止类型、位置及长度分层。误差阈值采用 [验收标准](../../research/S3_parameter_realizability/PRE02/ACCEPTANCE_CRITERIA.md)。逐条保存完整逐 token 差值及路径和。重复性同时比较条件概率、路径 logp、canonical 词表 logits 的有序全量行哈希。GPU 只接受固定输入；清单路径保留任何异常或中断。形状门槛和重复门槛触发时，Score 阶段停止在 NOT_RUN。

## 因果形状压力测试

每条路径以预测偏移 0、floor((T−1)/2)、T−1 为预登记比较点，在相同历史的最后有效坐标读取目标分布。按以下固定次序比较，每次以 canonical `[1,L]` 作参照。

1. 在该历史之后分别附加非 EOS token 15 或 16（相同新形状、不同后续内容）。
2. 使用交替 15/16 的确定性后缀，追加 16 或 64 位（不同 shape）。这里的 token 是构造的前向对照输入，目标历史和任务现有标签保持原样。
3. 同一历史 B=2 和 B=4 重复成批；再用其中一行作目标，其他行取同历史的截短副本，在有显式 mask 的公共张量内执行。
4. B=1 保持同样有效 token，用 ID 151643 做左、右 padding。目标张量长度取 $32\lceil L/32\rceil+32$、$32\lceil L/32\rceil+64$。有效位置仍从 0 累计，padding 位的 mask 为 0，在最后有效位置读出。若接口无法正确表达 mask 和位置，报告该预登记格 BLOCKED。

记录全词表 max logp 差、目标 logp 差、TV、两方向 KL、有效坐标与取值位置。阈值只适用于锁定的形状和运行环境。代表性量值、匿名来源、设备和应用栈同时归档。单条与批处理仅作测试对照。[参考测度](REFERENCE_MEASURE_SPEC.md) · [审批](APPROVAL_CHECKLIST.md)
