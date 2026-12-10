# S3-PRE01 REVIEW01 · 固定归档独立复核

复核基线为 PR #19 的 `76035519a114bbb0b76852787a8ba96bfd1c5153`，原执行提交为 `3a8390359f50e3e3708e3284f6fe523847ce754f`。复核判定为 **原失败证据一致**。原 replay gate 维持 FAIL，AD 和 score 维持 NOT_RUN。[原报告](EXECUTION_REPORT.md) · [原协议](../../research/S3_parameter_realizability/PRE01/PROTOCOL.md)

## 样本、哈希和停止逻辑

按冻结库存独立重建 GSM8K、MATH 各两个前缀及 A 批序号 0、1，对照 E001 审核 CSV 逐条核验身份、前缀和续写长度、终止原因及 V0/V1。授权服务器上的只读复核进一步把 8 条记录和 90 个原前缀、23,040 条原续写明细关联，核对冻结解码、长度和 EOS 边界。实际重算 8 个模型资产文件（包括权重）及 2 个 E001 原始数据文件的 SHA-256，与冻结记载相同。方向库和候选库存哈希、原清单 21 个 Git blob 和服务器原目录 7 个证据文件的哈希一致。[原始资产只读复核](../RQ03_S3_PRE01_DIAG01/raw_audit.json) · [原归档](artifact_manifest.json)

执行代码从 `replay_gate` 获得 FAIL 后直接返回，`finally` 写入 `STOPPED_REPLAY_GATE_FAILED`。远端原目录状态、退出码和文件清单均已核验，AD、进度文件和 score 文件均未出现。日志退出码 0 对应受控停止。[原执行状态](execution.json) · [原运行日志](s3-pre01-remote.log)

## 数值复算

1,703 项误差均为有限非负值。最大逐 token 误差 0.2231593132019043 nat。总体 p99 0.1141275429725647 nat，使用排序后线性插值。162 项（9.51%）超过 0.02 nat；8/8 条的单条最大值超限。使用记录中的两个独立 FP32 路径和计算带符号的 TF−KV 差，取绝对值与每条门槛比较，超限为第 6、7 条。[独立复算全部数值](../RQ03_S3_PRE01_DIAG01/independent_verification.json)

$$
\left|\operatorname{sum}_{32}(\ell^{\rm TF})-\operatorname{sum}_{32}(\ell^{\rm KV})\right|
\quad \text{与}\quad \sum_t |\ell_t^{\rm TF}-\ell_t^{\rm KV}|
$$

前者对应原累计误差门槛，允许相反方向的误差抵消，同时含独立 FP32 求和舍入。后者是逐 token 绝对误差总和。例如第 1 条的两项分别约为 0.477 nat 和 2.15 nat。原记录只保存逐 token 绝对差，因此可以复算两项，却无法找回每个 token 的差值方向或从中独立重建两组原 logp 之和。[原逐条记录](replay_gate.json)

## 独立性与边界

原 `verify_evidence.py` 不调用 GPU、模型、`run.summarize_path` 或 NumPy 分位数，实现了对归档统计、身份和停止状态的独立复算。它依赖序列化的逐 token 绝对误差与路径概率和，所以其独立性限于证据与统计复算。此次审核另用标准库 Decimal、E001 审核 CSV、冻结 Git blob 和服务器原文件重新核验。历史逐步 logits 缺失。原 `kernel.json` 只确认配置的 SDPA 接口，原运行的具体 CUDA kernel 无独立历史 trace。[原复算程序](../../research/S3_parameter_realizability/PRE01/verify_evidence.py) · [本次独立复核程序](../../research/S3_parameter_realizability/PRE01_DIAG01/audit.py)
