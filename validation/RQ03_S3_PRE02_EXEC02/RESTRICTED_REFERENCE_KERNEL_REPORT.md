# 限定单路径参考核

状态为 **CANONICAL_REFERENCE_VALIDATED_WITHIN_RESTRICTED_SCOPE**。固定 O1、O5、GSM8K/MATH 两条短 EOS 路径及两条 MATH 1,024-token 截断，按首、中、末目标取 18 个实际前缀。逐位置固定 B=1、不使用 padding 或 KV cache。直接无梯度前向、同卡再算、改变未输入后续串、启用梯度的函数式前向、VJP 原值以及四个 JVP 原值，共 9 类词表输出。检查针对全量 FP32 logits 字节哈希，并保留 FP64 logp 和词表 TV 的比较。[原值审计](gpu/restricted_reference.json)

完成 18/18 个位置，162 个词表输出精确匹配既有 EXEC01 canonical 哈希。两条截断路径的 EOS/长度边界、有效历史与方向库在输入预检中确认。源 BF16、提升的 FP32 及设备起止哈希由同一格式逐项核对。[权重证据](gpu/reference_weight_manifest.json) · [冻结输入](gpu/validated_inputs.json)

本轮只在一张卡完成全部工作包。EXEC01 归档卡与本轮卡之间的历史锚点匹配覆盖上述 18 个位置，不扩展为任意跨设备、批形状、替代算子或软件版本的身份保证。
