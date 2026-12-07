# 验证器与盲审准备

二审发现 P1/P2 的评审队列缺了已生成的助手推理。现在通过 P0 的精确 token ID 量出聊天提示边界，再提取 64 个助手前缀 token。后缀单独计算生成成本；完整助手回复只联合解码一次，避免前缀重复或跨边界解析错误。真实队列和受限连接表分别保存在服务器项目区，GitHub 保存允许审核的部分样例及统计。

独立 CPU 测试覆盖跨边界 boxed 终答、非根 token 数量、盲审字段隔离和 Linux Math-Verify 超时。自动主标签仍从后缀取得，完整回复判定属于辅助诊断。人工标注为 PENDING，假阳性率、假阴性率及长度相关误判尚未以独立人工标签估计。[校准协议](../../research/S1_path_frontier/VERIFIER_CALIBRATION_PROTOCOL.md) · [测试日志](server_pytest.log)
