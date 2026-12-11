# CPU 核验与证据来源

固定提交的 31 个已登记证据文件重新按 SHA-256 核验，归档计数仍为 18 个锚点、854 个新 token、854 个回放、四条 64 维 Score 及 16 个 JVP 门槛。核对已记录权重指纹，未重新加载模型资产。[归档复算](pilot_review_recheck.json)

本轮独立标量/向量验证使用服务器现有 38 份受限样本。仅发布字节校验、汇总和耗时。受限 prompt、logits、种子与模型参数没有复制到 GitHub。CPU 断点和人工概率核测试覆盖了真实代码接口。首份 Windows 日志采集从 stdin 启动测试，子进程无法加载该入口。以正常文件入口重跑，34 项全部通过，保留初始日志。[初始日志](cpu_harness_initial_failure.log) · [最终日志](cpu_tests.log)
