# 独立复算与权限证据

前置审核使用原 Git blob 与服务器原始词表数组，按独立 NumPy FP64 归一化计算所有 576 组 TV、KL 和 token logp，核对原 GPU 结果。路径配对、p99、累计差和重复性分别复算。历史失败保持不变。[原 EXEC01 复核](../RQ03_S3_PRE02_EXEC01/REVIEW01.md) · [576 项脱敏证据](historical_raw_review.json)

本轮原值探针以冻结历史位置的 canonical logits 行哈希独立复查。VJP/JVP 用逐 token 方向记录作独立 FP64 归约，使用同一冻结误差式逐项判定。有限差分由暂态正负路径和重算中心斜率，以阈值和相邻步长规则搜索有效窗口。独立 CPU 从冻结 safetensors 读取指定参数，先转 BF16 再提升 FP32，重建方向的 FP64 外积与 FP32 取整，在 CPU 独立产生实际 FP32 正负值和位级哈希，与各项 GPU 参数、变化坐标、中心相对偏差及恢复哈希比对。[复算程序](../../research/S3_parameter_realizability/PRE02_EXEC02/verify_score.py) · [独立审计日志](independent_audit.log)

理论适用性、限定参考核、Score、有限差分、采样器工程准备分别记录。归档数值只能支持已验证的台账与阈值。形状与所有梯度输出均不包含原始 prompt、续写 token 或模型权重。[原值证据](gpu/restricted_reference.json) · [数值结果](numerical_results.json)
