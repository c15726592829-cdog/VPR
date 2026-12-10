# 独立数值与工程复核

执行源码保存三路各自的逐 token logp、路径和、canonical 行哈希和每步时耗。独立 CPU 程序以 `math.fsum`、排序分位数及稳定的 NumPy FP64 归一化复算，未调用 GPU 前向计算或其 probe 指标实现。37,116 条三路配对逐 token 差、96 个轮次×配对×路径的累计结果、48 项路径×方式同卡重复，以及 576 项全词表对照全部有分母和结论。

每项形状完整词表的原始数值仅留授权服务器。复算逐项用 baseline 的全词表数组核对已记载 canonical 行哈希，从原 E001 token 绑定恢复目标坐标，独立重算 p、q、两方向 KL、TV 和逐词表最大差，并与 GPU 计算核对。数值一致性校验用相对 $2\times10^{-9}$ 与绝对 $10^{-12}$，冻结科学门槛保持原值。[复算源码](../../research/S3_parameter_realizability/PRE02_EXEC01/verify.py) · [执行日志](independent_audit.log) · [受限制品哈希](raw_data_index.json)

复查两轮原始模型与数据资产标识、执行版本、发起资源记录、原始 BF16 数值提升后的 FP32 参数哈希及两轮设备侧起止完整性。输入安全条件和数值条件采用 fail-closed。由于 shape 门槛失败，VJP/JVP、FD 窗口及扰动恢复没有实验对象，审核表保留 NOT_RUN。跨设备在本次单卡资源下不适用。[计划分母](coverage.json) · [数值证据](numerical_results.json)

全量 CPU 回归日志为 152 项通过与 4 条警告。CFVO 小规模矩阵、概率测度、约束及有限差分核验通过。[测试日志](pytest.log) · [数学核验](math_check.log)
