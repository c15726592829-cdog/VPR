# EXEC01 REVIEW01 · 独立科学审核

固定审核归档 `b9bf27f34d74419029fcd456be9bc25b19a20084`，实际运行 `7c23f9805e6e0ad2ff967b6a7125c43c74fc8a39`。固定 Git 对象和原服务器证据复算相符。37,116 个逐 token 差、96 个逐路径配对累计、48 项同卡重复与 6,186 对 canonical logits 哈希全部复算。复核了原资产、权重、GPU 两轮运行记录和停止状态。[公共证据复算](../RQ03_S3_PRE02_EXEC02/historical_public_review.json)

在授权服务器上按原词表数据独立计算归一化权重和两个方向的 KL、TV 与逐 token logp 差，逐项核对 576 项 shape 结果。192 项未来内容或长度、96 项左 padding、96 项右 padding 均通过；192 项 batch 对照中 188 项通过，4 项失败。四项均为 O5、零基偏移 144、234 个有效历史 token。B2 等长与变长 TV 均约 1.72712e−5，B4 等长与变长均约 2.09162e−5。原门槛 1e−5 保留。单路径、其余未来 token、后续长度、padding 对照及其余 batch 对照均与原记录相符。[受限词表的脱敏复算](../RQ03_S3_PRE02_EXEC02/historical_raw_review.json)

原 EXEC01 的整体判定保持 **STOPPED_REFERENCE_KERNEL_GATE_FAILED**。批处理等价性为 **BATCH_EQUIVALENCE_FAILED**，历史 Score、有限差分及 Fisher 均为 NOT_RUN。原模型权重在两个 H20 进程中起止哈希相同，独立复算代码未调用原 shape 指标函数。受限数组保留于授权服务器。[原执行结果](EXECUTION_REPORT.md) · [原形状报告](CAUSAL_SHAPE_VALIDATION_REPORT.md)
