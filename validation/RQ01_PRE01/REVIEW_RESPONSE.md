# PRE01 独立二审回应

REV01 的独立二审为 CONDITIONAL PASS，本分支依赖已审核提交 7088ac121f457bd662bbf8710ffaa9d536814bda。负责人已同意 PRE01 和单卡共享，未授权合并或启动正式 E001。

| 审核及准备项 | 处理及证据 |
| --- | --- |
| 非根前缀盲审上下文 | 按精确 P0 token 边界分离聊天提示、预生成助手文本和本次后缀，联合解码完整助手答复。[恢复实现](../../src/vpr/assistant_context.py) · [完整测试](pytest.log) |
| 主判分独立保持 | 只用后缀决定主标签，额外保存完整助手答复的诊断；跨界终答测试覆盖标签分歧。[校准协议](../../research/S1_path_frontier/VERIFIER_CALIBRATION_PROTOCOL.md) · [PRE01 流程](../../experiments/PRE01/run.py) |
| 采样独立与工程预算 | 配置、执行授权和数据目录隔离。最小检查通过后执行计划采样，逐请求持久化预约，无自动重试。[配置](../../experiments/PRE01/config.yaml) · [请求账本](../../experiments/PRE01/budget.py) |
| 两种前沿与六题分母 | 继续复用 REV01 的独立估计目标和覆盖率统计，正式门槛只作诊断。六题结果用于工程描述。[分析代码](../../experiments/PRE01/reporting.py) |
| 模型、数据与计算资源 | 固定公开制品及哈希，服务器共享 GPU 0 为所选设备，限制 PyTorch allocator 为 8 GiB。[部署命令](deployment_commands.md) · [环境核验](environment.json) · [实际状态](smoke_test_summary.json) |

[当前运行及验收状态](../../research/S1_path_frontier/PRE01_REPORT.md) · [审核索引](README.md)
