# REV01 审核回应

基准为 c8366150de416894770a2b8528c3de0b4ce892a3。当前状态为工程修订完成，独立复审和研究负责人批准 PENDING。真实 E001 采样为 NOT_RUN。

| 初审条目 | 原因及修订 | 实现与验证 | 限制 |
| --- | --- | --- | --- |
| REV-A01 · 统计选择偏差 | 原报告由质量通过组主导。现为两个估计目标分别记录计划、构造、采样完成、前沿及相对收益可估计、质量通过和达标。报告三种达标分母、分层、排除原因和筛前筛后分布。双批二项覆盖用精确有限和交叉核对 | [coverage.py](../../experiments/E001/coverage.py) · [estimate_frontier.py](../../experiments/E001/estimate_frontier.py) · [统计测试](../../tests/test_rev01_analysis.py) · [数值结果](numerical_results.json) · [带缺失的合成结果](synthetic_test_summary.json) | 不可估计仍未知。计数曲线不计 ESS、KL、验证器误差和无法构造 |
| REV-A02 · 独立验证的估计目标 | Analysis A 固定 A 的 $u_A$，报告实际 KL 漂移、收益差、ESS 和条件区间。Analysis B 在 B 上独立求同预算经验前沿，记录 A/B 差，饱和时按精确最小支持计算 ESS | [估计代码](../../experiments/E001/estimate_frontier.py) · [权重测试](../../tests/test_weighting.py) · [两套分析隔离测试](../../tests/test_rev01_analysis.py) · [逐条合成样例](synthetic_sample.json) | 两批均为参考策略样本，自归一化估计会受样本支持与样本量影响 |
| REV-A03 · 验证器校准 | 箱式主判分规则保留。另建互斥分层、盲审队列、抽样纳入概率与权重、人工标注 schema 和裁决规范 | [校准协议](../../research/S1_path_frontier/VERIFIER_CALIBRATION_PROTOCOL.md) · [采样代码](../../experiments/E001/calibrate_verifier.py) · [抽样和 schema 测试](../../tests/test_verifier_calibration.py) · [未标注合成样例](synthetic_sample.json) | 真实人工标签、误判率和长度相关性 PENDING |
| REV-A04 · 猜想和指标 | H1.1 对照幅度、尾部质量与覆盖。H1.2 按题交叉验证，分别预测两种 B 目标和两种收益单位。H1.3 由 A 的相对差定向，B 同预算相对前沿为主，另报方向、区间、平局和排除原因 | [分析代码](../../experiments/E001/analyze_results.py) · [配对与合成测试](../../tests/test_rev01_analysis.py) · [猜想](../../research/S1_path_frontier/HYPOTHESES.md) · [协议](../../research/S1_path_frontier/PROTOCOL.md) · [验收](../../research/S1_path_frontier/ACCEPTANCE.md) | 题级稀疏、缺失和权重偏差会限制推论，配对无法识别前缀内容的因果作用 |
| KL 一阶和二阶导数 | 从指数族矩关系与反函数法则复核内部斜率和负曲率，明确端点和方差退化 | [独立证明](../../research/S1_path_frontier/THEORY_REVIEW.md) · [导数测试](../../tests/test_rev01_math.py) · [残差及阈值](numerical_results.json) | 数学推论限定在有限支持非退化内部，数值检查使用合成分布 |
| model196 环境与资源 | 只读采集 GPU 瞬时占用、驱动、依赖、权限、存储、公共固定资源的 HEAD 响应。制定独立 CUDA 环境和离线路径 | [脱敏环境](environment.json) · [只读脚本](server_readonly_probe.sh) · [部署准备](../../research/S1_path_frontier/SERVER_READINESS.md) | HF 资源 HEAD 超时。服务器依赖、固定权重、GPU 可运行性及资源排期 PENDING |
| 回归及取证 | 保留原始 CFVO 脚本及基线测试。修订测试含空前缀、低成功、固定参数隔离、同预算、导数、校准和端到端合成 | [基线日志](baseline_pytest.log) · [完整测试日志](pytest.log) · [原数学日志](math_check.log) · [命令](reproduction_commands.md) · [校验与提交](artifact_manifest.json) | 独立二审及负责人批准 PENDING，合成资料限程序验证 |

基线 32 项通过。修订 49 项通过，4 项 SciPy SLSQP 试探步回截警告沿用原测试并完整保留。手工复核标签和正式结果由后续批准的运行产生。[剩余限制](LIMITATIONS.md)
