# PRE01 审核意见与 CAL01 处置

审查基线为 PR #8 的 11faecca1183c37ca0add04eabf2821517b4209d，前置研究修订为 PR #7。ChatGPT 的 PRE01 结论为 ENGINEERING PASS。CAL01 回应任务所列科研审核重点，保留 PRE01 历史文件。

| 审核事项 | 处理与测试 | 证据 |
| --- | --- | --- |
| 原始路径、固定模型及四档前沿应独立核对 | 用完成记录与 Git 索引逐一哈希，检查 seed、终止与 token 总数；Brent 求根复算 | [原始索引](raw_data_index.json) · [数值核验](numerical_results.json) · [实现](../../experiments/CAL01/replay.py) |
| 25% V0 答案缺失或不可解析需独立校准 | 56 项盲包与原层权重一致；测试 CSV 导入、未决状态、双人分歧裁决、权重及标签隔离 | [盲审](CALIBRATION_REPORT.md) · [测试](../../tests/test_cal01.py) |
| 验证器口径和原标签要分离 | 固化 CAL01-V1.0 后跑 288 条，测试终答与中间数字隔离、歧义、历史标签不覆盖及配对支持 | [敏感性](VERIFIER_SENSITIVITY_REPORT.md) · [候选](../../experiments/CAL01/verifier.py) |
| 截断需分别识别并给长度敏感性设计 | 对数据集、题与前缀分层，比较全体和 EOS，拟定独立批准的配对设计 | [截断](TRUNCATION_REPORT.md) · [512/1024 方案](../../research/S1_path_frontier/E001_PROTOCOL_CANDIDATE_v2.md#生成长度决策) |
| B 上固定倾斜漂移及 2791/P2 | 独立推导有限支持展开与范围，核验真实成本、实际 KL、饱和与 ESS；测试局部、退化和饱和 | [KL 漂移](KL_DRIFT_ANALYSIS.md) · [逐前缀诊断](kl_drift_diagnostics.json) |
| 采样规模、题目隔离和 RQ02 保留 | 固定题集清单重读去重；嵌套测试检查 A/B 种子、固定顺序、G 相关性及估计目标 | [采样设计](sampling_design.json) · [统计协议](../../research/S1_path_frontier/E001_STATISTICAL_ANALYSIS_PLAN.md) |
| E001 资源、预算与断点 | 给出六种情景，运行器接入 PRE01 阶段请求账本，测试超预算和完成请求复用 | [预算](E001_DESIGN_REVIEW.md) · [运行器](../../experiments/E001/run.py) |
| 独立证据和剩余审批 | 保存完整 CPU 输出、失败重跑、数学残差、可复现命令、环境与哈希。人工 PENDING、正式 E001 NOT_RUN | [证据目录](README.md) · [限制](LIMITATIONS.md) · [项目状态](../../PROJECT_STATUS.md) |
