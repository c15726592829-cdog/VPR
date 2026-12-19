# E003 · 高效推理信号的跨生成复验

**AB_SEALED · CD_NOT_RUN · 主判定 PENDING**。本页为阶段性封存，独立复验结果尚未产生。运行 `e003-reproducibility-001`。依赖 #42，研究版本见 #43。两模型、两面板均完成后才计算预登记联合判据。

| 审查项 | 固定证据 |
|---|---|
| 研究假设与发现数据 | [论文工作稿](https://github.com/c15726592829-cdog/VPR/blob/c532c415a03cf5eeebb82246b91220be52febd64/papers/VPR_trajectory_transfer/VPR.pdf) · [研究思路](../../research/S3_parameter_realizability/PUBLICATION_REVIEW.md) |
| 预登记 | [协议](https://github.com/c15726592829-cdog/VPR/blob/7e83ab12c952b36d5ee77d8e51124b0c48fe407c/research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/PROTOCOL.md) · [计划](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/design.json) |
| 固定执行 | [d149a5fc48f75475001652561767cc0916a77be2](https://github.com/c15726592829-cdog/VPR/tree/d149a5fc48f75475001652561767cc0916a77be2/research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY) · [环境与资产指纹](export/preflight.json) |
| 统计方法 | [8185e9aa58aaebf81c885c16891966a89e229ae7](https://github.com/c15726592829-cdog/VPR/tree/8185e9aa58aaebf81c885c16891966a89e229ae7/research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY) · [双实现检查](logs/ab_check.log) |
| 首轮承诺 | [0e752751ce500fb5b2b865d33227c81fc940083e](https://github.com/c15726592829-cdog/VPR/tree/0e752751ce500fb5b2b865d33227c81fc940083e/validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY/export) · [封存摘要与初检记录](AB_SEAL.md) |
| 逐题证据 | [512 题身份](export/roster.json) · [8,192 条 AB](export/AB.json) · [1,024 份预测](export/predictions.json) |
| 复核 | [复算命令](REPRODUCE.md) · [完整测试](logs/pytest_full.log) · [CFVO](logs/math_check.log) · [历史证据检查](logs/historical.log) |

承诺只含题目身份、长度、自动判分、测量和指纹。模型文件、原始题目与回答、token 序列和答案留在受限环境。不训练模型，不使用真人标签。所有作答方式均含成功、失败和截断。这里的检验不衡量参数更新收益。
