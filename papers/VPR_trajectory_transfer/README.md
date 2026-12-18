# 成功轨迹的压缩收益能迁移到下一次推理吗？

2026-12-18 · **研究工作稿 v1，待独立审阅** · [九页中文 PDF](VPR.pdf) · [LaTeX 源文件](VPR.tex) · [研究思路与缺口](REVIEW.md) · [发表前审查](../../research/S3_parameter_realizability/PUBLICATION_REVIEW.md)

本稿使用 [#42 的固定数据版本](https://github.com/c15726592829-cdog/VPR/tree/936ceb785fe4f50500037e64d0b748d989629181/validation/RQ03_S3_GEOMETRY_E002_LLMVAR01)。预登记的受约束 KL 选路相对标准解题降低 token 成本，成功率不降的证据仍不足。工作稿把路径目标与实际可选动作分开，推导固定生成核下的双指标判据并给出反例。

以均匀混合作为参照，按同次结果赋权和评价节省 21.22 token，转到同题的另一次回答节省 2.16，差额 19.06。该检验、额外强度与低温配平对照都是**事后分析**。#42 留出题已参与发现，不得再次作为独立确认题。工作稿保持原始日期与原始证据边界。后续独立验证另建归档。无新模型训练或真人标注。

## 从仓库复算

在包含此目录的仓库根目录执行。原环境为 Python 3.12.16、NumPy 2.2.6。脚本读取公开的脱敏文件。数据已随前置提交纳入仓库，无需另外复制。

```bash
ROOT=$(pwd)
cd papers/VPR_trajectory_transfer
python -B diagnostic.py "$ROOT" > diagnostic_new.json
python -B check.py "$ROOT"
python -B fit_cost_check.py "$ROOT" > fit_cost_check_new.json
```

[主诊断](diagnostic.json)依次记录 V0、V1 和全路径费用，成本差使用策略减均匀先验，节省取负。[低温对照](fit_cost_check.json)使用低温减 KL。成功差在 JSON 中以比例存储。第二实现逐题核查 384 个题簇、3 档强度、27 组区间与八条回答的投影，见[日志](verification.log)。程序复算无法代替独立科学评审。

可在提供 SimSun、Microsoft YaHei、Arial、Consolas 与 Times New Roman 的环境使用 Tectonic 或 XeLaTeX 编译 VPR.tex。校验文件 [SHA256SUMS](SHA256SUMS) 基于 Git 字节，清单不含自身。
