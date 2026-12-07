# RQ01 相关工作与原创性边界

核对日期 2026-12-07。下表比较原文中的数学问题、实验对象与 VPR 的计划。检索为定向核验，原创性结论待 S1-T02 正式审查。

| 原始来源 | 与 RQ01 的关系 |
| --- | --- |
| [Learning to Reason Efficiently with Discounted Reinforcement Learning](https://arxiv.org/html/2510.23486v1) | 在受限策略类中分析正确性优先再缩短成功推理的目标，并用折扣 RL 学习简洁推理。正确性优先、短成功路径与成本权衡已有先例。RQ01 固定模型，估计相对当前参考成功分布的局部变化空间。 |
| [DRPO: Efficient Reasoning via Decoupled Reward Policy Optimization](https://arxiv.org/html/2510.04474v1) | 原文优化正样本的 KL 正则扰动分布并给出闭式解，其指数形式在偏好为负成本时与成功条件倾斜直接重合。Gibbs 分布、闭式权重和正组重加权本身已有先例。待核查跨题等条件 KL、固定 A 倾斜的 B 预测与前缀内配对诊断的既有证据。 |
| [How Far Are We from Optimal Reasoning Efficiency?](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1022661f3f43406065641f16ce25eafa-Abstract-Conference.html) | REO-RL 构造不同 token 预算下的推理效率前沿并优化效率差距。总体效率前沿和模型实证均已有先例。RQ01 的横轴是相对冻结参考的成功条件 KL，性能量是固定成功质量下的条件成本。 |
| [L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning](https://arxiv.org/abs/2503.04697) | LCPO 用长度条件提示训练可控制推理预算的模型。RQ01 的前缀比较固定剩余预算与解码，重点测量难度和内容的关联。 |
| [Learn to Reason Efficiently with Adaptive Length-based Reward Shaping](https://proceedings.iclr.cc/paper_files/paper/2026/hash/47795c4ae2f7d07ea2fb0d11fa2c3c90-Abstract-Conference.html) | 自适应长度奖励与题目层级差异相关。需对照前缀内容、成功成本分布及等条件 KL 诊断的独立证据。 |

已检索工作覆盖长度偏好、正确性优先、正条件倾斜和经验效率前沿。潜在独立发现是固定生成模型内可利用压缩空间的异质性和可预测性，尤其是预定匹配前缀上的独立样本复现及其失败边界。确认性验证需使用未参与选择的问题。当前未核实全部依赖论文、所有方法的代码开源状态或全范围原创性。
