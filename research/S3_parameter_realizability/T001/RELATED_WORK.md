# RQ03-T001 相关工作与原创性边界

| 文献 | 技术联系与区别 |
| --- | --- |
| McLachlan (1964), *A variational solution of the time-dependent Schrödinger equation* | 以可实现演化速度对目标速度作残差最小化。T001 应用于平方根概率振幅，并使用 score 度量及成功率导数约束。[Molecular Physics](https://doi.org/10.1080/00268976400100041) |
| McArdle 等 (2019), *Variational ansatz-based quantum simulation of imaginary time evolution* | 把理想虚时间流投影到参数化试探态。与 VPR 的近接点是局部最小残差和代价偏置，VPR 的固定成功质量来自离散路径事件。[npj Quantum Information](https://doi.org/10.1038/s41534-019-0187-2) |
| Yuan 等 (2019), *Theory of variational quantum simulation* | 系统比较真实/虚时间的变分原理与参数化适用条件，提供类比的精确定义。[Quantum](https://doi.org/10.22331/q-2019-10-07-191) |
| Amari (1998)；Kakade (2001) | Fisher 度量下的自然梯度，强化学习中把策略梯度投影到统计切空间。T001 的自由投影属于同一数学框架。[Amari](https://doi.org/10.1162/089976698300017746) · [Kakade](https://papers.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html) |
| van Oostrum、Müller 与 Ay (2022) | 研究过参数化中的自然梯度推前及不变性。T001 在 Fisher 的非零谱空间讨论可识别路径速度，参数代表可能不唯一。[arXiv:2206.15273](https://arxiv.org/abs/2206.15273) |
| Achiam 等 (2017), *Constrained Policy Optimization* | 线性化安全约束和局部 KL 度量中的更新，具有其各自的信赖域和性能分析。T001 的约束是固定前缀成功率方向导数，其条件成本能量也另行定义。[ICML](https://proceedings.mlr.press/v70/achiam17a.html) |
| Peters、Mülling 与 Altun (2010)；Abdolmaleki 等 (2018) | REPS 和 MPO 将 KL 约束的分布调整连接到策略拟合。固定软权重目标的初始 MLE 梯度与其相邻。投影误差及词典式正确性约束需另测。[REPS](https://doi.org/10.1609/AAAI.V24I1.7727) · [MPO](https://arxiv.org/abs/1806.06920) |
| Ayoub 等, *Learning to Reason Efficiently with Discounted Reinforcement Learning* | 通过折扣表达逐 token 成本，并分析受限策略类和较短成功路径的相关最优性。它是未来真实推理压缩对照。[arXiv:2510.23486v3](https://arxiv.org/abs/2510.23486v3) |
| Li 等, *DRPO: Efficient Reasoning via Decoupled Reward Policy Optimization* | 在正样本内部进行长度相关的 KL 正则化分布优化，并用判别式训练。与 VPR 的正路径倾斜相近。当前任务着重诊断该类目标经过参数可实现性限制和正确性约束后损失的量。[arXiv:2510.04474v2](https://arxiv.org/abs/2510.04474v2) |

Fisher 正交投影、Schur 补、自然梯度与 KL 对偶均有成熟先行工作。本轮成果是将它们组合到固定参考路径和自动成功条件成本的具体诊断，并以可枚举反例分离三类损失。真实模型上的增量解释力和训练收益仍待实证，原创性为 NOT_ESTABLISHED。
