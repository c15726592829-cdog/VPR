# T002 相关工作及原创性边界

| 出处 | 与 T002 的关系 |
| --- | --- |
| Massart (1990), *The Tight Constant in the Dvoretzky–Kiefer–Wolfowitz Inequality* | 两侧经验 CDF 的有限样本偏离界。T002 在给定成功数的条件样本上应用该结果，并处理零成功回退。[Annals of Probability, DOI 10.1214/aop/1176990746](https://doi.org/10.1214/aop/1176990746) |
| Hoeffding (1963), *Probability Inequalities for Sums of Bounded Random Variables* | 有界独立变量的非渐近集中。单独控制倾斜矩是可能的替代路线。当前构造对整个分布同时有效，因此允许数据依赖的参数选择。[JASA, DOI 10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830) |
| Liang & Luo (2023), *A Distribution Optimization Framework for Confidence Bounds of Risk Measures* | 针对分布置信集合优化风险度量，给出 CDF 范数下的风险界和随机序极端分布。T002 将其中的置信集思想用于成功条件指数倾斜下的 KL。此 KL 对一阶随机序一般没有同样的单调性，因此使用矩与弦线间隙上界。[ICML 2023 原文](https://proceedings.mlr.press/v202/liang23c.html) |
| Bertsimas, Gupta & Kallus (2018), *Robust Sample Average Approximation* | 由样本构造歧义集合，再优化稳健目标或约束，并分析其统计保证。T002 的约束泛函涉及同一个参考律及其重加权，需另给该泛函上界。[Mathematical Programming, DOI 10.1007/s10107-017-1174-z](https://doi.org/10.1007/s10107-017-1174-z) |
| Sason & Verdú (2016), *f-Divergence Inequalities* | 有界相对信息和 f-divergence 的上下界。T002 的统一支持界由一维凸弦线和已知指数倾斜结构得到，可与有界似然比范围的方法比较。[IEEE Transactions on Information Theory, DOI 10.1109/TIT.2016.2603151](https://doi.org/10.1109/TIT.2016.2603151) |
| Han, Jiao & Weissman (2020), *Minimax Estimation of Divergences between Discrete Distributions* | 研究由经验样本估计离散分布之间 KL 等散度的困难与信息论下界。T002 中两个律共享同一个未知参考律和已知倾斜关系，目标是控制数据依赖参数的 KL 风险。[arXiv:1605.09124](https://arxiv.org/abs/1605.09124) |
| Angelopoulos 等, *Learn then Test* | 数据选择、校准和统计风险控制的一般框架。T002 的 DKW 置信集合对参数同时生效，B 不参与同题选择。[arXiv:2110.01052](https://arxiv.org/abs/2110.01052) |
| Berend & Kontorovich, *On the Concentration of the Missing Mass* | 建立未观测质量的集中结果，说明有限样本下支持缺失是独立问题。T002 固定稀有成分，通过其缺失事件和两个分布的安全参数差异得到收益损失限制。[arXiv:1210.3248](https://arxiv.org/abs/1210.3248) |
| Tsybakov (2009), *Introduction to Nonparametric Estimation* 第 2 章 | 两点检验与 minimax 下界。T002 采用污染成分耦合对安全决策的效用给出条件性下界。[Springer, DOI 10.1007/b13794](https://doi.org/10.1007/b13794) |
| Kaufmann, Cappé & Garivier (2016), *On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models* | 分布更换将事件概率与样本的似然比相联系。T002 使用固定 G 下的稀有支持混合结构，无自适应选臂或时间一致性结论。[JMLR 论文](https://jmlr.org/papers/v17/14-505.html) |

有界方差、凸弦线、DKW、分布置信集和二点检验都是既有工具。本轮将其用于固定参考、条件于自动成功的成本倾斜参数，构造可计算证书并定量解释安全收益损失。是否构成独立原创贡献仍为 NOT_ESTABLISHED。
