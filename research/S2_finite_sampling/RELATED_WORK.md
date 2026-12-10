# RQ02-T001 相关工作与贡献边界

| 文献 | 已有结论及与本问题的关系 |
| --- | --- |
| Brown (1986), *Fundamentals of Statistical Exponential Families* | 指数族的累积量导数给出矩与方差。把充分统计量取为负的成功路径成本后，可直接得到本研究的倾斜均值导数。[IMS 专著书目](https://books.google.com/books/about/Fundamentals_of_Statistical_Exponential_F.html?id=hmMLShr43PUC) |
| Owen (1988), *Empirical Likelihood Ratio Confidence Intervals for a Single Functional* | 通过经验似然比对泛函构造区间。本文同样在经验支持上工作，研究的是指定 KL 水平的成本倾斜根和独立复验漂移，统计量与经典经验似然比存在区别。[Biometrika, DOI 10.1093/biomet/75.2.237](https://doi.org/10.1093/biomet/75.2.237) |
| Schennach (2007), *Point Estimation with Exponentially Tilted Empirical Likelihood* | 研究一般估计方程下 ET、EL 和 ETEL 的点估计及高阶性质。指数重加权与条件采样误差有联系，ETEL 的矩约束和误设结论不能直接移用于 E001 的固定 KL 根。[Annals of Statistics, DOI 10.1214/009053606000001208](https://doi.org/10.1214/009053606000001208) · [arXiv:0708.1874](https://arxiv.org/abs/0708.1874) |
| van der Vaart (1998), *Asymptotic Statistics* 第 3、5、20 章 | Delta Method、Z-estimator 的一致性及渐近线性化、泛函导数构成 T001-A/B 的方法基础。T001-C 增加估计后再独立评价时出现的两个抽样项。[Cambridge 专著](https://doi.org/10.1017/CBO9780511802256) · [第 5 章](https://www.cambridge.org/core/books/abs/asymptotic-statistics/mand-zestimators/1C38BDDC13F347DF59FF5118396C3D1C) |
| Hu and Hong (2012), *Kullback-Leibler Divergence Constrained Distributionally Robust Optimization* | 讨论 KL 球上的优化及 log-moment generating function 对偶。目标取负成本时连接 E001 理想前沿。它的 KL 不确定集与本文在独立批次估计预算漂移的实验目标各自有定义。[Optimization Online 工作论文](https://optimization-online.org/2012/11/3677/) |
| Duchi, Glynn and Namkoong (2021), *Statistics of Robust Optimization: A Generalized Empirical Likelihood Approach* | 通过经验 f-divergence 球研究统计推断和随机优化的渐近覆盖。此处的 δ 是冻结的条件重加权预算，若要把球当作置信集合，须另定标其半径并验证覆盖条件。[Mathematics of Operations Research, DOI 10.1287/moor.2020.1085](https://doi.org/10.1287/moor.2020.1085) · [arXiv:1610.03425](https://arxiv.org/abs/1610.03425) |
| Howard, Ramdas, McAuliffe and Sekhon (2021) | 有限样本、时间一致的置信序列给出与点态正态近似不同的风险控制工具。将其用于自适应选择的根需要对相关有界矩及选择规则的联合控制。[Annals of Statistics, DOI 10.1214/20-AOS1991](https://doi.org/10.1214/20-AOS1991) |
| Angelopoulos, Bates, Candès, Jordan and Lei (2021) | Learn then Test 对校准集合上的风险控制使用多个检验。若将其用于 KL 预算安全选参，需要独立且有真值或有效风险上界的校准设计。T001 只观测 B 批的经验 KL 偏差。[arXiv:2110.01052](https://arxiv.org/abs/2110.01052) |
| Owen (2013), *Monte Carlo Theory, Methods and Examples* 第 9 章 | 自归一化重要性采样的比值与 Delta Method 方差。本文的倾斜成本均值有类似结构，KL 泛函还包含估计对数归一化常数的一阶项，需联合处理。[作者章节](https://artowen.su.domains/mc/Ch-var-is.pdf) |
| Precup, Sutton and Singh (2000) | 经典离策略路径重要性采样使用行为策略与目标策略的比。本文权重来自固定参考成功样本的成本倾斜，其中支持稀疏同样影响有限采样，但没有进行离策略价值估计。[ICML 论文](https://web.eecs.umich.edu/~baveja/Papers/OffPolicy.pdf) |
| Thomas, Theocharous and Ghavamzadeh (2015) | 对轨迹重要性加权收益构造高置信下界，强调高权重轨迹造成的有限样本风险。本文评估条件 KL 漂移，合成和 E001 数据均只提供诊断证据。[AAAI, DOI 10.1609/AAAI.V29I1.9541](https://doi.org/10.1609/AAAI.V29I1.9541) · [作者 PDF](https://mohammadghavamzadeh.github.io/PUBLICATIONS/aaai15.pdf) |

指数倾斜、影响函数、Delta Method、Z-estimator 和条件二项采样均为标准方法。T001 的具体工作是重构自动正确性条件下的 E001 估计目标，区分总体 KL、独立 B 经验 KL 和 A/B 经验漂移，并把局部方差、有限经验重采样与同一真实审计证据逐项对照。可能的后续贡献是对成功率、稀有成本尾部和饱和共同约束下的有限 Rollout 风险进行独立验证。现有工作未建立新的风险保证。以上为定向文献审查，未据此断言相关问题在文献中没有先例。
