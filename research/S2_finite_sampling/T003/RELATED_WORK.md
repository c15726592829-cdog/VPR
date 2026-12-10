# T003 相关工作与原创性边界

| 出处 | 与本研究的关系 |
| --- | --- |
| Liang 与 Luo (2023), *A Distribution Optimization Framework for Confidence Bounds of Risk Measures* | 用分布置信集优化风险度量，对 Kolmogorov 型集合建立随机序极端分布。T003 的倾斜 KL 目标通过正分母重构成为关于两个矩的凸目标，内层函数关于成本可能先升后降，因此须证明分位数端点拼接可行。[ICML 原文](https://proceedings.mlr.press/v202/liang23c.html) |
| Sion (1958), *On General Minimax Theorems*；Boyd 与 Vandenberghe (2004), *Convex Optimization* | 极小极大交换和 Fenchel 共轭提供标准工具，对数熵正半轴共轭为指数函数。本项目的具体推导给出有限 $k$ 区间及用于安全性的上下界。[Sion](https://doi.org/10.2140/pjm.1958.8.171) · [Boyd 与 Vandenberghe 专著](https://web.stanford.edu/~boyd//cvxbook/) |
| Massart (1990) | DKW 紧常数用于固定置信水平的 CDF 同时置信带，本研究精确优化的对象是该置信带所包含的所有成本律。[Annals of Probability](https://doi.org/10.1214/aop/1176990746) |
| Owen (1995)；Goldman 与 Kaplan (2018) | 非均匀 CDF 置信带可改善尾部分配，顺序统计量可用于跨分位数的同时推断。T003 只测试一个事前登记的固定概率结点、精确二项尾 Bonferroni 构造，与非参数似然带或 step-down 方法有区别。[Owen](https://doi.org/10.1080/01621459.1995.10476543) · [Goldman 与 Kaplan](https://www.sciencedirect.com/science/article/pii/S0304407618300812) |
| Tominaga (2002)；Specht 反向 AM–GM；Sason 与 Verdú (2016) | 有界均值反向 Jensen 与有界相对信息散度界提供 T002 的理论先例。T002 的精确支持上界与标量 Specht 常数恰为同一个量。详见下文。[Tominaga](https://www.jams.jp/notice/scmj/55-3.html) · [Specht 比率及文献出处](https://doi.org/10.1186/s13660-017-1557-y) · [Sason 与 Verdú](https://doi.org/10.1109/TIT.2016.2603151) |

## T002 精确支持界的反向 Jensen 对应

在倾斜律 $Q_t$ 下令 $R=e^{tX}$，则 $R\in[1,e^t]$，$E_{Q_t} R=1/z_Q$，$E_{Q_t}\log R=tE_{Q_t}X$。因此

$$D_Q(t)=\log E_{Q_t}R-E_{Q_t}\log R.$$

Specht 的反向算术—几何均值比率 $S(h)=(h-1)h^{1/(h-1)}/(e\log h)$ 在 $h=e^t$ 时满足 $\log S(e^t)=a_t-1-\log a_t$，其中 $a_t=t/(e^t-1)$。这恰为 T002 的端点精确界。端点分布达到该界，凸弦线论证给出等价的直接推导。

标准共轭、minimax、反向 Jensen 和置信带都有既有工作。T003 把它们用于固定参考、自动成功条件成本的风险与效用对照，并验证特定单峰内层及记账方式。独立的原创性结论维持 NOT_ESTABLISHED。
