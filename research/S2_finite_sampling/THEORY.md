# RQ02-T001 有限成功样本上的 KL 变分估计

以下结论以固定题目、前缀、参考生成策略及自动验证器为条件。设 $C$ 是一个成功路径的续写成本，$P$ 是参考策略条件于自动成功的成本分布。记 $P_u(dc)=W_u(c)P(dc)$，其中 $W_u(c)=e^{-uc}/Z(u)$，$Z(u)=P[e^{-uC}]$。记 $\mu_u=P_u[C]$。沿用 E001 的成功条件 KL，单位 nat。

$$
D_P(u)=D_{\mathrm{KL}}(P_u\|P)=-u\mu_u-\log Z(u).
$$

完整路径 KL 的成功质量因子属于另一个估计对象。本文的 $\delta$ 均指成功条件预算。

## A. 固定倾斜的影响函数

取污染路径 $P_\epsilon=(1-\epsilon)P+\epsilon\delta_c$，右导数在 $\epsilon=0$ 计算。令 $z(c)=e^{-uc}$，$N=P[Cz(C)]$，则

$$
\dot Z=z(c)-Z,\qquad \dot N=cz(c)-N,\qquad
\dot\mu=\frac{\dot N-\mu_u\dot Z}{Z}=W_u(c)(c-\mu_u).
$$

因此

$$
\psi_u(c)=\operatorname{IF}(c;D_P(u),P)
=-uW_u(c)(c-\mu_u)-W_u(c)+1.
$$

由于 $P[W_u]=1$、$P[W_u(C-\mu_u)]=0$，有 $P[\psi_u]=0$。令 $\widehat P_M$ 为独立成功成本的经验测度。对二元均值 $(P_M[z],P_M[Cz])$ 应用 Taylor 展开。映射 $f(z,n)=-un/z-\log z$ 在固定有限 $u$、有界成本下有正的分母下界，且在总体及经验均值之间的线段上二阶导数有界。因此

$$
\widehat D_M(u)-D_P(u)
=\frac1M\sum_{i=1}^M\psi_u(C_i)+O_p(M^{-1}),
\qquad
V_D(u)=P[\psi_u^2]
=P\!\left[W_u^2\{1+u(C-\mu_u)\}^2\right]-1.
$$

中心极限定理给出 $\sqrt M(\widehat D_M-D_P)\Rightarrow N(0,V_D)$. 有界项使固定 $u$ 的余项也成立于 $L^2$ 的 $O(M^{-1})$ 阶，故 $M\operatorname{Var}(\widehat D_M(u))\to V_D(u)$。$V_D=0$ 对应一阶退化。两阶前向差分使用 $[4(D_{P_h}-D_P)-(D_{P_{2h}}-D_P)]/(2h)$ 独立计算泛函导数；模拟输出给出每格最大误差。

## B. 内部根及其误差

在有界成本和有限 $u$ 下可交换积分与求导。由 $(\log Z)'=-\mu_u$，$\mu_u'=-\operatorname{Var}_{P_u}(C)$，得到

$$
D_P'(u)=u\operatorname{Var}_{P_u}(C).
$$

令 $u^*>0$ 是 $D_P(u^*)=\delta$ 的有限根，$a=D'_P(u^*)>0$，固定小邻域使两端 KL 分别位于预算两侧。该邻域内，使用有限网格、独立样本大数律，以及 $c^j e^{-uc}$ 对 $u$ 的一致 Lipschitz 界（$j=0,1,2$），得到经验泛函与导数的一致收敛。样本方差正时经验 KL 对正 $u$ 严格递增。经验根以概率趋于一存在于邻域、唯一并一致。对经验方程在 $u^*$ 展开，某个 $\widetilde u$ 介于两根之间，

$$
\widehat u_M-u^*
=-\frac{(\widehat D_M-D_P)(u^*)}{\widehat D'_M(\widetilde u)}
=-\frac{\widehat D_M(u^*)-D_P(u^*)}{a}+o_p(M^{-1/2}).
$$

于是 $\sqrt M(\widehat u_M-u^*)\Rightarrow N(0,V_D(u^*)/a^2)$。这是渐近分布的方差。要将其用于未约束估计量的有限样本方差，还须控制越界事件和尾部矩。对限制于上述固定邻域的局部根，有界矩和邻域外差错概率的指数界允许以方差的一阶系数解释该式。接近饱和时 $a$ 可很小，参数误差可显著放大。

## C. 独立 A/B 的三种 KL 误差

写 $\Delta_X(u)=\widehat D_X(u)-D_P(u)$，令 $r_A=\widehat D_A(\widehat u_A)-\delta$。在有限内部根上 $r_A=0$，数值实现保留残差。三种量有以下恒等式。

| 随机量 | 精确表达 | 内部根的一阶项 |
| --- | --- | --- |
| 总体 KL 偏差 $D_P(\widehat u_A)-\delta$ | $-\Delta_A(\widehat u_A)+r_A$ | $-\Delta_A(u^*)$ |
| B 经验 KL 偏差 $\widehat D_B(\widehat u_A)-\delta$ | $\Delta_B(\widehat u_A)-\Delta_A(\widehat u_A)+r_A$ | $\Delta_B(u^*)-\Delta_A(u^*)$ |
| A/B 经验漂移 $\widehat D_B(\widehat u_A)-\widehat D_A(\widehat u_A)$ | $\Delta_B(\widehat u_A)-\Delta_A(\widehat u_A)$ | $\Delta_B(u^*)-\Delta_A(u^*)$ |

由局部一致导数收敛与 $\widehat u_A-u^*=O_p(M_A^{-1/2})$，有 $\Delta_X(\widehat u_A)-\Delta_X(u^*)=o_p(M_A^{-1/2}+M_B^{-1/2})$。两批独立且共享 $P$ 时，两组一阶项独立、均值为零。给定共同前缀及 $M_A,M_B$，总体偏差的一阶方差为 $V_D/M_A$。B 预算偏差及 A/B 漂移的一阶方差均为

$$
V_D(u^*)\left(\frac1{M_A}+\frac1{M_B}\right).
$$

若 $V_D>0$，按各自的一阶标准差归一化后趋于标准正态。在方差解释上，需要 $L^2$ 余项可忽略。固定正斜率的有界成本问题可将根局限在局部区间并用有界经验矩与高概率根定位满足此条件。经验 B 的 KL 在存在 B 样本时不超过 $\log M_B$，总体 KL 在有限支持且最小成本有正质量时有饱和上界。遇到常数或饱和代理时，$r_A$ 可为非零，表中两个经验偏差量随之不同。固定同一个 $\widehat u_A$ 的 B 随机化方差只包含 B 批项，研究的问题若对 A 抽样也积分才包含两项。

## 随机成功数

设每条独立参考 Rollout 的自动成功指示 $S\sim\mathrm{Bernoulli}(p)$，则 $M=\sum_{i=1}^G S_i\sim\mathrm{Binomial}(G,p)$，期望为 $Gp$，方差为 $Gp(1-p)$。给定成功指标的位置，保留下来的成本按 $P=\mathcal L(C\mid S=1)$ 独立同分布。给定 $M=m$ 混合指标位置后仍为 $P^{\otimes m}$。独立 A/B 条件于各自成功数仍独立。双批各至少 $m_0$ 条成功的概率为两个二项尾概率的乘积；两批参数相同则为平方。

在非零成功条件下，对方差首项进行边际化得到 $V_D E[1/M\mid M>0]$，两批情形按两批依次求和。确切总方差另含条件均值的方差。$Gp\to\infty$ 时，二项集中给出 $E[1/M\mid M>0]\sim 1/(Gp)$。固定 $p>0$ 下也可将两矩分别写为全样本中成功项与成功频率的比，Rollout 层固定倾斜的影响函数为 $S\psi_u(C)/p$，方差为 $V_D/p$。若控制成功数之外又筛掉饱和、低 ESS 或大漂移，条件分布已经改变。$p=0$ 时成功条件分布无法从运行估计；$Gp$ 有界时零成功、稀疏成功和支持缺失可以持续出现。

## 小预算方差比

对 $u=0$ 展开有 $D_P(u)=u^2\sigma^2/2+O(u^3)$，且 $\psi_u(c)=u^2[(c-P[C])^2-\sigma^2]/2+O(u^3)$ 在有界成本上一致。把 $u_A^2\simeq 2\delta/s_A^2$ 代入 B 的局部 KL 得到 $\delta(s_B^2/s_A^2-1)$。用方差泛函的影响函数 $(c-P[C])^2-\sigma^2$ 对该比值线性化，一阶方差为 $\delta^2\operatorname{Var}_P[(C-P[C])^2]/\sigma^4$ 乘两批成功数倒数之和。这是小预算、正方差下的对照。真实预测的拟合差距与边界见 [E001 分析](../../validation/RQ02_T001/E001_FINITE_SAMPLE_ANALYSIS.md)。
