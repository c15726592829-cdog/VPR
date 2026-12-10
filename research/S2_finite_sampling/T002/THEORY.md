# T002 终止于固定参考分布的风险控制

令 $P$ 为固定参考分布下自动成功路径的条件成本律。已知 $C\in[a,b]$。当 $L=b-a>0$，写 $X=(C-a)/L\in[0,1]$，$t=uL\ge0$。倾斜律 $dP_t=e^{-tX}dP/Z_P$，条件 KL $D_P(t)$，原成本收益 $B_P(t)=L(E_P X-E_{P_t}X)$。当 $L=0$ 时所有倾斜都只产生原分布，取 $u=0$。零预算也约定取零。

## A. 两种确定性界

有界支持允许对倾斜积分求导，$(\log Z)'=-E_{P_t}X$，$\frac{d}{dt}E_{P_t}X=-\mathrm{Var}_{P_t}(X)$，故

$$D'_P(t)=t\,\mathrm{Var}_{P_t}(X),\quad D_P(0)=0.$$

回到原单位 $D_P'(u)=u\,\mathrm{Var}_{P_u}(C)$。由 $\mathrm{Var}(X)\le E[(X-\frac12)^2]\le1/4$ 得 $D_P(t)\le t^2/8$，因此 $u_\mathrm{safe}=\sqrt{8\delta}/L$，有搜索上限时与 $8/L$ 取最小。方差界在等概率端点时点态达到，但固定非零区间内倾斜持续改变端点概率，非零预算的积分界不会处处等号。端点等概率总体使 $t\to0$ 时的首项 $t^2/8$ 达到。

还有一个精确分布无关上界。令 $Y=e^{-tX}$、$\ell=e^{-t}$、$z=E_PY$，则 $D_P(t)=E[Y\log Y]/z-\log z$。对于 $t>0$，$Y\log Y$ 在 $[\ell,1]$ 上凸，端点弦线为 $a_t(Y-1)$，其中 $a_t=t/(e^t-1)$。所以

$$
D_P(t)\le a_t(1-1/z)-\log z\le a_t-1-\log a_t.
$$

第二步对 $z$ 求导得到 $(a_t-z)/z^2$，最大在 $z=a_t\in(\ell,1)$。端点成本律 $P(X=0)=(a_t-\ell)/(1-\ell)$ 同时达到两步等号。$t=0$ 取连续延拓 0。这是对固定 $t$ 的精确总体上确界。最大值随 $t$ 单调，见任一固定律的导数。对该界求根给出更大的同预算分布无关安全参数。这里只使用凸性和有界支持的标准方法。

## B. DKW 方差外的有限样本保证

在 $M=m\ge1$ 且成功成本条件独立同分布时，由 DKW–Massart 得

$$
\mathbb P\!\left(\|F-\widehat F_m\|_\infty\le\epsilon_m\mid M=m\right)\ge 1-\alpha,\qquad
\epsilon_m=\sqrt{\log(2/\alpha)/(2m)}.
$$

分布集含已知区间内所有 CDF 与经验 CDF 相距至多 $\epsilon_m$ 的成本律，包含未观察到的支撑点。$U_m(t)=\sup_Q D_Q(t)$ 定义良好。若可计算上界 $V_m(t)\ge U_m(t)$ 对所有候选 $t$ 成立，就选择满足 $V_m(t)\le\delta$ 的参数。覆盖事件对整个分布同时有效，故同一事件上所选参数满足 $D_P(\hat t)\le\delta$，无需按网格点再分配 $\alpha$。实现合并使用独立于数据的确定性上界，使有限样本参数至少达到可用的确定性基线。全支撑 law 的 KL 上确界存在于弱紧置信集时，无需在此用到该存在性结论。

在当前思路的独立 Rollout 模型中，成功指示 $S_i$ 独立，概率为固定 $p$，$M\sim\mathrm{Binomial}(G,p)$。给定成功位置，成功成本仍按 $P$ 独立抽样；混合相同 $m$ 的位置得出上述条件保证。$M=0$ 时选 $\hat t=0$，所以

$$
\mathbb P(D_P(\hat t)>\delta)\le\alpha\mathbb P(M\ge1)\le\alpha.
$$

该结论要求固定预算和抽样规模，无需知道 $p$。经验常数、最小成本漏采和经验饱和不会使置信集失效，置信集依然包括缺失支撑。真正的参考分布常数时所有参数的真实 KL 与收益均为零。实际参数更新后的生成律不在此模型内。

## C. 可计算的解析上界

令 $z=E_Q e^{-tX}$、$y=E_Q[tXe^{-tX}]$，$D_Q=-y/z-\log z$。对任一绝对连续函数 $f$，

$$E_Q f=f(1)-\int_0^1 F_Q(x)f'(x)\,dx.$$

故 $|E_Q f-E_{\hat P} f|\le\epsilon_m\int|f'|$。$f_z(x)=e^{-tx}$ 的全变差为 $1-e^{-t}$，$f_y(x)=txe^{-tx}$ 的全变差为 $2f_y(x_y)-te^{-t}$，其中 $x_y=\min(1,1/t)$。以这些界得到 $z\in[z_-,z_+]$、$y\ge y_-\ge0$。最大化 $-y_-/z-\log z$，解为 $z=\operatorname{clip}(y_-,z_-,z_+)$。得到保守矩盒，不需要对实际支持作格点近似。

更紧的 CDF 界用 $F_L=\max(0,\widehat F-\epsilon_m)$、$F_H=\min(1,\widehat F+\epsilon_m)$，在已知支持外补合法端点。期望单调性给出精确的 $z$ 区间，端点由 $F_L,F_H$ 的阶跃分布算出。若 $f$ 在 $x_f$ 前升后降，写 $f_\uparrow(x)=f(\min(x,x_f))$，$f_\downarrow(x)=f(\max(x,x_f))-f(x_f)$。则其期望下界为 $E_{F_H}f_\uparrow+E_{F_L}f_\downarrow$。分别应用于 $f_y$ 和非负弦线间隙

$$h_t(x)=txe^{-tx}-a_t(1-e^{-tx}).$$

$h_t$ 的峰值在 $tx=1-a_t$，截到区间内。由

$$D_Q=a_t-\frac{a_t+E_Qh_t}{z}-\log z,$$

再在已收紧的 $z$ 区间上最大化，用 $z=\operatorname{clip}(a_t+h_-,z_-,z_+)$。实现取三种解析上界与确定性证书的较优可行值。虽然全分布优化的精确 supremum 仍未知，上界对连续候选成本律也有效。参数搜索网格不用于近似分布。代码用浮点与内缩容差，网格验证和边界测试支持实现一致性，未做形式化舍入证明。
