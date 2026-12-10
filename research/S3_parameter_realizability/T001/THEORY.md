# RQ03-T001 参数空间变分理论

以下在固定前缀和参考参数 $\theta$ 下成立。$q=q_\theta$ 是完整续写路径分布，$R\in\{0,1\}$ 与路径成本 $C$ 作为固定函数。令 $p=E_qR>0$，$\mu^+=E_q(RC)/p$。设支持在邻域固定，$q_\theta$ 可微且积分或求和可以与求导交换，score $z=\nabla_\theta\log q_\theta$ 和成功成本均有所需二阶矩。有限正支持的 softmax 指数族满足这些条件。

## 参考流和 score 身份

令 $f=R(\mu^+-C)$。由 $E_q(RC)=p\mu^+$ 和 $R^2=R$，

$$
E_q f=E_q(Rf)=0,\qquad V=E_q f^2=p\operatorname{Var}_q(C\mid R=1).
$$

归一化求导给出 $E_qz=0$。定义 $F=E_q(zz^\top)$、$b=E_q(fz)$、$g=E_q(Rz)$。固定 $R,C$ 后，

$$
g=\nabla_\theta p,\qquad
\nabla_\theta\mu^+=\frac{E_q(RCz)-\mu^+ g}{p}=-\frac b p.
$$

保持成功质量的理想流满足 $\partial_u q=qf$。对概率振幅 $\psi=\sqrt q$，理想振幅速度为 $\frac12\psi f$。参数速度 $v$ 的振幅推前为 $\frac12\psi z^\top v$。对两者作 McLachlan 型最小二乘，去掉统一的 1/4 因子后得

$$\min_v E_q[(z^\top v-f)^2].$$

等值约束为 $g^\top v=0$，不下降约束为 $g^\top v\ge0$，都是固定参考点的导数条件。[几何分解及秩亏](GEOMETRIC_DECOMPOSITION.md)

## 同演化尺度和同 KL

记 $s_*$ 为可行参数速度在路径 score 空间的投影。等值线性空间和不下降锥都是闭齐次凸集，最优性给出 $\langle f,s_*\rangle=\|s_*\|^2=V_{\rm safe}$，因此在该参考点

$$
-\frac{d\mu^+}{du}=\frac{V_{\rm safe}}p
=\chi\operatorname{Var}_q(C\mid R=1),\qquad
\chi=\frac{V_{\rm safe}}V\quad(V>0).
$$

理想流在同一演化尺度的代价下降率是 $V/p$。等式上述也适用于逐点重求解且具有可微解的局部连续轨迹。一个有限参数增量通常会偏离约束流形。

局部完整路径 KL 球写成 $\frac12\Delta\theta^\top F\Delta\theta\le\delta_{\rm full}$。在相应可行空间或锥内，球中最大的线性化收益是

$$
B_{\rm param}^{\rm lin}=\frac{\sqrt{2\delta_{\rm full}V_{\rm safe}}}{p},\qquad
B_{\rm ideal}^{\rm lin}=\frac{\sqrt{2\delta_{\rm full}V}}{p}.
$$

证明使用 $f=s_*+r$。投影变分条件给每个可行 $s$ 有 $\langle r,s\rangle\le0$，故 $\langle f,s\rangle\le\|s_*\|\|s\|$，以适当长度的 $s_*$ 取等号。理想得分方向是 $f$，本身满足正规化及正确性等值。于是同演化时间的收益率比例为 $\chi$，同局部 KL 预算的收益比例为 $\sqrt\chi$。$V_{\rm safe}=0<V$ 时比为零。$V=0$ 时两者一阶收益为零，比例未定义。

光滑固定支持下，$D(q_{\theta+\Delta}\|q_\theta)=\tfrac12\Delta^\top F\Delta+o(\|\Delta\|^2)$，$\mu^+_\theta-\mu^+_{\theta+\Delta}=b^\top\Delta/p+o(\|\Delta\|)$。固定非零 Fisher 范数的方向取步长 $O(\sqrt{\delta_{\rm full}})$ 可得到上述一阶极限。若需要真正可行的有限步等值曲线，须有局部正则约束面（如 $g\ne0$ 且可用隐函数定理作二阶修正）。奇异点的高阶可达路径不受线性切空间上界约束。仅沿求得的切线走一步并不能获得有限步保证。

对保留成功质量及失败条件分布的理想指数倾斜，完整 KL 链式分解给出 $D_{\rm full}=pD_{\rm success}$。参数模型可以同时改变成功质量和失败条件分布，其完整 KL 还含成功指示 Bernoulli KL 和失败条件项。按不同 KL 类型给出的预算不可直接对比。

## 固定前缀混合与投影之后的风险

固定前缀权重 $\nu$。联合 score 满足 $E[z\mid s]=0$，总体正确率 $p_\nu=\sum_s\nu_sp_s$，$\mu_\nu^+ = \sum_s\nu_sp_s\mu_s^+/p_\nu$。逐前缀平均条件成本一般不同。取 $\mu_\nu^+$ 计算联合 $f_\nu$ 可得到正确的参数梯度 $b_\nu=-p_\nu\nabla\mu_\nu^+$。若以固定 $\nu$ 讨论理想的联合路径流，则必须满足 $E[f\mid s]=0$；仅以总体均值定义的 $f_\nu$ 未必满足。减去 $E[f_\nu\mid s]$ 不改变 $b_\nu$，但之后是否满足总体正确性约束需单独投影核验。逐前缀等值/不下降对应 $G$ 的多列约束，强于按 $\nu$ 汇总的一条约束；共享参数容易导致约束冲突或有效空间消失。

读作路径投影残差 $r=f-z^\top v$，其均值为零。故模型速度的成功质量误差不超过 $\sqrt{p(1-p)}\|r\|_q$，线性条件成本下降率的误差不超过 $\sqrt V\|r\|_q/p$。这些是局部精确矩条件下的界。有限步的目标分布到实现分布之 KL 可用 v4.1 §13 的链式分解和 Pinsker 比较，须额外知道该投影 KL。S2 的证书约束理想倾斜相对参考分布的 KL，无法直接给出投影分布的相同风险保证，亦无法证明 S2 收益保留率乘 $\chi$ 是算法实得收益。
