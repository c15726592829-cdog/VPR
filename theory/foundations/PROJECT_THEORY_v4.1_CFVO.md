# PROJECT_THEORY_v4.1_CFVO — 项目总纲、数学理论与算法进度

**项目：** 欧拉–拉格朗日方程的 GRPO 应用 / ICML 推理效率研究  
**理论名称（暂定）：** Correctness-First Variational Optimization (CFVO)  
**版本：** v4.1 — integrated theory and research status  
**更新日期：** 2026-12-04  
**总体状态：** 科学问题已确定；核心数学建模完成（限定于有限随机路径模型）；理想路径空间理论已证明并经 v4.0 数值复核；参数连续变分与前缀递推已建立并进行本次小规模代数数值核验；随机离散训练算法、真实模型实验和原创性审查未完成。  
**版本关系：** 继承 v4.0 的完整推导，不覆盖 v2.0、v2.1、v3.0、v4.0 或实验记录。§0–19 保留原理论链；§20–26 为本次补充。若旧状态描述与本页或 §25 不同，以本页和 §25 为准。  
**数学格式：** UTF-8 Markdown，行内 `$...$`、独立 `$$...$$`；公式编号沿用 v4.0，新增公式使用 V4.1 前缀。

## 项目执行摘要（当前唯一状态入口）

### A. 科学问题与指导思想（已确定）

> **正确性优先，在求解收益与计算成本之间寻找最优路径。**

**科学问题：** 给定大模型当前推理前缀，在不损害求解能力的条件下，如何学习计算成本更低的后续推理策略？具体针对两个现象：为了缩短推理而损失正确率，以及较高正确率伴随可避免的推理开销。

**研究定位：** 与 Ayoub 等 *Learning to Reason Efficiently with Discounted Reinforcement Learning*（ICLR 2026）研究同一个科学问题，保持相同的正确性优先及成功条件成本目标。参考论文采用 Blackwell 最优性与折扣 RL；我们采用最小作用量思想、约束变分及路径测度优化，寻找不同的数学实现。不能仅凭物理解释不同声称算法原创或更优。

**建模决策：** 成功路径条件期望成本为主目标，全部路径平均成本为必要独立指标；正确率是优先约束，不是任意固定权重的次级收益；当前前缀固定，历史 token 不计入本次剩余成本，仍保留其状态信息。最终目标是受限模型策略类内的词典序最优；当前成本阶段只维持已有正确率，不等同于达到最大正确率。实验只可估计候选策略、参考支持集或实际模型类中的最优性，不声称穷举了所有推理路径。

### B. 整体进度与完成标准

| 模块 | 当前状态 | 已有交付 | 尚欠验收 |
|---|---|---|---|
| 科学问题、指导思想 | 已确定 | 正确性优先；同一科学目标、不同数学机制 | 不再无证据扩大问题 |
| 基础数学建模 L1 | **完成** | 离散状态、路径概率、验证器、成本、词典序目标、允许变分、KL 泛函 | 明确实际成本口径、前缀和评测分布 |
| 理想路径变分 L2 | **完成（理论层）** | T1–T5：解析解、唯一性、正确率保持、成本下降、演化、目标质量扩展；v4.0 数值复核 | 非参数结论不得直接用于 LLM |
| 投影误差界 | 已证明（条件性） | T6：Pinsker 与条件成本误差界、普通梯度反例 | 真实投影误差估计 |
| 局部路径计算 | 部分完成 | 精确前缀递推、Doob 变换（§21） | 有限 Rollout 下的价值估计、复杂度及偏差 |
| 参数连续变分 L3 | 部分完成 | McLachlan 约束 Fisher 投影及连续保持/下降（§22） | 有限步长、随机估计、退化情形、实际模型验证 |
| 随机离散训练 L4 | 未闭环 | 加权最大似然最小实现、GRPO 候选、更新充分条件（§23–24） | 有限样本误差、低成本求解、实际正确率验收、联合学习 |
| 真实 CFVO 实验 | 未开始（本次文件不包含 LLM 实验） | 候选 E1–E4 协议、历史旧方法实测 | 冻结模型、投影、训练及顶会基线比较 |
| 投稿及原创性 | 未完成 | ICLR 核心对照；数学先行工作 | 公式级比较、统一资源实验、可复现代码 |

**完成情况结论：** 基础数学建模已经完成，不建议重构科学目标或继续无目的引入物理理论。核心未完成项是从理想路径变分到实际参数化模型的有限采样、有限步长、低开销约束更新。这里“完成”仅指模型定义及相应有限空间理论，不表示全局受限策略最优性已求得，也不表示算法已完成或具备投稿条件。

### C. 项目版本与既有实验

| 版本/材料 | 内容 | 地位 |
|---|---|---|
| `PROJECT_SPEC_v2.0.md` / `PROJECT_SPEC_v2.1_FULL.md` | 条件成本目标、冻结阈值代理、实验规范 | 历史研究与实验依据 |
| `PROJECT_THEORY_v3.0_ADMISSIBLE_ACTION.md` | 可行作用量及几何路径候选 | 历史理论；几何假设未获长度实验验证 |
| `PROJECT_THEORY_v4.0_CFVO.md` | T1–T6、有限采样权重、参数反例、数值复核 | 完整基础理论底稿 |
| 本文件 v4.1 | 项目总纲、跨学科分工、参数投影、前缀递推、算法状态和下一阶段验收 | 当前工作版本 |

历史 Experiment 1（来源：`summary9.19.md`、`experiment1_kappa0_v2.json`、`kappa_calibration_report.json`）：六次训练（两组各三种子）均完成 1600 步，42/42 检查点，因果控制审计通过。旧代理 $R(\kappa_0-C)$ 冻结 $\kappa_0\approx259.5765$。最终验证集 A/B 成功路径平均成本 286.452/125.522，正确率 71.54%/64.63%；报告的 B−A 正确率差 −6.92 pp（95% CI [−8.42, −5.48] pp）。独立测试 B−A 正确率差 −9.95 pp（95% CI [−11.03, −8.84] pp），报告成本差 −157.303 token（95% CI [−161.547, −153.291]）。H1/H3/H4 不支持，H2 支持，H5 不确定。旧方法压缩成本却未保持正确率；工程完成不等于科学假设成立。上述结果属于旧方法，不能作为 CFVO 有效性的证据；信用反转是候选机制解释，不能据此断言全部损失由它造成。

### D. 当前算法路线

```text
固定前缀与参考策略 → Rollout 与终端验证 → 成功质量约束的路径变分
    → 目标分布 / 路径权重 → [可选：前缀递推与局部价值估计]
    → 最小实现：加权最大似然；增强候选：约束 McLachlan 投影
    → 有限步长控制、正确率学习与独立验收 → 与顶会基线对照
```

不预设一定使用完整 Fisher、显式推理树或标准 GRPO；先用最小实现验证问题，再按证据决定增强模块。各阶段数学分工与未决问题详见 §20–26。

---

## 0. 研究指导思想与理论边界

> 正确性优先，在求解收益与计算成本之间寻找最优路径。

本研究与 Ayoub 等人的 *Learning to Reason Efficiently with Discounted Reinforcement Learning*（ICLR 2026，[1]）解决同一个科学问题：在维持求解能力的前提下减少不必要的推理计算，改善准确率与推理成本的效率前沿。参考论文使用折扣强化学习和 Blackwell 最优性；本研究尝试从最小作用量思想、约束变分法和路径概率测度出发，推导不同的训练机制。**不为了制造差异而改变核心科学问题。**

待解决的两个实际现象：

- 过度压缩：减少推理长度，却损害正确率；
- 计算过剩：保持较高正确率，但存在可以节约的推理资源。

研究流程：最优性原则 → 可行路径分布 → 约束变分泛函 → 解析解及性质 → 参数化策略投影 → 独立实验与顶会基线比较。

经典 Hamilton 原理为

$$
S[q]=\int_{t_0}^{t_1}\mathcal L(q,\dot q,t)\,\mathrm dt,
\qquad \delta S[q]=0,
\qquad \delta q(t_0)=\delta q(t_1)=0.
$$

经典作用量一般要求驻值，并非总是极小值。本研究借鉴固定边界、允许变分和过程优化的思想，而不将物理动能、势能或经典欧拉–拉格朗日方程直接移植到 token 序列。以下变分原理是独立建立的随机路径优化模型，**不是经典力学的推论**。相对熵变分、指数倾斜及策略投影也均有成熟的数学先例 [2–5]。

## 1. 数学对象与假设

固定问题 $x$ 与当前推理前缀 $s_t=(x,y_1,\ldots,y_t)$。后续生成路径为

$$
\gamma=(a_t,\ldots,a_{T-1}),\qquad s_{j+1}=(s_j,a_j).
$$

路径空间 $\Gamma=\Gamma(s_t)$ 为有限词表及有限生成预算所确定的终止后缀集合。EOS、预算耗尽、截断及其奖励处理必须在实验协议中事先规定。对于自回归策略，

$$
q_\theta(\gamma\mid s_t)=\prod_{j=t}^{T-1}\pi_\theta(a_j\mid s_j).
$$

以下固定该起始前缀，省略条件记号。设 $R:\Gamma\to\{0,1\}$ 为固定确定性终端验证器，$C:\Gamma\to[0,C_{\max}]$ 为后续路径成本：

$$
C(\gamma)=\sum_{j=t}^{T-1}c(s_j,a_j),\qquad c(s_j,a_j)\ge 0.
$$

初期采用生成 token 成本；与参考论文进行严格对照时，应统一是否计入 EOS、格式与答案 token，并分别报告全部生成 token 与 reasoning token。历史计算属于沉没成本，但前缀内容、剩余预算仍构成当前状态的一部分。

成功与失败路径集合：

$$
\Gamma^+=\{\gamma:R(\gamma)=1\},\qquad
\Gamma^-=\{\gamma:R(\gamma)=0\}.
$$

记 $q_k$ 为第 $k$ 次变分的参考分布，$p_k=\mathcal P[q_k]$。除特殊边界讨论外，假定 $0<p_k<1$，$\eta>0$，所有候选分布均满足 $q\ll q_k$（参考分布为零的路径不得分配正概率）。有限空间中 $0\log 0=0$；若 $q_i>0,q_{k,i}=0$，则 $D_{\mathrm{KL}}(q\|q_k)=+\infty$。

## 2. 正确性优先的全局与局部最优性

定义成功概率及成功路径条件成本：

$$
\boxed{\mathcal P[q]=\sum_{\gamma\in\Gamma}R(\gamma)q(\gamma)}
\tag{1}
$$

$$
\boxed{\mathcal C[q]=\frac{\sum_\gamma R(\gamma)C(\gamma)q(\gamma)}{\mathcal P[q]}=\mathbb E_q[C\mid R=1]}
\tag{2}
$$

其中 $\mathcal C[q]$ 仅在 $\mathcal P[q]>0$ 时定义。另定义全部路径的平均成本 $\mathcal C_{\mathrm{all}}[q]=\mathbb E_q[C]$，作为独立性能指标。

设 $\mathcal Q_\Theta$ 为模型策略类可表示的路径分布集合。在最大成功概率 $p^*=\max_{q\in\mathcal Q_\Theta}\mathcal P[q]>0$ 可取得且次级极小值可取得的条件下，全局目标为

$$
\boxed{
\min_{q\in\mathcal Q_\Theta}\mathcal C[q]
\quad\text{s.t.}\quad \mathcal P[q]=p^*.
}
\tag{3}
$$

等价于词典序最小化 $(1-\mathcal P[q],\mathcal C[q])$。有限候选策略集合满足上述取到性；一般神经网络参数空间中不能预设最优值可取得，必要时需使用上确界及近似最优集合。若 $C$ 与参考论文的推理长度一致，则目标 (3) 与其最短成功路径目标一致；此处没有声称两种算法相同。

实际训练不知道 $p^*$，故先考虑固定当前成功概率的局部问题：

$$
\boxed{
\min_q\mathcal C[q]
\quad\text{s.t.}\quad
\mathcal P[q]=p_k,\quad \sum_\gamma q(\gamma)=1,\quad q\ge0.
}
\tag{4}
$$

这里先放宽到完整路径概率单纯形，再研究向 $\mathcal Q_\Theta$ 投影。局部保持 $p_k$ 并不等于最大化正确率；完整算法必须保留正确性学习或目标成功概率提升机制。

## 3. 允许变分与一阶成本下降

设 $\mathbf q=(q_1,\ldots,q_N)^\top$，$\mathbf r=(R_1,\ldots,R_N)^\top$，$\mathbf c=(C_1,\ldots,C_N)^\top$，$\odot$ 表示 Hadamard 乘积。对于变分 $\mathbf q_\epsilon=\mathbf q+\epsilon\mathbf h$，归一化与正确性约束给出

$$
\boxed{\mathbf 1^\top\mathbf h=0,\qquad \mathbf r^\top\mathbf h=0.}
\tag{5–6}
$$

在参考支持集的内部，这两式定义仿射约束的切空间。在边界还需满足非负性（两侧变分要求零坐标上的方向为零；单侧方向可进入允许的支持集内部）。

由商法则，

$$
\begin{aligned}
\delta\mathcal C
&=\frac{(\mathbf r\odot\mathbf c)^\top\delta\mathbf q}{\mathbf r^\top\mathbf q}
-\frac{(\mathbf r\odot\mathbf c)^\top\mathbf q}{(\mathbf r^\top\mathbf q)^2}\mathbf r^\top\delta\mathbf q\\
&=\frac1p\big[\mathbf r\odot(\mathbf c-\mathcal C\mathbf1)\big]^\top\delta\mathbf q.
\end{aligned}
\tag{7}
$$

在成功概率保持的允许变分中，

$$
\boxed{\delta\mathcal C=\frac1{p_k}(\mathbf r\odot\mathbf c)^\top\delta\mathbf q=\frac1{p_k}\sum_{\gamma\in\Gamma^+}C(\gamma)\delta q(\gamma).}
\tag{8–9}
$$

**命题 1（概率质量转移）。** 对两条参考支持集内的正确路径 $i,j$，若 $C_i<C_j$ 且 $q_j>0$，将 $0<\Delta\le q_j$ 的质量从 $j$ 转移到 $i$：$q'_i=q_i+\Delta, q'_j=q_j-\Delta$，其他不变。则

$$
\mathcal P[q']=\mathcal P[q],\qquad
\boxed{\mathcal C[q']-\mathcal C[q]=-\frac{\Delta}{p_k}(C_j-C_i)<0.}
\tag{10–11}
$$

证明：两个路径均正确，成功总质量的变化为 $\Delta-\Delta=0$；成本分子变化为 $\Delta(C_i-C_j)$，除以不变的 $p_k$ 即得。

意义：在可自由重分配的路径分布空间中，只要当前正确路径存在可利用的成本差异，就可能在不降低成功概率的情况下压缩成本。该命题不能直接推广到共享参数的 LLM。

## 4. KL 正则化的约束变分问题

无正则时，式 (4) 的极小值由成本最低的正确路径取得，可能产生过度集中。因此引入路径级 KL 正则化：

$$
D_{\mathrm{KL}}(q\|q_k)=\sum_\gamma q(\gamma)\log\frac{q(\gamma)}{q_k(\gamma)}.
$$

定义广义作用量泛函

$$
\mathcal A_k[q]=\mathbb E_q[RC]+\eta D_{\mathrm{KL}}(q\|q_k).
$$

**主变分问题：**

$$
\boxed{
\begin{aligned}
\min_{q\ll q_k}\quad&\mathcal A_k[q]\\
\text{s.t.}\quad&\mathbb E_q[R]=p_k,\\
&\sum_\gamma q(\gamma)=1,\quad q(\gamma)\ge0.
\end{aligned}}
\tag{12}
$$

固定 $p_k$ 时，等价于最小化 $\mathcal C[q]+(\eta/p_k)D_{\mathrm{KL}}(q\|q_k)$。$\eta$ 的量纲为成本；其控制变分幅度，而不是允许的正确率损失。若以成功条件分布为变量，等价子问题的 KL 系数为 $\eta$（第 5 节）。

引入归一化乘子 $\alpha$ 及成功概率等式约束乘子 $\beta$（均为实数）：

$$
\begin{aligned}
\mathscr L[q,\alpha,\beta]
={}&\mathbb E_q[RC]+\eta D_{\mathrm{KL}}(q\|q_k)\\
&+\alpha\left(\sum_\gamma q(\gamma)-1\right)
+\beta\left(\mathbb E_q[R]-p_k\right).
\end{aligned}
\tag{13}
$$

## 5. 解析解：正确性约束下的指数倾斜

### 5.1 一阶驻值方程

对参考支持集内的正概率坐标求导：

$$
\frac{\delta\mathscr L}{\delta q(\gamma)}=R(\gamma)C(\gamma)+\eta\left(\log\frac{q(\gamma)}{q_k(\gamma)}+1\right)+\alpha+\beta R(\gamma)=0.
$$

因此

$$
q^*(\gamma)=Kq_k(\gamma)\exp\left[-\frac{R(\gamma)(C(\gamma)+\beta)}{\eta}\right],
\quad K=e^{-1-\alpha/\eta}.
\tag{14}
$$

对失败路径 $R=0$，由失败概率为 $1-p_k>0$ 得

$$
K(1-p_k)=1-p_k\ \Longrightarrow\ K=1,
\qquad \boxed{q^*(\gamma)=q_k(\gamma)\quad(R=0).}
\tag{15}
$$

定义成功条件分布及其配分函数：

$$
q_k^+(\gamma)=\frac{q_k(\gamma)}{p_k}\quad(\gamma\in\Gamma^+),\qquad
\boxed{Z_k^+(\eta)=\mathbb E_{q_k^+}[e^{-C/\eta}]>0.}
\tag{16}
$$

对成功路径，$\sum_{\Gamma^+}q^*=e^{-\beta/\eta}p_k Z_k^+=p_k$，故

$$
\beta=\eta\log Z_k^+,
\qquad q^*(\gamma)=q_k(\gamma)\frac{e^{-C(\gamma)/\eta}}{Z_k^+}\quad(R=1).
\tag{17–18}
$$

### 定理 1（唯一正确性保持的正则变分解）

在第 1 节假设下，式 (12) 的唯一全局最优解为

$$
\boxed{
q_{k+1}^*(\gamma)=
\begin{cases}
q_k(\gamma)\dfrac{e^{-C(\gamma)/\eta}}{Z_k^+}, & R(\gamma)=1,\\[6pt]
q_k(\gamma), & R(\gamma)=0.
\end{cases}}
\tag{19}
$$

参考分布之外的路径仍取零概率。等价地，成功条件分布为 $q_{k+1}^{+*}=q_k^+e^{-C/\eta}/Z_k^+$，失败条件分布不变。

另一种推导使用 KL 的链式分解：固定成功质量时

$$
D_{\mathrm{KL}}(q\|q_k)=p_kD_{\mathrm{KL}}(q^+\|q_k^+)+(1-p_k)D_{\mathrm{KL}}(q^-\|q_k^-).
$$

因此成功子问题为 $\min_{q^+}\mathbb E_{q^+}[C]+\eta D_{\mathrm{KL}}(q^+\|q_k^+)$，失败子问题仅最小化 KL，故最优失败条件分布为参考分布。以上指数倾斜属于 Gibbs 变分原理的应用，并非独立的新数学定理。

## 6. 严格全局最优性证明

在参考支持集内部，Hessian 为 $\eta\operatorname{diag}(1/q_i)$。对非零方向 $\mathbf h$，二阶变分为

$$
\boxed{\delta^2\mathcal A_k=\eta\sum_i\frac{h_i^2}{q_i}>0.}
\tag{20}
$$

目标严格凸，可行域为凸集。更直接地，对任何满足式 (12) 约束的有限 KL 分布 $q$，记 $q^*=q_{k+1}^*$，有

$$
\log\frac{q^*(\gamma)}{q_k(\gamma)}=-\frac{R(\gamma)C(\gamma)}{\eta}-R(\gamma)\log Z_k^+.
$$

由 $D_{\mathrm{KL}}(q\|q_k)=D_{\mathrm{KL}}(q\|q^*)+\mathbb E_q[\log(q^*/q_k)]$，

$$
\mathcal A_k[q]=\eta D_{\mathrm{KL}}(q\|q^*)-\eta p_k\log Z_k^+.
$$

取 $q=q^*$ 并相减，得到精确恒等式

$$
\boxed{\mathcal A_k[q]-\mathcal A_k[q^*]=\eta D_{\mathrm{KL}}(q\|q^*).}
\tag{21}
$$

KL 非负，且等号仅在两分布相同时成立，因此定理 1 得证。该证明同时覆盖支持集边界；无需仅依赖内部驻值条件。

## 7. 正确性与成本的严格保证

### 定理 2（成功概率严格保持）

$$
\boxed{\mathcal P[q^*]=\frac{p_kZ_k^+}{Z_k^+}=p_k.}
\tag{22}
$$

### 定理 3（成本单调下降与 Jeffreys 散度恒等式）

令 $\mu_k^+=\mathcal C[q_k],\ \mu_*^+=\mathcal C[q^*]$。在式 (21) 中取 $q=q_k$，得到

$$
p_k(\mu_k^+-\mu_*^+)-\eta D_{\mathrm{KL}}(q^*\|q_k)=\eta D_{\mathrm{KL}}(q_k\|q^*).
$$

故

$$
\boxed{\mu_k^+-\mu_*^+=\frac{\eta}{p_k}\left[D_{\mathrm{KL}}(q^*\|q_k)+D_{\mathrm{KL}}(q_k\|q^*)\right]\ge0.}
\tag{23–24}
$$

由于失败分布不变、成功概率固定，进一步有

$$
\boxed{\mu_k^+-\mu_*^+=\eta\left[D_{\mathrm{KL}}(q^{+*}\|q_k^+)+D_{\mathrm{KL}}(q_k^+\|q^{+*})\right].}
\tag{25}
$$

当成功路径成本在参考支持集上不恒定时，严格下降；若成本恒定，则 $q^*=q_k$。

在固定成功概率阶段，全部路径期望成本也满足

$$
\boxed{\mathcal C_{\mathrm{all}}[q_k]-\mathcal C_{\mathrm{all}}[q^*]=p_k(\mu_k^+-\mu_*^+)\ge0.}
\tag{26}
$$

注意：定理 2–3 针对**理想分布的精确更新**，并不保证参数化 LLM 的实际训练结果。若成功概率在同一步中提升，则 (26) 不一定成立。

## 8. 连续变分流与成本方差

固定初始参考成功分布 $q_k^+$，定义逆正则系数 $u=1/\eta$，以及

$$
q_u^+(\gamma)=\frac{q_k^+(\gamma)e^{-uC(\gamma)}}{Z(u)},\qquad
Z(u)=\mathbb E_{q_k^+}[e^{-uC}],\qquad
\mu(u)=\mathbb E_{q_u^+}[C].
$$

这里 $u$ 是分布变分强度，而非真实推理时间或训练步数。有限路径空间允许逐项求导：

$$
\boxed{\mu(u)=-\frac{\mathrm d\log Z(u)}{\mathrm du}.}
\tag{27}
$$

再次求导：

$$
\frac{\mathrm d^2\log Z(u)}{\mathrm du^2}
=\frac{Z''(u)}{Z(u)}-\left(\frac{Z'(u)}{Z(u)}\right)^2
=\mathbb E_{q_u^+}[C^2]-\mu(u)^2.
$$

### 定理 4（成本方差与连续变分演化）

$$
\boxed{\frac{\mathrm d\mu(u)}{\mathrm du}=-\operatorname{Var}_{q_u^+}(C)\le0.}
\tag{28}
$$

$$
\boxed{\mu(0)-\mu(u)=\int_0^u\operatorname{Var}_{q_v^+}(C)\,\mathrm dv.}
\tag{29}
$$

概率演化满足复制子动力学形式：

$$
\boxed{\frac{\partial q_u^+(\gamma)}{\partial u}=q_u^+(\gamma)[\mu(u)-C(\gamma)].}
\tag{30}
$$

证明：对 $\log q_u^+$ 求导得到 $-C-(\log Z)'=\mu(u)-C$，再乘 $q_u^+$。对所有正确路径求和为零，故成功条件分布始终归一化。固定成功质量 $p_k$ 时，全部路径分布的演化也保持正确率。

此结论刻画理想指数族的局部压缩空间，不保证实际训练的压缩速率；方差也不必随 $u$ 单调下降。

令 $C_{\min}=\min_{\gamma\in\operatorname{supp}(q_k^+)}C(\gamma)$，$\Gamma_{\min}^+=\{\gamma\in\operatorname{supp}(q_k^+): C(\gamma)=C_{\min}\}$。将分子分母乘 $e^{uC_{\min}}$，有限空间中非最小成本项随 $u\to\infty$ 消失，因此

$$
\lim_{u\to\infty}q_u^+(\gamma)=
\begin{cases}
q_k^+(\gamma)/q_k^+(\Gamma_{\min}^+),&\gamma\in\Gamma_{\min}^+,\\
0,&\text{otherwise},
\end{cases}
\qquad \boxed{\lim_{u\to\infty}\mu(u)=C_{\min}.}
\tag{31–32}
$$

这个极限只涉及参考支持集内的最低成本正确路径，不意味着有限采样能够找到所有最优路径；也不表示应该在训练时令 $\eta\to0$。正则化可控制分布变化，但不能保证探索多样性不下降。

## 9. 从路径测度变分到单步自回归策略

定义目标分布相对于参考分布的 Radon–Nikodym 权重（有限空间即概率比）：

$$
\boxed{w_k(\gamma)=1-R(\gamma)+R(\gamma)\frac{e^{-C(\gamma)/\eta}}{Z_k^+},\qquad q^*=q_kw_k.}
\tag{33}
$$

有 $\mathbb E_{q_k}[w_k]=1$。对任意从固定起始前缀可达且 $q_k(s)>0$ 的中间前缀 $s$，定义

$$
H_k(s)=\mathbb E_{q_k}[w_k(\gamma)\mid s].
\tag{34}
$$

这里 $C(\gamma)$ 是从**本次变分起始前缀**计算的完整后缀成本。前缀边缘概率满足 $q^*(s)=q_k(s)H_k(s)$，因此

$$
\boxed{\pi^*(a\mid s)=\pi_k(a\mid s)\frac{H_k(sa)}{H_k(s)}.}
\tag{35}
$$

由于 $H_k(s)=\sum_a\pi_k(a\mid s)H_k(sa)$，上述行为概率严格归一化。在 $H_k(s)=0$ 的目标不可达状态上无需规定唯一条件策略。该式为经典路径测度变换的条件概率分解（Doob 型变换），不是新的普适定理。

**关键前缀边界：** 定理 2 保持本次变分的起始前缀的条件成功概率，但不保证该前缀之下的每一个中间前缀均保持原有成功率。实际上对任意中间前缀，

$$
\Pr_{q^*}(R=1\mid s)=\frac{\mathbb E_{q_k}[Rw_k\mid s]}{H_k(s)},
$$

一般不等于 $\Pr_{q_k}(R=1\mid s)$。若同时在多个相互嵌套的前缀独立构造变分目标，目标条件分布未必相容；对共享参数的投影更无逐前缀保证。初期应采用固定根前缀或预先固定的互不嵌套切面，后续再研究多前缀一致性。若直接对某个中间前缀重新求变分，新的配分函数与成本起点必须重新定义。

## 10. 广义变分：从保持正确率到提高正确率

若模型尚未达到最大正确率，仅保持 $p_k$ 并不足够。将式 (12) 的约束改为 $\mathcal P[q]=\bar p_k$，其中 $p_k\le\bar p_k\le1$。

### 定理 5（指定目标成功质量的广义变分）

当 $0<p_k<1$ 时，利用 KL 的类别分解，唯一最优目标分布为

$$
\boxed{
q^*(\gamma)=
\begin{cases}
\dfrac{\bar p_k}{p_k}q_k(\gamma)\dfrac{e^{-C(\gamma)/\eta}}{Z_k^+}, &R=1,\\[8pt]
\dfrac{1-\bar p_k}{1-p_k}q_k(\gamma),&R=0.
\end{cases}}
\tag{36}
$$

证明：对任意 $0<\bar p_k<1$，

$$
\begin{aligned}
D_{\mathrm{KL}}(q\|q_k)
={}&d_{\mathrm{Ber}}(\bar p_k\|p_k)\\
&+\bar p_kD_{\mathrm{KL}}(q^+\|q_k^+)+(1-\bar p_k)D_{\mathrm{KL}}(q^-\|q_k^-),
\end{aligned}
$$

其中 $d_{\mathrm{Ber}}(a\|b)=a\log(a/b)+(1-a)\log[(1-a)/(1-b)]$。第一项为固定常数，$\mathbb E_q[RC]=\bar p_k\mathbb E_{q^+}[C]$，故成功和失败条件子问题与第 5 节相同。$\bar p_k=1$ 时失败质量为零，无需定义目标失败条件分布，按连续边界处理。

直接得到

$$
\boxed{\mathcal P[q^*]=\bar p_k\ge p_k,\qquad \mathcal C[q^*]\le\mathcal C[q_k].}
\tag{37–38}
$$

成功质量提升与成功内部成本压缩被分开控制。但是 $\bar p_k$ 由研究者指定，并非自动计算得到的最大正确率；目标质量在理想分布中可行，不代表神经网络训练可实现。

若 $p_k=0$，参考支持集没有正确路径，有限 KL 变分不能获得正成功概率；需要探索或独立正确性学习。若 $p_k=1$，只能在成功支持集内变分，保持 $\bar p_k=1$，无需失败项。有限样本全对/全错与总体真实成功概率为 1/0 不同，必须明确区分。

## 11. 神经网络投影及与 GRPO 的关系

### 11.1 从目标分布推导训练损失

理想 $q^*$ 未必属于共享参数模型的可表示策略集合。选择前向 KL 投影作为候选实现：

$$
\theta_{k+1}\in\arg\min_\theta D_{\mathrm{KL}}(q^*\|q_\theta).
\tag{39}
$$

若极小值不可取得，则采用近似投影。因 $\mathbb E_{q^*}[\log q^*]$ 与参数无关，该问题等价于加权最大似然：

$$
\arg\max_\theta\mathbb E_{q^*}[\log q_\theta(\gamma)]
=\arg\max_\theta\mathbb E_{q_k}[w_k(\gamma)\log q_\theta(\gamma)].
\tag{40–41}
$$

因此候选训练损失为

$$
\boxed{\mathcal L_{\mathrm{var}}(\theta)=-\mathbb E_{q_k}\left[w_k(\gamma)\sum_{j=t}^{T-1}\log\pi_\theta(a_j\mid s_j)\right].}
\tag{42}
$$

权重由冻结的参考策略及验证结果得到，对参数更新停止梯度。该损失使用每条路径的 log 概率**求和**，不使用各路径长度倒数重新加权。直接引入每条轨迹的 token 平均、裁剪或分组标准差，将改变该投影目标。REPS、MPO 及 Reward-Weighted Regression 是重要的先行机制 [2–4]。

### 11.2 参考点上的策略梯度等价

定义 $A_{\mathrm{var}}=w_k-1$。由于 $\mathbb E_{q_k}[w_k]=1$，$\mathbb E_{q_k}[A_{\mathrm{var}}]=0$。当 $q_k=q_{\theta_k}$，并满足可微及 score 恒等式的正则条件时，

$$
\mathbb E_{q_k}[\nabla_\theta\log q_\theta(\gamma)|_{\theta=\theta_k}]=0.
\tag{43}
$$

于是加权最大似然在参考点的上升梯度为

$$
\boxed{\mathbf g_{\mathrm{var}}=\left.\mathbb E_{q_k}[w_k\nabla_\theta\log q_\theta]\right|_{\theta_k}=\left.\mathbb E_{q_k}[A_{\mathrm{var}}\nabla_\theta\log q_\theta]\right|_{\theta_k}.}
\tag{44}
$$

保持正确率阶段：

$$
\boxed{A_{\mathrm{var}}(\gamma)=R(\gamma)\left[\frac{e^{-C(\gamma)/\eta}}{Z_k^+}-1\right].}
\tag{45}
$$

可据此研究 GRPO 兼容实现，但等价性仅证明于参考策略处，不能扩展为任意参数点的目标等价，也不意味着其他参数点绝不可能偶然相等。token 级 ratio 裁剪、组内标准差归一化、多轮更新、独立 KL 惩罚、Adam 预条件、长度归一化均需单独分析。故主算法暂命名 CFVO，而不是已确立的新 GRPO。

### 11.3 审核补充：普通参数梯度可以破坏正确性约束

即使 $q^*$ 可由模型表示，有限步投影仍可暂时降低成功率。以下为显式反例（本次复核补充）。

取三条路径，$R=(1,1,0)$，参考分布 $q_k=(0.2,0.6,0.2)$，成本 $C_1=1,C_2=1+\eta\log 3$，第三条成本任意。定理 1 产生目标分布 $q^*=(0.4,0.4,0.2)$，其成功率保持为 $0.8$。

使用三分类 softmax logits $z$ 作为参数，令 $q(z_k)=q_k$。加权最大似然的上升梯度为 $g=q^*-q_k=(0.2,-0.2,0)$；成功概率梯度为

$$
\nabla_z p=\big(q_1(1-p),q_2(1-p),-q_3p\big)=(0.04,0.12,-0.16).
$$

因此

$$
\boxed{\nabla_z p^\top g=0.04(0.2)+0.12(-0.2)=-0.016<0.}
$$

足够小的正学习率 $h$ 下，$p(z_k+hg)=0.8-0.016h+O(h^2)$，正确率反而下降。该反例说明：**保持路径目标分布的正确概率质量，并不保证普通欧氏参数梯度保持正确率。** 需要约束投影、更新验收或其他可证明的参数层机制，而非直接把理想分布的保证用于 GRPO。

## 12. 与原有 EL-GRPO 的精确联系

令 $u=1/\eta$。在有界成本下，当 $u\to0$ 时，

$$
e^{-uC}=1-uC+O(u^2),\qquad Z_k^+=1-u\mu_k^++O(u^2).
$$

因此

$$
\frac{e^{-uC}}{Z_k^+}=1+u(\mu_k^+-C)+O(u^2),
$$

$$
\boxed{A_{\mathrm{var}}=\frac{R}{\eta}(\mu_k^+-C)+O(\eta^{-2}).}
\tag{46}
$$

余项常数依赖成本界；当 $C_{\max}/\eta$ 不小，一阶近似不能视为可靠。此前 EL-GRPO 的冻结代理奖励 $U_{\mathrm{old}}=R(\kappa_0-C)$，仅当 $\kappa_0=\mu_k^+$ 时，在正比例缩放下对应上述一阶项。旧实验冻结 $\kappa_0\approx259.5765$ 并未持续满足这个条件。

原有目标的数学联系得到保留，但不能将全部实验失败归因于线性近似。对于成本高于阈值的正确样本，旧奖励可能低于错误样本。新变分优势同样允许高成本正确路径得到负值；它只在精确分布变换下通过概率重分配保证成功质量不变，不能宣称其已消除实际 GRPO 中的信用反转或正确率损失。

## 13. 参数投影误差与正确率、成本误差界

### 定理 6（投影误差的充分条件）

假设目标分布 $q^*$ 满足 $\mathcal P[q^*]=\bar p_k>0$，参数化投影为 $\widetilde q=q_{\theta_{k+1}}$，且

$$
\delta_k=D_{\mathrm{KL}}(q^*\|\widetilde q)<\infty.
$$

定义总变差 $\|p-q\|_{\mathrm{TV}}=\frac12\sum_i|p_i-q_i|$。由 Pinsker 不等式（自然对数），

$$
\|q^*-\widetilde q\|_{\mathrm{TV}}\le\sqrt{\delta_k/2}.
$$

正确性是事件 $\Gamma^+$，故

$$
\boxed{|\mathcal P[\widetilde q]-\bar p_k|\le\sqrt{\delta_k/2},\qquad \mathcal P[\widetilde q]\ge\bar p_k-\sqrt{\delta_k/2}.}
\tag{47–48}
$$

若目标预留的正确率增量满足

$$
\bar p_k-p_k\ge\sqrt{\delta_k/2},
$$

则 $\mathcal P[\widetilde q]\ge p_k$。这是充分条件，不是必要条件；$\delta_k$ 在更新后才能确定，因此不能直接把它当作可执行的事前保证。

更精确的类别信息约束为

$$
d_{\mathrm{Ber}}(\bar p_k\|\mathcal P[\widetilde q])\le\delta_k.
$$

KL 的链式分解进一步给出

$$
D_{\mathrm{KL}}(q^{+*}\|\widetilde q^+)\le\delta_k/\bar p_k.
$$

若 $C\in[C_{\min},C_{\max}]$（此处上下界覆盖两分布的成功支持集），由有界函数期望差及 Pinsker，

$$
\boxed{|\mathcal C[\widetilde q]-\mathcal C[q^*]|\le(C_{\max}-C_{\min})\sqrt{\frac{\delta_k}{2\bar p_k}}.}
\tag{49–50}
$$

有限 KL 与 $\bar p_k>0$ 保证 $\mathcal P[\widetilde q]>0$，故条件成本有定义。由此，若理想成本下降量不小于上述误差界，则投影后的成功条件成本亦不增。两个界均可能很宽松；全路径 KL 难以可靠估计，经验 KL 与真实 KL 必须区分。

## 14. 有限采样估计与可实施候选算法

给定固定前缀 $s_t$，独立采样 $G$ 条路径 $\gamma_i\sim q_k$。令 $M=\sum_iR_i$，$\widehat p_k=M/G$。若 $M>0$，定义

$$
\widehat Z_k^+=\frac1M\sum_{i=1}^G R_i e^{-C_i/\eta}.
$$

固定经验成功概率时，

$$
\boxed{\widehat w_i=1-R_i+R_i\frac{e^{-C_i/\eta}}{\widehat Z_k^+}.}
\tag{51}
$$

直接求和有 $\sum_{i:R_i=1}\widehat w_i=M$、$\sum_{i:R_i=0}\widehat w_i=G-M$，故

$$
\boxed{\frac1G\sum_i\widehat w_i=1,\qquad \frac1G\sum_iR_i\widehat w_i=\widehat p_k.}
\tag{52}
$$

经验加权成本满足与定理 3 相同的离散分布性质（每条采样路径按其样本频数计入）。由于归一化分母本身随机且与样本相关，权重及策略梯度不是一般意义上的无偏总体估计；只有在适当的大样本条件下才能讨论一致性。不同采样路径可能重复，不能把重复路径当作独立的不同逻辑解法。

数值实现：对成功样本的 $-C_i/\eta$ 使用 log-sum-exp；避免直接指数下溢。监测有效样本量 $\mathrm{ESS}=(\sum_iw_i)^2/\sum_iw_i^2$，以及成功子集 ESS。

边界规则：$M=0$ 时跳过成本变分，保留探索或正确性学习；$M=1$ 时成本变分权重均为 1；$M=G$ 时只在成功样本上倾斜，不表示总体真实正确率为 1。指定更高经验目标成功质量需要 $0<M<G$ 或另行处理边界，且属于待研究调度。

v4.0 候选训练流程（历史基础方案，v4.1 的扩展方案见 §24，尚未确定最终算法）：

```text
for training iteration k:
    freeze rollout policy q_k
    choose fixed training prefixes (initially root or non-overlapping cut)
    sample G continuations per prefix
    verify terminal reward R and measure remaining cost C
    if number of successful samples is zero:
        skip cost update; retain accuracy learning / exploration
    else:
        compute normalized variational weights with log-sum-exp
        construct target distribution (preserve or raise success mass)
        perform weighted maximum likelihood or separately tested GRPO variant
    evaluate candidate update on independent verification samples
    accept / shrink / reject according to predeclared accuracy and cost criteria
```

正确率学习及目标质量调度、拒绝更新的阈值、前缀分布、更新验收开销均需进一步设计。若将前缀作为训练条件，应固定训练/评测前缀分布，明确局部条件成功率与完整问题 Pass@1 的区别。

## 15. 与 ICLR 2026 支撑论文的关系及原创性边界

参考文献 [1] 的 Lemma 3.5 在有限时域及二元终端验证器假设下分析折扣回报。采用其理论记号，$J_d(\pi)=\mathbb E_\pi[d^{T-1}R]$，其中 $d\in(0,1)$ 为折扣因子（使用 $d$ 避免与本文件路径符号 $\gamma$ 冲突），$p=\Pr(R=1)$，$L=\mathbb E[T\mid R=1]$。有

$$
J_d(\pi)=p-(1-d)p(L-1)+O((1-d)^2).
$$

原文 Theorem 3.6 证明 Blackwell 最优策略属于准确率最大化策略中的最短成功路径策略集合；Theorem 3.8 在有限允许策略类下证明临界折扣区间的存在性。它们不等于有限步 GRPO 的成功保证。原论文的实际训练采用推理 token 折扣以及移动参考策略的 KL 正则，复现时应按其 Section 4 的实际成本口径而非仅用理论指数 $T-1$ 替代。

本研究同样追求式 (3)，但以式 (12) 为局部更新。指数形式之间有代数关系

$$
e^{-C/\eta}=d^C,\qquad d=e^{-1/\eta}.
$$

区别不是指数函数本身，而是使用折扣回报作为策略优化目标，还是显式规定成功质量、构造归一化后的目标路径分布再投影。两个目标存在数学关联，不能据此断言新的机制一定优于折扣 RL。尤其是 REPS/MPO 已有目标分布及策略投影框架，Gibbs 变分、指数倾斜、复制子演化、KL 误差界均是成熟数学结构。

| 维度 | Discounted RL | CFVO（候选） |
|---|---|---|
| 科学目标 | 正确率优先、成功路径尽可能短 | 相同 |
| 数学出发点 | Blackwell 最优性与折扣 MDP | 正确性约束变分 |
| 正确性保护 | 临界折扣区间的最优策略性质 | 精确目标分布的成功质量约束 |
| 训练机制 | Discounted GRPO | 加权最大似然投影 / GRPO 候选 |
| 实验状态 | 已有论文实证 | 尚未运行 LLM 实验 |

应将 [1] 同时列为核心理论支撑、直接实验基线和原创性审查依据；[2–5] 为数学机制的先行研究。原创性尚未成立，不能将成熟数学换一种表述即称作新定理。潜在贡献应落实为可靠的正确性约束传递、有限 Rollout 下的估计或可证伪的算法优势。

## 16. 实验验证与否决条件（候选协议）

| 阶段 | 目的 | 必要检验 |
|---|---|---|
| E1 离散路径空间 | 验证定理 1–5 | 归一化、成功质量、KL 恒等式、成本导数；反例复现 |
| E2 冻结模型前缀采样 | 测量真实成本差异 | 成功样本数、成本方差、ESS、不同前缀可压缩空间 |
| E3 参数化投影 | 验证定理 6 的适用边界 | 实际正确率、成本、投影误差与更新幅度；检验约束是否破坏 |
| E4 后训练对比 | 评估实际性能 | Accuracy–Cost Pareto 前沿、训练开销、跨任务泛化 |

训练基线：原 GRPO、原 EL-GRPO、普通长度惩罚、Discounted GRPO、无成功质量约束的 KL 路径变分、CFVO 加权最大似然、CFVO GRPO 候选。后续根据算法最终形式增加 REO-RL、AnytimeReasoner/BRPO、LASER 等直接竞争方法；其代码复现完整性需另行核查。

初期沿用项目已有 Qwen2.5-1.5B-Instruct、数学任务和固定验证器。统一基座、数据切分、采样温度、预算、评价协议，并同时报告等训练 token/FLOPs 和等采样次数结果，避免把较少训练计算误判为算法优势。报告完整问题 Pass@1、成功路径条件成本、全部轨迹平均成本、长度分布、截断与解析失败率、训练及推理开销。通过多组正则参数比较 Pareto 前沿，而非仅挑选某个最优点；采用独立验证与测试，预注册正确率非劣效界限，进行样本量和统计功效分析。

理论与实证的否决条件：若有限采样下成功样本不足、投影持续破坏正确率且无法经济地修复、或与 Discounted GRPO 及无约束变分相比无显著成本收益，则不能声称该机制解决了原问题。不得为了保留前期工作而改变验收指标。

## 17. v4.0 理论结果状态表（最新状态见 §25）

| 编号 | 结论 | 当前证据 |
|---|---|---|
| T1 | 约束 KL 变分解析解与唯一性 | 已证明，有限支持集模型 |
| T2 | 成功概率严格保持 | 已证明，仅精确目标分布 |
| T3 | 成本不增及 Jeffreys 散度等式 | 已证明，仅精确目标分布 |
| T4 | 连续变分流、方差公式与支持集内极限 | 已证明，不等于实际训练动力学 |
| T5 | 指定更高成功质量的广义变分 | 已证明；目标质量实际可实现性待验证 |
| T6 | 投影误差的正确率及成本界 | 已证明为条件性充分界；真实误差估计待研究 |
| A1 | 加权最大似然作为参数投影 | 候选算法，有成熟理论依据 |
| A2 | GRPO 优势实现 | 仅参考点梯度等价已证明；训练保证待研究 |
| A3 | 低开销正确性约束传递 | 核心未解问题 |

核心数学公式：

$$
\boxed{q^{+*}=\frac{q_k^+e^{-C/\eta}}{\mathbb E_{q_k^+}[e^{-C/\eta}]}}
$$

$$
\boxed{\partial_u q_u^+=q_u^+(\mathbb E_{q_u^+}[C]-C)}
$$

$$
\boxed{\partial_u\mathbb E_{q_u^+}[C]=-\operatorname{Var}_{q_u^+}(C)}
$$

最重要的下一步：证明或构造一种在有限 Rollout 和有限训练计算下，能够使实际参数化策略逼近变分目标、且可靠控制正确率损失的机制。

## 18. v4.0 复核说明（历史记录）

本文件根据本项目上一轮完整数学讨论整理，保留其核心目标、六个定理和推导链。复核中特别修订：

1. 明确成功概率保持只适用于指定起始前缀的精确分布变换，而非任意下游前缀或实际神经网络。
2. 补充参考支持集、零成功概率、全成功概率以及目标质量为 1 的边界处理。
3. 明确 KL 投影与 GRPO 的参考点梯度等价不等于全程等价，修正上一轮“当且仅当在参考参数处”的过强表述。
4. 新增 softmax 参数梯度反例，表明概率空间中的正确性保持不传递给普通单步参数梯度。
5. 明确真实 KL 与经验 KL、总体质量与经验质量的区别；有限采样的自归一化估计不一般无偏。
6. 核对参考论文的理论指数 $T-1$ 与实际 reasoning-token 折扣的区别，并区分全路径成本与成功路径条件成本。
7. 修正将成本方差描述为真实训练压缩速度或必然递减量的潜在歧义；它只刻画理想连续变分流。

### 18.1 数值复核记录（2026-12-03）

使用 NumPy/SciPy、固定随机种子 20261203，生成 1,000 组有限离散路径分布（每组 3–30 条路径，含成功及失败样本，成本在 0–512 之间，正则系数在 60–500 之间），进行双精度数值核验。以下结果仅为数学恒等式的独立数值检查，不是 LLM 训练实验。

| 检验项目 | 最大绝对残差 / 结果 |
|---|---:|
| 目标分布归一化 | 6.67e-16 |
| 成功概率保持 | 3.34e-16 |
| 正则泛函差与 KL 恒等式 | 2.28e-13 |
| 成本下降与 Jeffreys 散度恒等式 | 2.10e-13 |
| 全部路径成本下降恒等式 | 1.21e-13 |
| 方差与成本导数（中心差分，步长 1e-7） | 4.90e-6 |
| 条件行为概率归一化 | 6.67e-16 |
| 有限样本成功质量保持 | 6.67e-16 |
| 广义目标成功质量保持 | 5.56e-16 |
| 成功条件成本不增 | 1,000/1,000 组通过 |
| 投影正确率及成本误差界 | 随机构造的近似投影中未观察到违反 |
| softmax 反例 | 初始正确率 0.8；学习率 0.01 时为 0.7998401923；导数 −0.016 |

Markdown 静态检查：73 个独立公式块，定界符、花括号及数学环境成对检查通过；不等同于实际渲染器编译验证。

未完成的验证：完整相关工作原创性审查、真实模型训练、估计器的有限样本误差与参数化正确率约束传递；未完成 Markdown 在所有第三方渲染器的实机测试。本文不构成已通过同行评审的理论或已验证的新算法。

## 19. 参考文献

[1] Ayoub, A., Asadi, K., Schuurmans, D., Szepesvári, C., & Bouyarmane, K. (2026). *Learning to Reason Efficiently with Discounted Reinforcement Learning*. ICLR 2026. [arXiv v3 全文](https://arxiv.org/html/2510.23486v3) · [arXiv](https://arxiv.org/abs/2510.23486) · [OpenReview](https://openreview.net/forum?id=R4GPttoDyn) · [AlphaXiv](https://www.alphaxiv.org/abs/2510.23486). 核心支撑：Lemma 3.5、Theorems 3.6/3.8、Section 4。

[2] Peters, J., Mülling, K., & Altun, Y. (2010). *Relative Entropy Policy Search*. AAAI. [DOI:10.1609/AAAI.V24I1.7727](https://doi.org/10.1609/AAAI.V24I1.7727).

[3] Abdolmaleki, A., Springenberg, J. T., Tassa, Y., Munos, R., Heess, N., & Riedmiller, M. (2018). *Maximum a Posteriori Policy Optimisation*. [arXiv:1806.06920](https://arxiv.org/abs/1806.06920).

[4] Peters, J., & Schaal, S. (2007). *Reinforcement Learning by Reward-Weighted Regression for Operational Space Control*. ICML, 745–750. [DOI:10.1145/1273496.1273590](https://doi.org/10.1145/1273496.1273590).

[5] Duchi, J. *Lecture Notes on Statistics and Information Theory*. [Stanford lecture notes](https://web.stanford.edu/class/stats311/lecture-notes.pdf). 相对熵、总变差与 Pinsker 不等式的数学背景。

项目内部历史文档：`PROJECT_SPEC_v2.1_FULL.md`；`PROJECT_THEORY_v3.0_ADMISSIBLE_ACTION.md`；`experiment1_kappa0_v2.json`；`summary9.19.md`。本文件不修改这些历史记录。

---

## 20. v4.1 跨学科理论分工与数学建模边界

本节整合 2026-12-04 的研究讨论。以下方法服务于已有 CFVO 数学对象，不增加与科学问题无关的物理假设。

| 阶段 | 方法及文献 | 解决的问题 | 完成情况 |
|---|---|---|---|
| S1 状态与路径 | 离散数学、有限前缀树 | token 序列、终止路径及路径概率如何严格定义 | 已建立 |
| S2 目标与可行域 | 最小作用量思想、约束变分 | 如何使正确性优先成为结构性约束 | 已建立 |
| S3 理想分布求解 | Gibbs 变分、相对熵投影 [2–5, 8] | 正确概率质量不变时的成本最优重分配 | 已证明（T1–T3） |
| S4 演化分析 | 虚时间演化、Rayleigh–Ritz [6–7] | 为何平均成本下降，支持集内极限是什么 | 理想空间已推导；非实际量子系统 |
| S5 局部行为计算 | 前缀树、动态规划、Doob 变换 [8–9] | 如何把路径权重分解为前缀行为概率 | 精确递推已建立，采样近似未解决 |
| S6 参数空间 | McLachlan、Fisher–Rao [6–7, 10–11] | 理想演化不可表示时的约束最小残差方向 | 连续层已推导，离散训练待验证 |
| S7 实际更新 | 约束 RL、信赖域、数值线性代数 [12] | 有限步长、随机估计及更新开销 | 未闭环 |

Schrödinger Bridge 提供 S2/S3/S5 的统一路径测度基础；Rayleigh–Ritz 和虚时间演化是解释与推导工具，不要求成为独立计算模块。离散欧拉–拉格朗日方程需要额外的可微状态结构 [13]，本项目暂不引入；量子计算硬件、量子干涉、物理势能等均不是本模型的假设。所有成熟数学工具须按其真实来源归属，不能直接作为原创贡献。

### 20.1 虚时间演化与 CFVO 的精确对应

在参考支持集内的正确路径子空间，定义 $\psi_\gamma=\sqrt{q_u^+(\gamma)}$，$\hat C=\operatorname{diag}(C_\gamma)$，有 $\langle\psi|\psi\rangle=1$ 和 $\mu_u^+=\langle\psi|\hat C|\psi\rangle$。由式 (30) 得

$$
\partial_u|\psi\rangle=-\tfrac12(\hat C-\mu_u^+I)|\psi\rangle.
$$

令 $u=2\tau$，则

$$
\boxed{\partial_\tau|\psi\rangle=-(\hat C-\mu_u^+I)|\psi\rangle,\qquad \partial_\tau\mu_u^+=-2\operatorname{Var}_{q_u^+}(C).}
\tag{V4.1-1}
$$

这是对角算子的归一化虚时间方程 [6]。Rayleigh–Ritz 极小值为参考支持集内最低成本 $C_{\min}$。在完整路径空间中，$\hat P_+=\operatorname{diag}(R)$ 为正交投影，$p=\langle\Psi|\hat P_+|\Psi\rangle$，$\mu^+=\langle\Psi|\hat P_+\hat C\hat P_+|\Psi\rangle/p$。即使 $[\hat P_+,\hat C]=0$，一般归一化虚时间演化也不保证 $p$ 恒定；本方法须依靠成功、失败子空间的质量约束。成本方差不保证单调下降；只有平均成本的单调不增得到证明。

### 20.2 与离散 Schrödinger Bridge 的关系

令 $\widetilde q_k=q_k e^{-RC/\eta}/\widetilde Z$，其中 $\widetilde Z=\mathbb E_{q_k}[e^{-RC/\eta}]>0$。则

$$
\eta D_{\mathrm{KL}}(q\|\widetilde q_k)=\mathcal A_k[q]+\eta\log\widetilde Z.
$$

因此式 (12) 等价于在二元终点边缘分布约束 $q(R=1)=p_k$ 下，对倾斜参考路径测度作相对熵投影。这与离散 Schrödinger Bridge 的端点约束及乘性测度变换有直接联系 [8]；不意味着需要一般双端点桥的完整求解器。多前缀条件约束必须单独分析相容性。

## 21. S5：前缀树上的精确局部变分

**状态：解析递推成立；完整树的复杂度仍指数增长，有限采样估计未解决。**

固定起始前缀 $s_0$ 和参考策略 $\pi_k$。在其可达前缀树上，定义

$$
P(s)=\mathbb E_{q_k}[R\mid s],\qquad Z_u(s)=\mathbb E_{q_k}[R e^{-u C_{\mathrm{future}}}\mid s],\qquad u=1/\eta.
$$

对非终止节点、确定性 token 转移 $s\mapsto sa$：

$$
\boxed{P(s)=\sum_a\pi_k(a\mid s)P(sa),\qquad Z_u(s)=\sum_a\pi_k(a\mid s)e^{-u c(s,a)}Z_u(sa).}
\tag{V4.1-2}
$$

终止节点满足 $P(s_T)=Z_u(s_T)=R(s_T)$；此处剩余成本为零。按全期望公式即可证明。令 $p_k=P(s_0)>0$，$Z_k^+=Z_u(s_0)/p_k$，已发生成本 $C_{\mathrm{past}}(s)$ 相对于本轮起点计算。由式 (33–35) 及可加成本得到

$$
\boxed{H(s)=1-P(s)+\frac{e^{-u C_{\mathrm{past}}(s)}Z_u(s)}{Z_k^+},\qquad \pi^*(a\mid s)=\pi_k(a\mid s)\frac{H(sa)}{H(s)}.}
\tag{V4.1-3}
$$

证明：将 $w=1-R+Re^{-uC}/Z_k^+$ 对前缀条件化；再用 $q^*(s)=q_k(s)H(s)$。在 $q_k(s)>0$ 下，固定质量、有限 $u$ 的权重严格正，$H(s)>0$，且 $H(s)=\sum_a\pi_k(a\mid s)H(sa)$，故局部策略归一化，沿路径概率乘积的权重望远镜相消，终点得到精确 $q^*$。根 $H(s_0)=1$。

推广到式 (36) 的指定成功质量 $\bar p_k$（$0<p_k<1$）：

$$
H_{\bar p}(s)=\frac{1-\bar p_k}{1-p_k}[1-P(s)]+\frac{\bar p_k}{p_k}\frac{e^{-u C_{\mathrm{past}}(s)}Z_u(s)}{Z_k^+}.
$$

在 $H_{\bar p}(s)>0$ 的可达节点使用相同比值；若目标质量为 1，目标测度下不可达的失败子树不需要定义策略。上述变分保持或改变的是起始前缀的成功概率，不是每一个中间前缀的成功概率。不能把每个节点独立重新归一化所得策略拼接后直接宣称根目标仍成立。

显式有限树上的递推为 $O(|\mathcal E|)$ 时间和 $O(|\mathcal V|)$ 常规存储，而非在词表大小 $V$、时域 $T$ 上消除最坏情况的 $O(V^T)$ 规模。候选实现：共享 rollout 前缀、稀疏分支、价值估计；这些只是待研究方案，不代表已实现或已经降低总训练 FLOPs。初期无需显式树，可先使用完整路径权重。

## 22. S6：正确性约束下的 McLachlan 参数变分

**状态：局部连续模型已建立并证明以下性质；有限样本和有限步长保证仍待解决。**

### 22.1 理想流与参数化切空间

固定一个起始前缀，在参数 $\theta$ 的邻域假设路径支持集固定、分布可微、$p_\theta>0$，定义 $\mathbf z(\gamma)=\nabla_\theta\log q_\theta(\gamma)$，$\psi_\theta=\sqrt{q_\theta}$，$\mathbf v=\mathrm d\theta/\mathrm du$。理想固定成功质量的全路径流为

$$
f(\gamma)=R(\gamma)(\mu^+-C(\gamma)),\qquad \partial_u q=qf,\qquad \partial_u\psi=\tfrac12\psi f.
$$

由于 $\nabla_\theta\psi=\tfrac12\psi\mathbf z$，模型可实现的振幅流为 $\dot\psi_\theta=\tfrac12\psi_\theta\mathbf z^\top\mathbf v$。因此 McLachlan 型最小残差问题 [6–7, 10] 是

$$
\min_{\mathbf v}\|\dot\psi_\theta-\dot\psi_{\mathrm{ideal}}\|_2^2=\min_{\mathbf v}\tfrac14\mathbb E_{q_\theta}[(\mathbf z^\top\mathbf v-f)^2].
$$

定义三个量：

$$
F=\mathbb E[\mathbf z\mathbf z^\top],\qquad \mathbf g=\nabla_\theta p=\mathbb E[R\mathbf z],\qquad \mathbf b=\mathbb E[f\mathbf z]=-p\nabla_\theta\mu^+.
\tag{V4.1-4}
$$

最后一个恒等式由式 (7) 的参数链式法则或条件期望商法则得到。无约束正规方程 $F\mathbf v=\mathbf b$ 是自然梯度结构，并不自动保持正确率。

### 22.2 T8（连续参数投影）：约束方程、解析解与保证

取正定度量 $A=F$（若正定）或 $A=F+\xi I$（阻尼 $\xi>0$），并要求 $\mathbf g^\top\mathbf v=0$：

$$
\boxed{\min_{\mathbf v}\tfrac12\mathbf v^\top A\mathbf v-\mathbf b^\top\mathbf v\quad\text{s.t.}\quad \mathbf g^\top\mathbf v=0.}
\tag{V4.1-5}
$$

若 $\mathbf g\ne0$，KKT 系统为

$$
\begin{pmatrix}A&\mathbf g\\\mathbf g^\top&0\end{pmatrix}\begin{pmatrix}\mathbf v\\\lambda\end{pmatrix}=\begin{pmatrix}\mathbf b\\0\end{pmatrix}.
$$

利用 Schur 补有唯一解

$$
\boxed{\mathbf v^*=A^{-1}\mathbf b-A^{-1}\mathbf g\frac{\mathbf g^\top A^{-1}\mathbf b}{\mathbf g^\top A^{-1}\mathbf g}.}
\tag{V4.1-6}
$$

若 $\mathbf g=0$，一阶约束为空，取 $\mathbf v^*=A^{-1}\mathbf b$，但不能因此保证有限更新的正确率。阻尼时求解的是带二次参数正则的残差问题；不能将其称作未正则的精确 Fisher 投影。若沿一条可微解轨迹逐点重新求方向，且 $p>0$、相应正则条件持续成立，则

$$
\boxed{\frac{\mathrm dp}{\mathrm du}=\mathbf g^\top\mathbf v^*=0,\qquad \frac{\mathrm d\mu^+}{\mathrm du}=-\frac{\mathbf v^{*\top}A\mathbf v^*}{p}\le0.}
\tag{V4.1-7}
$$

证明：由 KKT 式左乘 $\mathbf v^{*\top}$ 得 $\mathbf v^{*\top}A\mathbf v^*=\mathbf b^\top\mathbf v^*$，再代入 $\mathbf b=-p\nabla\mu^+$。若 $\mathbf v^*\ne0$ 则成本严格下降；若为零，则在当前度量和一阶约束下无非零下降方向。保证为连续局部结论，并不主张全局收敛，也不保证有限学习率或随机梯度下的效果。由于失败路径不一定保持不变，参数投影的全部路径成本不一定下降。

### 22.3 多前缀约束及训练分布

固定训练前缀分布 $\nu$，可分别研究总体 $p_\nu=\mathbb E_{s\sim\nu}p(s)$ 及总体成功条件成本 $\mu_\nu^+=\mathbb E_{s,\gamma}[RC]/p_\nu$。这是按成功质量加权的条件成本，不等于对每前缀条件成本均匀平均。用固定联合分布 $\nu(s)q_\theta(\gamma\mid s)$ 即可复用上式；若采用每前缀均保持目标，则令 $G=[\nabla p(s_1),\ldots,\nabla p(s_m)]$，对应 $G^\top\mathbf v=0$。当 $A$ 正定、$G$ 满列秩：

$$
\mathbf v^*=\big[A^{-1}-A^{-1}G(G^\top A^{-1}G)^{-1}G^\top A^{-1}\big]\mathbf b.
\tag{V4.1-8}
$$

线性相关约束可用独立列基或相应伪逆处理；零方向始终满足线性等式，但可能没有有效成本下降方向。若使用总体 $\mathbf b=-p_\nu\nabla\mu_\nu^+$，并将总体正确率梯度纳入约束（或它已在列空间内），可得到相应总体连续保证。固定前缀分布的保证不等于模型改变后访问分布下的完整问题 Pass@1。嵌套前缀、多约束和共享参数的相容性仍是 P6。

## 23. S7：有限步长、采样及数值近似的数学缺口

### 23.1 T9（部分完成）：有限步长正确性充分条件

若 $\nabla p$ 在更新线段上为 $L_p$-Lipschitz，令 $\theta'=\theta+h\mathbf v$，$h>0$，由下降引理的双侧形式有

$$
p(\theta')\ge p(\theta)+h\mathbf g^\top\mathbf v-\tfrac12 L_ph^2\|\mathbf v\|^2.
$$

因此 $\mathbf g^\top\mathbf v\ge L_ph\|\mathbf v\|^2/2$ 是有限步正确率不下降的充分条件；精确切向更新只保证一阶项为零。若 $\nabla\mu^+$ 同样为 $L_\mu$-Lipschitz，则 $\nabla\mu^{+\top}\mathbf v\le-L_\mu h\|\mathbf v\|^2/2$ 是成本不增的充分条件。两条件能否同时满足取决于局部可行域。若梯度估计误差满足 $\|\widehat{\mathbf g}-\mathbf g\|\le e_g$，可将前一充分条件加强为

$$
\widehat{\mathbf g}^\top\mathbf v\ge e_g\|\mathbf v\|+\tfrac12 L_ph\|\mathbf v\|^2.
$$

这些是条件性界，不是实际算法已具备的保证；真实 $L_p,e_g$ 未知，需估计或独立验收。可研究信赖域、回缩、带正正确率裕量的更新，但本版不冻结其中一种为最终机制。

### 23.2 T7（未完成）：有限样本与稀疏成功路径

固定前缀、独立同分布采样 $G$ 次，$M\sim\operatorname{Binomial}(G,p)$。可进行非平凡成本比较的必要条件是 $M\ge2$ 且成功样本成本不全相同：

$$
\Pr(M\ge2)=1-(1-p)^G-Gp(1-p)^{G-1}.
$$

例如 $G=8,p=0.2$ 时该概率约为 49.67%。条件于 $M=m>0$，成功样本服从成功条件分布，$\widehat Z_k^+$ 为其有界随机变量均值；其条件方差为 $\operatorname{Var}_{q_k^+}(e^{-C/\eta})/m$。然而归一化权重与梯度为比值估计，自归一化不保证总体无偏；低 ESS 或重复路径可能使有效信息不足。T7 的完整验收需要估计器误差界、置信区间、采样预算控制及真实 rollout 验证，而不仅是上述二项式计算。

### 23.3 T10（未完成）：低成本 Fisher 与约束误差

对 1.5B 参数，稠密 FP32 Fisher 存储理论量为 $4(1.5\times10^9)^2=9\times10^{18}$ bytes（9 EB，十进制）。因此只考虑隐式 Fisher-vector product、共轭梯度、对角/低秩近似、阻尼或低维可训练子空间。对近似方向 $\widehat{\mathbf v}$，至少监测 KKT 残差 $\|A\widehat{\mathbf v}-\mathbf b+\widehat\lambda\mathbf g\|$、约束残差 $|\mathbf g^\top\widehat{\mathbf v}|$、成本方向导数与实际计算开销。若使用估计梯度，经验残差不等于总体残差。当前尚无经验证的低成本 Fisher 实现，也没有完整的误差传播定理。

### 23.4 T11（未完成）：正确率提升与全局目标

成本阶段固定当前成功质量，不能独立提升到受限策略类的最大成功概率。候选方案是正确性学习阶段（原始 GRPO 或同等正确性优化）与约束成本阶段交替；也可使用式 (36) 的目标成功质量提升。前者不保证每一步成本下降，后者不保证目标质量在共享参数模型内可实现。调度、停止条件、收敛性与训练计算预算尚未确定；不声称全局词典序最优已达成。

## 24. 当前算法规范（候选；不是完成版）

### 24.1 最小可运行方案 CFVO-MLE（优先验证）

输入：参考策略、固定起始前缀批、二元验证器、成本定义、组采样数、变分温度。输出：经投影的候选策略及独立评测数据。

```text
for iteration k:
    freeze reference policy q_k
    sample G independent continuations per fixed prefix s
    compute terminal R_i and actual remaining cost C_i
    if M = sum(R_i) <= 1 or successful costs are identical:
        use no cost-variation update for this group
    else:
        compute Z_hat and weights (51) via log-sum-exp
        keep empirical success mass; detach weights
    fit candidate policy by sequence-logprob-sum weighted MLE (42)
    optionally run separately specified correctness-learning update
    evaluate on independent, predeclared validation samples
    accept / shrink / reject under prespecified accuracy-cost criteria
```

注意：成本无更新组的 $w_i=1$ 并不保证有限样本 MLE 梯度恰为零（普通采样 score 有噪声）；若要真正跳过该组，须显式不计成本更新或使用零优势。多个前缀的 loss 权重、更新轮数、训练/验证切分及 non-inferiority margin 均需冻结实验协议。采用独立正确性学习或共享参数更新可能改变其它前缀；必须记录实际验证结果。候选目标是 MLE 投影，不等同于标准 GRPO。

### 24.2 增强方案 CFVO-McLachlan / CFVO-GRPO（待比较）

- CFVO-McLachlan：使用式 (V4.1-4–6) 的参数化连续变分方向，先验证小模型或低维子空间，再选择可负担的度量近似；有限步长采用预先规定的约束验收。没有真实数据时不得承诺保持正确率。
- CFVO-GRPO：使用 $A_{\mathrm{var}}=w-1$ 的参考点一阶梯度等价（式 44–45）。标准 GRPO 的裁剪、长度归一化、多轮更新、Adam 和标准差归一化改变目标或方向，须逐项消融；它是候选兼容实现，不是已确定的算法主干。
- 前缀递推增强：仅当实验显示前缀价值估计能改善样本效率或决策质量时，才引入显式树、稀疏分支或价值估计；不预设其必需。

### 24.3 实验计划及判据

| 阶段 | 目标 | 验收材料 | 当前状态 |
|---|---|---|---|
| E1 数学验证 | 核验路径解、连续投影、递推及反例 | 可重复数值检查；误差阈值 | v4.0 已复核；本版新增小型检查见 §26 |
| E2 冻结模型采样 | 测量各前缀成功率、成功成本方差、ESS、经验效率前沿 | 原始 rollout、分层统计、独立验证 | 未运行 |
| E3 参数投影 | 比较 MLE、GRPO 候选及约束投影 | 实际 p、条件/全部成本、残差、开销 | 未运行 |
| E4 后训练 | 检验与强基线的效率前沿 | 多种子、统一资源、非劣效检验、消融 | 未运行 |

基线优先级：原 GRPO、原 EL-GRPO、Discounted GRPO（核心直接对照）、无成功质量约束的同类指数变分、普通长度惩罚；随后根据最终机制补充 REO-RL、BRPO、LASER 与 ShorterBetter。需分别与成熟 REPS/MPO、约束自然梯度/CPO 比较数学机制；复现资源、版本及许可证尚需审核。核心评价是完整问题正确率（预先规定非劣效界限）及成功条件成本，必须同时报告全部成本、训练 FLOPs/生成 token、采样数、截断、解析失败率。成本优势在同等准确率/同等训练资源下评估，不能把长度下降单独当作成功。

## 25. 项目未决问题、理论验收表与下一步

| 问题 | 现有数学基础 | 尚需解决 / 验收条件 | 优先级 |
|---|---|---|---|
| P1 有限采样估计（T7） | 经验成功质量守恒、二项分布、条件均值方差 | 归一化权重及梯度误差、ESS、困难前缀采样；独立样本验证 | P0 |
| P2 参数约束传递（T8） | KL 界、softmax 反例、连续 McLachlan 证明 | 参数化实际更新的正确率和成本验证；比较普通 MLE 与约束方法 | P0 |
| P3 连续到离散（T9） | 一阶保持、Lipschitz 充分条件 | 可计算步长与随机误差控制、验收代价；不可将一阶视为有限步保证 | P0 |
| P4 低成本求解（T10） | KKT / Schur 补、阻尼与残差定义 | 近似误差传播、真实算力与内存、与简单方法的收益比较 | P1 |
| P5 正确率与成本协调（T11） | 广义目标质量变分、词典序原则 | 正确性学习及成本阶段调度、停止条件、适当的收敛分析 | P0 |
| P6 前缀局部与总体目标 | 精确 Doob 递推、多约束投影 | 固定前缀与根问题指标关系、相容性及共享参数影响 | P1 |

T1–T6 继续沿用 §17 的证明状态。T7–T11 是本项目的工作编号，不是已发表定理。T8 在明确正定度量、精确期望及连续解轨迹条件下已完成局部数学推导；T9 仅建立条件性充分界；T7、T10、T11 尚未闭环。P6 的公式仅解决固定树/局部线性约束，未解决总体最优性。

**下一阶段研究顺序（建议，不是已批准的实验配置）：**

1. E1：完成小规模精确路径与参数模型验证；冻结数学假设与误差容限。
2. E2：利用既有基座 Qwen2.5-1.5B-Instruct 冻结采样，先判断成功路径内部成本差异是否充分、有限 G 是否足以支持变分。
3. E3：先测试 CFVO-MLE 和无约束变分对照；若正确率显著下降，再优先引入约束参数投影并测量额外开销。并行审查 T7/T9。
4. E4：若 E3 支持核心机制，确定正确率学习调度、统一预算与顶会基线，开展完整后训练。若无优势或不可负担，修正/否决机制，而非改变科学问题来保留旧结论。

**阶段性可证伪假设（尚未验证）：** H-CFVO1：真实模型的固定前缀存在可利用的成功路径成本差异；H-CFVO2：显式成功质量约束比无约束倾斜更可靠地保持实际正确率；H-CFVO3：在相同训练资源下，CFVO 能在预设正确率非劣效条件下改善成本，至少与 Discounted GRPO 比较。H-CFVO2 和 H-CFVO3 不由理想分布证明自动推出。

**投稿边界：** 当前数学模型与解释体系完整到足以开始最小实验，但不能认定核心算法、全局收敛、算法原创性或 ICML 投稿要求已经完成。数学结构与先行方法相似是需要实证区分的事实，而非额外贡献。

## 26. v4.1 新增参考文献与复核记录

在 §19 的 [1–5] 基础上新增：

[6] McArdle, S., Jones, T., Endo, S., Li, Y., Benjamin, S. C., & Yuan, X. (2019). *Variational ansatz-based quantum simulation of imaginary time evolution*. npj Quantum Information 5, 75. [DOI](https://doi.org/10.1038/s41534-019-0187-2).

[7] Yuan, X., Endo, S., Zhao, Q., Li, Y., & Benjamin, S. C. (2019). *Theory of variational quantum simulation*. Quantum 3, 191. [DOI](https://doi.org/10.22331/q-2019-10-07-191).

[8] Pavon, M., & Ticozzi, F. (2010). *Discrete-time classical and quantum Markovian evolutions: Maximum entropy problems on path space*. Journal of Mathematical Physics 51, 042104. [DOI](https://doi.org/10.1063/1.3372725) · [arXiv](https://arxiv.org/abs/0811.0933).

[9] Todorov, E. (2006). *Linearly-solvable Markov decision problems*. NIPS 19. [正式会议论文](https://proceedings.neurips.cc/paper_files/paper/2006/hash/d806ca13ca3449af72a1ea5aedbed26a-Abstract.html).

[10] McLachlan, A. D. (1964). *A variational solution of the time-dependent Schrödinger equation*. Molecular Physics 8. [DOI](https://doi.org/10.1080/00268976400100041).

[11] Kakade, S. (2001). *A Natural Policy Gradient*. NIPS 14. [正式会议论文](https://papers.neurips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html).

[12] Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). *Constrained Policy Optimization*. ICML, PMLR 70, 22–31. [正式会议论文](https://proceedings.mlr.press/v70/achiam17a.html).

[13] Marsden, J. E., & West, M. (2001). *Discrete mechanics and variational integrators*. Acta Numerica 10, 357–514. [DOI](https://doi.org/10.1017/S096249290100006X).

本轮重新读取 v4.0 本地原文、`summary9.19.md` 与 v2.1 文件，并核查 [1] arXiv v3 以及新增文献 [6–13] 的出版或论文入口。新增参考文献用于方法来源，并不证明 CFVO 的原创性。没有进行完整的相关工作公式级逐项审查。

### 26.1 本次新增数值核验（2026-12-04）

环境：Python、NumPy、SciPy；`numpy.random.default_rng(20261204)`。独立构造 1,000 组深度为 3 的二叉前缀树（分支概率在 0.05–0.95，边成本为 1–14，终点含成功及失败，$u$ 在 0.01–0.1），另构造 1,000 组 12 路径、5 参数的线性 logits softmax 模型（标准正态特征，初始参数标准差 0.3，成本在 0–100，阻尼 $\xi=0.1$）。每组验证精确路径变分、树上的递推、单约束及双线性约束投影；双约束的第一列为真实成功率梯度，第二列为独立生成的随机约束方向（用于验证线性代数，不代表真实第二前缀梯度）。振幅中心差分步长 1e-6，参数方向归一化后的中心差分步长 1e-5。

| 检验项目 | 最大绝对残差 | 结果 |
|---|---:|---|
| 局部策略归一化 | 5.5511e-16 | 通过 |
| 根节点 H=1 | 4.4409e-16 | 通过 |
| 递推生成的叶路径分布 vs 直接倾斜 | 3.3307e-16 | 通过 |
| 根成功概率保持 | 4.4409e-16 | 通过 |
| 振幅演化方程（中心差分） | 2.2150e-10 | 通过 |
| 单约束残差 | 9.0810e-16 | 通过 |
| 单约束 KKT 残差 | 6.7446e-15 | 通过 |
| 单约束成本下降恒等式 | 3.4106e-13 | 通过 |
| 双约束残差 | 2.0109e-14 | 通过 |
| 双约束 KKT 残差 | 8.3267e-15 | 通过 |
| 双约束成本下降恒等式 | 2.0464e-12 | 通过 |
| 参数方向正确率导数（中心差分） | 2.2204e-11 | 通过 |
| 参数方向条件成本导数（中心差分） | 4.7179e-09 | 通过 |

全部 1,000 组单约束与双约束测试的条件成本方向导数均非正（数值容差 1e-9）。代数残差验收阈值 1e-8，有限差分残差阈值 1e-6。本节独立数值检查只支持公式在构造实例中的一致性，不构成真实 LLM、有限样本、有限学习率、多前缀相容性或训练收敛性的证明。可选复核代码：`CFVO_v4.1_math_check.py`（同版配套，使用 NumPy/SciPy）。

### 26.2 版本复核边界

本版保留 v4.0 的全部核心公式、反例、历史数值记录及参考文献，不重新宣称已解决 T7/T9/T10/T11。新增约束投影、递推、虚时间演化为对上一轮数学讨论的规范化，阻尼度量、总体条件成本口径、最小实现优先和验收阶段是本次整理采用的明确建模/工程选择。没有修改项目历史文件、启动真实模型训练、执行完整复现或完成投稿原创性审查。

静态文件检查：91 个独立公式块全部通过定界符、花括号和数学环境配对检查；原 v4.0 的 73 个公式块全部保留。UTF-8 读取和代码围栏检查通过。尚未对全部 Markdown/MathJax/KaTeX 渲染器作实际渲染测试。
