# VPR-RQ02-T002-REVIEW01 独立审核记录

审核结论为 **PASS**，针对 [PR #14](https://github.com/c15726592829-cdog/VPR/pull/14) 的固定证据提交 [a2a7fba](https://github.com/c15726592829-cdog/VPR/tree/a2a7fba9365ab2283863804440adc4d703cf576b/validation/RQ02_T002)。审批与候选方法来源为小D转交的决定及[原科研对话](https://chatgpt.com/c/6b0cd907-1f6c-83ee-8d30-d80bfe44baab)第 5、6、9 节。

| 审核项 | 结论 |
| --- | --- |
| 确定性 KL 上界 | MATHEMATICAL_PASS |
| 精确分布无关支持界 | MATHEMATICAL_PASS |
| DKW 有限样本保证 | MATHEMATICAL_PASS |
| 稀有尾部效用损失下界 | MATHEMATICAL_PASS |
| CPU 验证 | PASS |
| 实际优化效用 | LIMITED |
| DKW 一维精确对偶候选 | PRELIMINARY |
| 参数空间保证 | NOT_ESTABLISHED |
| 人工校准 | PENDING |
| 原创性 | NOT_ESTABLISHED |

## 一维凸对偶候选

对归一化成本 $X\in[0,1]$，令 $z=E_Q[e^{-tX}]$、$y=E_Q[tXe^{-tX}]$。因 $z>0$，$D_Q(t)\le\delta$ 等价于 $y+z\log z+\delta z\ge0$。候选在相同置信集合 $\mathcal P$ 上改求

$$
J(t,\delta)=\inf_{Q\in\mathcal P} (y+z\log z+\delta z)
\stackrel{?}{=}\max_{k\in[1+\delta-t,\,1+\delta]}
\left[\inf_{Q\in\mathcal P} E_Q(e^{-tX}(tX+k))-e^{k-\delta-1}\right].
$$

候选内层使用 CDF 带的上下分位数包络，对每个概率位置比较两端函数值。T003 需证明端点选择保持非递减，建立 minimax 交换、数值证书及原始可行间隙。审核者的 E001 V0 G128 原型使用 $\delta=0.1$、$\alpha=0.05$、$t\le8$、0.1 网格和原 A/B 隔离。相较 T002 截剪方法的 5.669386 token，合并候选约为 6.270090 token；64/85 个前缀参数增大，B 经验超预算为 0/85。原型为探索性，数值与候选公式来自审核报告，原型源码未随报告提供。T003 独立复算。[原型数据摘录](review01_dual_prototype.json)

## 延续

T003 在 CPU_ONLY 范围内执行，并完成 S2 收尾判断；T002 原始结果及负面结果保留。PRE01 与 E001 人工标注仍为 PENDING，已生成的私有盲审资料继续保留。需要新增 GPU、修改冻结协议、改变核心研究方向、遇到重大数据完整性问题或需要合并 PR 时停止。T003 后等待决定是否进入 S3。
