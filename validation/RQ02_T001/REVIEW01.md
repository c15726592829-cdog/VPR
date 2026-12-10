# VPR-RQ02-T001-REVIEW01 独立审核记录

审核状态为 **PASS**。审核对象为 [PR #13](https://github.com/c15726592829-cdog/VPR/pull/13) 的固定提交 [65352e8](https://github.com/c15726592829-cdog/VPR/tree/65352e8a747db2af141cb82f43399976e3fe9f49/validation/RQ02_T001)。审批来源为小D转交的 REVIEW01 决定与[原科研对话](https://chatgpt.com/c/6b0cd907-1f6c-83ee-8d30-d80bfe44baab)第 4、8 节。审核记录只对应上述固定提交。

| 审核项 | 结论 |
| --- | --- |
| KL 影响函数 | MATHEMATICAL_PASS |
| 内部根渐近理论 | MATHEMATICAL_PASS |
| 独立 A/B 漂移 | MATHEMATICAL_PASS |
| E001 再分析 | PASS |
| H1.2 | STRENGTHENED_EXPLORATORY_SUPPORT |
| 小样本渐近局限 | OBSERVED |
| 有限样本风险保证 | NOT_ESTABLISHED |
| 人工校准 | PENDING |
| 科学原创性 | NOT_ESTABLISHED |

## 独立精确枚举

原审核采用 $P(C=20)=0.4$、$P(C=70)=0.6$，每批八条成功成本，目标条件 KL 为 0.1 nat。A/B 两批的低成本计数独立且分别服从 $\mathrm{Binomial}(8,0.4)$。对各 A 计数求内部根，在同一参数处计算已知总体 KL 和全部独立 B 计数的经验 KL，再以二项质量求和。最后三项给定 A 存在内部根。

| 指标 | 独立审核原报告 | CPU 计数复算 | T001 Monte Carlo |
| --- | ---: | ---: | ---: |
| A 内部解概率 | 98.25% | 98.254848% | 98.38% |
| 总体严格超过 0.1 nat | 71.64% | 71.635818% | 71.79% |
| 独立 B 经验 KL 严格超过 0.1 nat | 38.93% | 38.928029% | 38.98% |
| 独立 B 经验 KL 严格超过 0.125 nat | 15.30% | 15.297080% | 14.87% |

复算用解析二点 KL 与独立求根判定事件，二项概率以有理数精确求和。同计数的 B 预算等于 A 的目标，严格超额统计排除该等号。其余阈值最近距离为 1.19e-5 nat。复算区分真实总体约束、B 经验超预算和 A/B 经验漂移。表中总体风险只属于设定的二点分布，E001 风险仍以经验诊断形式报告。

[计数状态及有理数概率](review01_exact_enumeration.json) · [复算程序](review01_enumeration.py)

## 延续要求

PRE01 的 56 条和 E001 的 192 条人审候选均保持 PENDING。T002 在 CPU_ONLY 范围内研究非渐近风险控制与收益损失，无需研究负责人重复批准。遇到需要新增 GPU、改动 E001 冻结协议、变更核心方向、重大数据完整性问题或需要合并 PR 时停止。T002 完成后将独立 PR 和证据交给小D，再送原科研对话审核。
