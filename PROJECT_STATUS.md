# VPR 项目状态

更新于 2026-12-07。当前工作为 S1 的 [VPR-RQ01](research/S1_path_frontier/README.md)，候选算法仍为 CFVO。RQ01 数学复核、E001 工程与 CPU 核验已完成，待研究负责人验收。S0 共用基础的其余验收待办继续跟踪。

## 数学理论与复核

项目已完成基础数学建模及理想路径空间中的主要数学推导。现有理论文件记录了离散推理路径、正确性约束的路径变分问题、解析解、正确性保持与成本单调下降、变分动力学及其量子虚时间对应、McLachlan 投影、Fisher 信息几何，以及前缀树与 Doob 变换。

针对 RQ01，有限支持下的条件 KL 对偶、指数倾斜、局部渐近式、边界和完整路径 KL 已独立复核，详见 [THEORY_REVIEW.md](research/S1_path_frontier/THEORY_REVIEW.md)。原理论的其他结论和实际参数策略的可实现性仍各自需要相应证据。

## 科学猜想

[RQ01-H1.1–H1.3](research/S1_path_frontier/HYPOTHESES.md) 已预登记，均为 EXPERIMENT_PENDING。只有数学和合成测试结果，真实模型的独立验证待启动。

## 工程、实验与论文

- 已建立 S0–S6 阶段目录、实验管理规范、论文审查规则和八类 Issue 模板。
- 已建立 VPR-E001 的 [协议草案](research/S1_path_frontier/PROTOCOL.md)、[验收标准草案](research/S1_path_frontier/ACCEPTANCE.md)、[运行代码](experiments/E001/README.md) 和 [结果 schema](results/E001/schema.json)。正式实验运行数为 0，草案尚未冻结。
- CFVO 原脚本复跑通过，新测试 32 项通过，合成流程验证 432 条合成 Rollout。已核验 30 道候选数据及 tokenizer，完整模型权重和服务器运行栈尚待部署。[核验报告](research/S1_path_frontier/VALIDATION.md)
- 历史 EL-GRPO 实验作为历史资料，不计入 VPR 的正式实验和阶段验收。
- 当前无正式论文计划。

## 原始资料迁移

三份原件已从本机下载目录复制，文件名、版本和 SHA-256 均保留。若需录入新版本，应保留版本来源及审查记录。

| 资料 | 迁移位置 | SHA-256 |
| --- | --- | --- |
| 理论 v4.1 | [PROJECT_THEORY_v4.1_CFVO.md](theory/foundations/PROJECT_THEORY_v4.1_CFVO.md) | `c85e0d7c99bb6af2bcab197ff565193e53040c483ccb193b1476b7b7ed5bb99c` |
| 路线 v1.0 | [CFVO_RESEARCH_ROADMAP_v1.0.md](roadmap/CFVO_RESEARCH_ROADMAP_v1.0.md) | `a48056ae160b7e541f9adfeae9d2c4eeedda30066823b48b97cfa6a1471eb0a9` |
| 数学核验脚本 v4.1 | [CFVO_v4.1_math_check.py](validation/CFVO_v4.1_math_check.py) | `1aedee8cc20628fddebbe54c609fd588e3c3459ab1f108b6d6f6c8654e5e202b` |

## 研究待办

| 任务 | 工作 | 初始状态 |
| --- | --- | --- |
| S0-T01 | 迁移并复核现有数学理论 | 已迁移并完成 RQ01 相关独立复核，其他理论及阶段验收待办 |
| S0-T02 | 迁移研究路线文件 | 已迁移，待核对原有编号与 VPR 阶段对应关系 |
| S0-T03 | 建立正式实验管理规范 | 规范已建立，待结合 S0 协议审阅 |
| S1-T01 | 复核正确性保持的理论压缩前沿 | 复核已完成，待负责人验收 |
| S1-T02 | 开展相关工作与原创性审查 | 已完成首轮定向核查，原创性边界待评审 |
| S1-T03 | 制定并冻结 E001 实验协议 | 草案、配置、实现及 CPU 核验齐备，待负责人确认阈值、数据、验证器和资源，并冻结 |

研究顺序和阶段依赖见 [VPR 研究路线](roadmap/README.md)。
