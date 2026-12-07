# VPR · Variational Principles of Reasoning

**推理变分原理**

> Correctness First: Finding Optimal Reasoning Paths between Solving Utility and Computational Cost.
>
> 正确性优先，在求解收益与计算成本之间寻找最优路径。

VPR 是研究大语言模型推理效率的长期科研项目。项目结合变分法、概率论、信息几何、量子变分理论、离散数学和强化学习，研究推理路径的选择及其计算成本，逐步构建有数学依据和可复现实验证据的优化算法。学术目标是形成具有独立科学贡献的 ICML 主会级研究成果。

CFVO（Correctness-First Variational Optimization）是 VPR 当前的候选算法。现有工作已建立基础数学模型并完成理想路径空间中的主要推导。已有结论依赖各自的假设，实际模型的可实现性、有限采样与离散更新仍需要分别验证。

## 研究入口

| 文档 | 用途 |
| --- | --- |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | 当前阶段、证据和待办 |
| [AGENTS.md](AGENTS.md) | 后续 AI Agent 与 Codex 的科研工作规范 |
| [roadmap/](roadmap/README.md) | S0–S6 的顺序、依赖与推进条件 |
| [theory/](theory/README.md) | 理论版本、推导和独立数学复核 |
| [research/](research/README.md) | 阶段记录、科学猜想和验收 |
| [experiments/](experiments/README.md) | 实验编号、协议冻结、运行与复现记录 |
| [papers/](papers/README.md) | 独立科学贡献与正式论文计划的审查条件 |

VPR 的正式实验编号从 `E001` 开始。历史 EL-GRPO 资料归入 [archive/](archive/README.md)。当前 [VPR-RQ01](research/S1_path_frontier/README.md) 正在进行 S1 的实验准备验收，E001 协议待冻结。
