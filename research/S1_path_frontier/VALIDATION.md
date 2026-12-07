# VPR-RQ01 准备阶段核验

## LEN01 CPU 预检与 E001 接线

Linux CPU 94 项通过，Windows 93 项通过及 1 项既有 POSIX 专属用例跳过。两处原 CFVO 数学核验通过。复核 18 个 PRE01 真实前缀、288 条 PRE01 路径和 6 条 LEN01 路径的 V0/V1 接线，合成数据核对四种嵌套规模及六种配对。LEN01 在第 3 对分叉后停止，E001 为 NOT_RUN。[LEN01 归档](../../validation/RQ01_LEN01/README.md)

## CAL01 离线复算与回归

原始 PRE01 制品逐一核验，四档前沿与历史结果逐项核对。最终 Linux 服务器 CPU 回归 79 项通过，本地 Windows 78 项通过及 1 项 POSIX 专属用例跳过。两处 CFVO 原数学脚本通过。人工校准 PENDING，新增 GPU 运行和 E001 均为 NOT_RUN。[结果与日志](../../validation/RQ01_CAL01/README.md)

## PRE01 回归与真实模型工程核验

本地 58 项通过，Linux 专属信号超时测试跳过。服务器全套 59 项通过，CFVO 原数值脚本在两处均通过。独立 venv 运行单卡 PRE01 的详细实测状态、日志和报告见 [PRE01 证据](../../validation/RQ01_PRE01/README.md)。该验证不计入 E001 正式实验。

## REV01 更新

修订前 32 项测试通过。修订后 49 项通过，保留 4 项 SLSQP 试探步回截警告。新增双批覆盖精确和式、两类估计隔离、分母及分层、相对收益配对、盲审采样、导数数值核验及合成端到端测试。完整输出、环境及误差阈值见 [REV01 归档](../../validation/RQ01_REV01/README.md)。model196 本轮的只读状态见 [服务器准备](SERVER_READINESS.md)。正式采样和 GPU 推理为 NOT_RUN，真实人工校准 PENDING。

## 审核基准的历史核验

日期 2026-12-07。核验涵盖数学脚本、本地 CPU 自动测试、公开数据文件及模型元数据。三项猜想保持 EXPERIMENT_PENDING。

## CPU 数值测试

本地 Windows，Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、PyTorch 2.9.1+cpu、Transformers 4.57.6。复现命令见 [实验执行说明](../../experiments/E001/README.md)。

| 检查 | 实际结果 | 阈值 |
| --- | --- | --- |
| CFVO v4.1 原脚本，1,000 次合成树、softmax 和约束核验 | 代数最大残差 $1.02\times10^{-12}$，振幅微分 $2.22\times10^{-10}$，有限差分最大 $4.72\times10^{-9}$ | 代数 $10^{-8}$，有限差分及振幅 $10^{-6}$ |
| 概率归一化与单调性 | 权重和最大残差 $2.22\times10^{-16}$，条件成本与 KL 的单调性测试通过 | $10^{-14}$ |
| 成本导数与负方差 | $6.23\times10^{-10}$ | $10^{-7}$ |
| 独立 SLSQP 原问题、标量对偶与前沿二分 | 原问题差 $5.77\times10^{-14}$，对偶差 $8.35\times10^{-14}$ | $10^{-8}$ |
| 小 KL 展开 | $\delta=10^{-4},10^{-5},10^{-6}$ 时最大“绝对余项除以 $\delta$”为 0.081005 token | 该测试分布上小于 2 token |
| 完整与条件 KL 链式分解 | $p_0=0.2,0.7,1$ 的最大残差 $4.16\times10^{-17}$ | $10^{-14}$ |
| pytest | 32 项通过，包含边界、双批冻结、答案解析、按题分割与微型 Qwen2 CPU 后端 | 全部通过 |
| 合成流程 | 6 个合成问题、24 条合成参考、18 个前缀、36 批、432 条合成 Rollout、18 行前沿 | 批 ID、JSON Schema、重放及分析均通过 |
| 草案保护 | 用草案配置调用正式入口，加载模型或创建运行目录前被拒绝 | 必须拒绝 |

SLSQP 在 4 个内部调用位置报告试探步被边界截回。该测试的优化器成功收敛并通过原问题、对偶和 KL 约束误差检查。Windows 解析测试仅对小型受控输入禁用 POSIX 超时；正式 Linux 路径使用明确超时。微型 Qwen2 由随机权重配置在 CPU 构造，用于验证实际生成 API 忽略检查点的采样默认值。没有进行 Qwen2.5-1.5B-Instruct 推理。

## 公共资源与服务器

| 资源 | 核验 |
| --- | --- |
| Qwen2.5-1.5B-Instruct | Hugging Face revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306，公开免门禁，Apache-2.0。权重条目 3,087,467,144 字节，发布 SHA-256 为 dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee。仅下载 tokenizer/模板，已解析并核对原生 EOS/PAD；权重文件未下载、未加载。[固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) |
| GSM8K | openai/gsm8k，revision 740312add88f781978c0658806c59bc2815b9866，公开 MIT，main/train 7,473 题。已读取并校验该分片，按规则选取 15 题。[固定版本](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) |
| MATH | EleutherAI/hendrycks_math，revision 21a5633873b6a120296cce3e2df9d5550074f4a3，公开、数据卡标记 MIT，七类别 train 共 7,500 题。已读取并校验全部七个分片，按规则选取 15 题。[固定版本](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3) |
| 数据准备 | 八个分片合计 5,311,651 字节。网络读取曾超时，下载重试成功。重复从本地缓存按固定哈希组成 30 题，选题文件 SHA-256 为 491ca20154180490c5f90a83b5e83398b7f4c1311f2da1e1dcaf907e2c9dea90。30 题的 gold 答案均可提取，gold 自比对 30/30 通过。这一检查只验证输入适配。 |
| 服务器 model196 | SSH 只读核验可达。系统 Python 3.10.12，H20-3e 可枚举，驱动 595.71.05，/data1 当时约 2.4 TiB 可用，账号数据根可写。系统 Python 无 torch/transformers，检查的默认及候选缓存未发现固定 Qwen snapshot。服务器依赖和权重部署待批准，未启动 GPU 任务。 |

## 预算

| 项目 | 上限或规划 |
| --- | --- |
| 正式参考续写 | 5,760 条，2,949,120 个生成 token |
| 前缀构造 | 120 条，7,800 个生成 token |
| 合计 | 2,956,920 个生成 token，另计预填充及失败重试，GPU 时间待测 |
| 每份逐条 JSONL | 以平均输入 384 token、最大输出 512、ID 连分隔 8 字节/token、文本 6 字节/输出 token、其他字段 1 KiB/条估算，约 62 MiB |
| 保存规划 | 原始检查点及验证副本约 124 MiB。初次运行数据预留 1 GiB，覆盖前沿、前缀、校验、部分文件及文本膨胀。模型缓存另预留至少 4 GiB，CUDA 环境与包缓存另计。 |

公开数据与权重存储在仓库外。首次运行需批准实际模型、数据和验证口径，确认服务器环境及 GPU 时段。
