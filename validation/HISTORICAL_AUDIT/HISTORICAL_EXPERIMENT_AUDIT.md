# VPR 历史实验完整性审计

审计日期为 2026-12-10（北京时间）。覆盖附件 11 份提示词、早期 RQ01 准备任务，以及可核对的科研讨论和后续审批。本轮只读取历史证据并复算计数。

## 审计结论

- 附件中的 11 项任务均有 Codex 接收证据。RQ02-T002、T003 的用户消息是正式审核交接，Codex 在同一轮读取了科研对话里的完整执行提示词。未发现已列任务完全没有送达的情况。
- PRE01、LEN01-R1 和 E001 均有完整运行证据。原 LEN01 在第 3 对的第 186 个 token 处分叉并按规则停止。72 对中 69 对未启动，原结果保留，批准的长度问题由 LEN01-R1 截面设计接续。独立两次生成的分叉根因仍未确定。
- E001 完成全部 23,040 条续写和 120 条参考请求。H1.1、H1.2、H1.3 各有独立 A/B 指标和结果，均属同一项探索性实验。H1.1 主预算的题均收益低于候选门槛，H1.3 方向复现证据有限。RQ02-T001 已补做 H1.2 预测稳健性分析。
- 确认两个关联的原要求覆盖缺口。RQ03-T001 已有 CPU 实测，嵌套切空间有限样本只覆盖 5 维，共享参数的多前缀只做了精确期望。另有一处 S3 回放候选文档 EOS 数字笔误，服务器和结构化结果一致。RQ03-T001 的新独立审核仍待完成。
- 人工正确性校准依然为 PENDING。PRE01 的 56 条和 E001 的 192 条是两个不同的盲审集合，均有待评审材料。探索性 V0 审批有效，确认性正确性结论仍依赖独立人工评审。

## 证据口径

适用 VPR-HIST-AUDIT01。此处保存以已核验的本地审计为起点的 Task A 扩展证据。Task B 使用独立复算，不共享验收结论。验收分数与执行状态分开，S2 效用失败不会把已执行实验变成遗漏。

“原始要求”中的 § 和行号指附件原文对应章节。附件 SHA-256 为 `bdc825615005b751ad16b26259657fdcc2fa7f64a79f95f2c5a56f01e6fc678f`。另查阅 Codex 直接收到的早期 RQ01 提示词。收件证据编号 R0–R11 和审批节点见下表，D7–D16 为认证读取确认的 GitHub 固定提交。审核与交接来自[科研对话][]。

| 状态 | 判定 |
| --- | --- |
| VERIFIED_COMPLETE | 子单元的执行及关键证据已核实，科学门槛结果另记。 |
| EXECUTED_PENDING_REVIEW | 已有完整执行制品，仍待科学审核。 |
| PARTIAL | 原承诺或证据链存在可定位的部分缺口。 |
| IMPLEMENTED_NOT_EXECUTED | 可核实实现存在，未见实际执行证据。 |
| MISSING | 明确承诺的执行内容经协议、实际计划与结构化结果交叉核对未执行。 |
| SUPERSEDED / CANCELLED | 根据明确的协议替换或取消保留历史。 |
| NOT_AUTHORIZED | 尚未获得阶段执行授权。 |
| BLOCKED | 尚缺明确人审、证据或资源等前置条件。 |
| UNKNOWN | 可访问证据不足以判定。 |

### 指令接收与版本链

Codex 聊天为「初始化 VPR 私有仓库」。以下短 ID 是该聊天的轮次标识前缀。审核来源区分原科研对话、GitHub 实验报告和实际执行证据。

| 接收编号 | 任务和附件行范围 | Codex 指令或审批证据 | 固定归档及独立审核 |
| --- | --- | --- | --- |
| R0 | 仓库初始化及早期 RQ01 准备，附件汇编之前 | 初始附件，轮次 `01a24e65-8563`、`01a24e73-89f0` | [初始 RQ01 源码与验证][Seed]。科研对话在该阶段核对准备实现并提出 REV01。 |
| R1 | REV01，39–631 | 用户直接贴入附件，轮次 `01a24ef1-49af` | [PR #7][PR7] · [证据 D7][D7]。二审 CONDITIONAL PASS。 |
| R2 | REV01 补充，632–684 | 同一轮用户正文明确列 10 项归档要求 | [PR #7][PR7] · [证据 D7][D7]。 |
| R3 | PRE01，685–1449 | 用户传入附件 `01a24f13-cd32`，共享单卡经后续指令确认 `01a24f24-461d` | [PR #8][PR8] · [证据 D8][D8]。独立审核为工程通过。 |
| R4 | CAL01，1450–2224 | 用户传入附件 `01a24f5f-aa0f`，随后明确提交有条件审批 `01a24f81-624d` | [PR #9][PR9] · [CAL01 历史证据][D9base] · [审批 D9][D9approval]。 |
| R5 | LEN01，2225–2775 | 用户传入附件 `01a24f88-5def`，GPU 授权 `01a24f95-4284` | [PR #10][PR10] · [证据 D10][D10]。独立审核 PARTIAL PASS。 |
| R6 | LEN01-R1，2776–3004 | 用户直接下达完整修订与 GPU 使用指令 `01a24fae-6d1a` | [PR #11][PR11] · [证据 D11][D11]。独立审核 PASS。 |
| R7 | E001-FREEZE，3005–3203 | 完整任务与负责人 G128、1024、单共享 H20、自启动起 120 小时审批在 `01a24fc5-1bc5`。完成后另有只归档交接 `01a25d71-df7c` | [PR #12][PR12] · [证据 D12][D12]。启动审核与最终探索性审核是两次记录。 |
| R8 | RQ02-T001，3204–3544 | 用户直接下达完整 CPU 任务 `01a25da5-8830` | [PR #13][PR13] · [证据 D13][D13]。REVIEW01 PASS，复算另归档。 |
| R9 | RQ02-T002，3545–4003 | 用户交接 T001 REVIEW01 及 CPU 授权 `01a25dbb-3c1b`。同轮按原科研对话读取 T002 完整提示词 | [PR #14][PR14] · [证据 D14][D14]。REVIEW01 PASS，实用性受限。 |
| R10 | RQ02-T003，4004–4384 | 用户交接 T002 REVIEW01 及 CPU 授权 `01a25dd5-0a46`。同轮读取 T003 完整提示词 | [PR #15][PR15] · [证据 D15][D15]。REVIEW01 PASS，两项实用门槛未达到。 |
| R11 | RQ03-T001，4385–4829 | 用户交接 T003 REVIEW01 `01a25dec-c8e0`，Codex 读取完整提示词。随后用户直接传入同题附件 `01a25df7-7535` | [PR #16][PR16] · [证据 D16][D16]。原归档待审，本轮有独立复算与部分验收。[Task B](../RQ03_T001/REVIEW01.md) |

GitHub 上 PR #7–16 仍为开放的依赖链，默认分支头为 `c8366150de416894770a2b8528c3de0b4ce892a3`。本审计逐项使用固定研究提交。D7–D16 的原始归档清单按 Git blob 字节核验，其中 CAL01 旧清单在 `24ffa2708f45472efcecd90df25e06803077f0e5` 核验，四个审批更新文件及审批决定另看 `e011b877bf1a45cdf30d1b2cf8bb7eef45606824`，两个历史版本均保留。[CAL01 审批追溯][D9approval]

### 服务器与统计复核

| Run ID | 原始执行 Commit | 本轮只读复核 |
| --- | --- | --- |
| `pre01-gpu-001` | `9070c1e7eb49f60ecb831ae59ca796b60ac1f5e9` | 索引 716/716 件匹配。1 条最小验证、24 条参考、288 条续写，313 组请求/结果，36 个 G8 批；18 前缀、6 题。 |
| `len01-gpu-001` | `92093431502816db390f37d201ad033fb431bfe9` | 索引 18/18 件匹配。6 个请求与结果、3 个双侧制品，缺完成标志与早停记录一致。 |
| `len01-r1-gpu-001` | `490b78dbafc8fd440ec52aa1ad1b9c146cdf3e2b` | 索引 215/215 件和独立完成记录匹配；69 个新请求与结果，72 个父轨迹制品中 3 个带历史来源。 |
| `e001-g128-001` | `a46821850058700f9bc136b5f71173c0e354567b` | 本轮重新哈希 192 个顶层及续写分片文件和完成记录，全部匹配。读取源记录核实 30 题、90 前缀、120 参考、23,040 续写、180 个完整 G128 批、23,160 组请求/结果，开发题 ID 交集为零。全量索引 46,513 件沿用运行时签名和历史交接验收。 |
| 人工队列 | PRE01/CAL01 和 RQ02-T002 | PRE01 队列、受限连接各 56 条，CAL01 HTML 和空白标注模板分别与归档哈希匹配。E001 私有队列 192 条，哈希与 RQ02-T002 相符。可查队列未出现人工判定，归档状态均为 PENDING。队列内容留在授权环境。 |

## 最小验收单元

### 早期 RQ01、REV01 和补充归档

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RQ01-S1-T01 | 基础数学与边界 | 初始 §§5、13。成功条件指数倾斜、零预算与饱和、条件和完整 KL、局部收益、数值一致性 | R0 | `THEORY_REVIEW.md`、`VALIDATION.md`、CFVO 和单元用例。边际收益与曲率由 REV01 另验。[Seed][] | VERIFIED_COMPLETE | — | 保留原稿与后续证明。 |
| RQ01-S1-T01 | 准备工程及候选参数 | 初始 §§6、12–16。草案、模块化入口、合成 CPU、数据/模型可用性与资源量 | R0 | `c836615` 有程序、验证与协议记录，试运行由 PRE01 执行。[Seed][] | VERIFIED_COMPLETE | 早期 G32、512 是准备草案中的候选。 | 正式口径使用 E001 冻结版本。 |
| RQ01-S1-T01 | 早期候选 5,760 条续写 | 初始 §§6、15。设计 G32、512，当前任务仅准备 | R0 | 有采样入口，原配置未按生产运行执行。后续 G128、1024 正式审批。[Seed][] · [Frozen][] | SUPERSEDED | 旧候选执行未获授权。 | 不补跑旧 G32。 |
| RQ01-S1-T01 | 对照与探索性统计 | 初始 §§7–10。Reference、Sample-Min、Mean-Length、Difficulty、Variance、局部式、精确经验前沿 | R0、R7 | E001 结果保留上述对照、A/B 分离与按题折分。[E001science][] | VERIFIED_COMPLETE | 首轮准备制品不包含真实效果量。 | 以 E001 结果验收。 |
| REV01-A01 | 计划、构造、采样、可估计、质量、阈值漏斗 | §§4.1–4.2。固定分母和排除原因，可估计与质量子群分开 | R1 | `coverage.py`、合成制品、E001 全 90 槽的覆盖率与真实复算。[D7][] · [E001coverage][] | VERIFIED_COMPLETE | — | — |
| REV01-A01 | 分层和选择诊断 | 按数据集、前缀、A 成功率区间、成功数与 ESS，比较筛选前后分布 | R1 | 合成统计和实际 `strata`、`selection_distributions`、三种达标分母。[D7][] · [E001coverage][] | VERIFIED_COMPLETE | 小层有限，推断限于对应群体。 | — |
| REV01-A01 | 理论双批可用率 | §4.3。G32、m8 的二项尾平方及测试 | R1 | `numerical_results.json`、`synthetic_test_summary.json`。概率只度量样本成功数门槛。[D7][] | VERIFIED_COMPLETE | — | — |
| REV01-A02 | A 固定参数独立 B | §5。记录实际 A/B KL、漂移、ESS、收益差及区间 | R1 | 合成端到端测试，真实 PRE01 和 E001 的 A/B 输出分开。[D7][] · [E001science][] | VERIFIED_COMPLETE | — | — |
| REV01-A02 | A、B 同预算各自求根 | §5。区分估计目标和结果字段，独立检验不回填 A | R1 | 单测、双前沿结构化记录与实际故障状态。[D7][] · [D12][] | VERIFIED_COMPLETE | — | — |
| REV01-A03 | 盲审设计与规范 | §6。分层、匿名记录、权重、标注与自动结果隔离 | R1 | 协议、抽样单测，PRE01/CAL01 已产真实队列。[D7][] · [D9base][] | VERIFIED_COMPLETE | 原阶段请求是准备。实际人工状态另见 CAL01-A2。 | — |
| REV01-A04 | H1.1 的预先判据 | §7.1。实际量级、低成本尾部、独立复现、质量覆盖及集中度 | R1 | `HYPOTHESES.md`、`ACCEPTANCE.md`、合成验收和 E001 实际主结果。[D7][] · [E001science][] | VERIFIED_COMPLETE | 门槛结果见 E001-H1.1。 | — |
| REV01-A04 | H1.2 的预先判据 | §7.2。两种 B 目标，按题交叉验证，绝对/相对误差 | R1 | 分析代码、合成回归和 E001 实际预测。[D7][] · [E001science][] | VERIFIED_COMPLETE | — | — |
| REV01-A04 | H1.3 的预先判据 | §7.3。等长 P1/P2，A 定方向，B 同预算主分析；固定参数与绝对收益补充 | R1 | 预登记协议、相对配对、零差与缺失测试；正式结果有配对分母。[D7][] · [E001science][] | VERIFIED_COMPLETE | — | — |
| REV01 | KL 前沿微分核验 | §8。一阶、二阶、有限差分、适用与退化边界 | R1 | `numerical_results.json` 保留残差和阈值，独立数学及 CFVO 日志可查。[D7][] | VERIFIED_COMPLETE | — | — |
| REV01 | 服务器只读与部署方案 | §9。GPU/CUDA、依赖、模型数据和存储，形成复现部署方案 | R1 | 只读探针、`SERVER_READINESS.md`、环境记录；当时缺服务器专用依赖和固定资产，后由 PRE01 部署。[D7][] · [D8][] | VERIFIED_COMPLETE | — | — |
| REV01 | CPU 验收及状态记录 | §§10–13。基线、全套、新增合成边界和原 CFVO，保留正式 NOT_RUN | R1 | 基线 32；最终 49 通过、4 警告；CFVO 通过。独立二审 CONDITIONAL PASS。[D7][] | VERIFIED_COMPLETE | — | — |
| REV01 补充 | 日志、验算、样本 | 要求 1–3。数学阈值与残差、失败/警告、完整出口、合成结果与小样 | R2 | `baseline_pytest.log`、`pytest.log`、`math_check.log`、`numerical_results.json`、`synthetic_sample.json`。[D7][] | VERIFIED_COMPLETE | — | — |
| REV01 补充 | 环境、命令、校验及来源 | 要求 4–6。脱敏软件版本、命令、SHA 和实际被测版本 | R2 | `environment.json`、`reproduction_commands.md`、`artifact_manifest.json` 已核对。[D7][] | VERIFIED_COMPLETE | — | — |
| REV01 补充 | 审核回应、链接、状态 | 要求 7–10。限制、逐项回应、PR 入口、项目状态、报告未上传材料 | R2 | `LIMITATIONS.md`、`REVIEW_RESPONSE.md`、PR 入口和状态记录可查。[PR7][] · [D7][] | VERIFIED_COMPLETE | 正式实验和人工结果当时尚未产生。 | — |

### PRE01 真实模型试运行

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PRE01 | 独立环境与共享资源 | §§4–6。获准单卡、隔离环境和数据缓存、可回溯依赖 | R3 | 部署和锁档、CUDA 探针、8 GiB allocator、共享 H20 实测。[D8][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 固定资产 | §7。固定 Qwen 权重、tokenizer、两数据集、分片哈希及独立题集 | R3 | 固定模型已加载；八分片通过 SHA-256，原清单 6 道开发题。后由 CAL01 与正式入口核对 E001 不重叠。[D8][] · [D9base][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 独立入口及最小检查 | §§8、9.3。先验证加载、CUDA、一条真实续写及产物/验证器 | R3 | 最小检查另 1 条，有单独计数与验证原件，随后执行完整计划。[D8][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 参考路径与前缀 | §9.2。P0/P1/P2、P1/P2 等长 64，构造不按正确或收益选择 | R3 | 6 题各 4 条参考、24 条共 1,560 token，18/18 构造。原始构造制品、前缀和账本均在索引中。[D8][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 真实续写及账本 | §§9、15。G8、512、独立 A/B、保留分母、异常停止、有限重试 | R3 | 288/288、36×8，288 个续写 seed，86,450 新 token、39 触顶，自动重试 0，服务器全部 313 条请求有效配对。[D8][] | VERIFIED_COMPLETE | 实际未触发异常停止或恢复。 | — |
| PRE01 | 非根前缀上下文 | §10.1。真实 token 分界、联合解码，正确成本及盲审隔离 | R3 | 288 条记录含上下文诊断，56 条盲审与 56 条受限链接分开，测试覆盖跨边界答案。[D8][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 完整答案与后缀对照 | §10.2。保留主验证器，额外比较完整答复、后缀及跨界解析 | R3 | `calibration_sampling_summary.json` 记录 288 条中完整回答与后缀 V0 主判的二值分歧为 0。跨界另有回归。[D8][] | VERIFIED_COMPLETE | 一致性仅涉及该开发样本与自动验证。 | — |
| PRE01 | 人工样本抽取 | §10.3。真实分层样本、入样概率、匿名 ID 与盲审材料 | R3 | 56 条真实盲审在服务器，CAL01 从框架 288 条独立重抽一致。[D8][] · [D9base][] | VERIFIED_COMPLETE | 人工判断 PENDING。 | 人工指标见 CAL01-A2。 |
| PRE01 | A 固定参数评价 | §11 A。四预算、B 固定 A 参数、实际 KL、收益、ESS 与失效原因 | R3 | 实测 `frontier_summary.json`、`coverage_summary.json`，主预算 15/18 可估计。[D8][] | VERIFIED_COMPLETE | — | — |
| PRE01 | B 各自同预算及统计限制 | §§11 B、12。独立根，试运行至少 2 成功，正式质量门槛只作诊断 | R3 | 主预算同预算也为 15/18 可估计，正式候选质量门槛诊断固定参数 0、同预算 1；保留不可估计。[D8][] | VERIFIED_COMPLETE | 六题范围仅支持工程描述。 | — |
| PRE01 | 计算与存储观测 | §13。耗时、显存、prefill/生成、吞吐、延迟、验证、分析、端到端、磁盘 | R3 | 69.33 token/s、续写 1,246.99 秒、端到端 1,290.09 秒，allocated/reserved 2.928/3.127 GiB，磁盘 8,546,753 bytes；保留额外资源外推。[PREperf][] | VERIFIED_COMPLETE | — | — |
| PRE01 | 测试、归档及移交 | §§14–20。回归、异常、完整证据和小样 | R3 | Linux 59 通过、4 警告；Windows 58 通过、1 POSIX 用例跳过、4 警告，CFVO 通过；索引 716 件全部核对；8 条脱敏真样本含答案、完整上下文、成本与类别，小样的 token IDs 可用服务器原件核对。[D8][] · [PR8][] | VERIFIED_COMPLETE | — | — |

### CAL01 正确性测量与协议准备

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CAL01 | 独立复算 PRE01 | §5。原数据、原标签、计数、成本和四档前沿 | R4 | 288 条，156 正确、60 错误、69 缺答、3 不可解析、39 触顶、15/18 可估计，逐路径复算表与日志归档。[D9base][] | VERIFIED_COMPLETE | — | — |
| CAL01-A1 | 真实盲审材料及导入 | §§6.1–6.2。56 条分层、完整上下文、权重、标签规范、双盲与裁决工具 | R4 | 17 层、56 唯一 ID、权重和 288，私有 HTML 与模板和归档哈希一致；标签导入工具及回归。[D9cal][] | VERIFIED_COMPLETE | — | — |
| CAL01-A2 | 测量误差与人工一致性 | §6.3。在有效人工标签后测加权混淆、FPR/FNR、评审一致和误差分层 | R4、探索性审批暂缓 | 双独立标注与裁决仍 PENDING，指标为空。V0 探索审批另有明确记录。[D9cal][] · [D9approval][] | BLOCKED | 尚无真实人工判断与误差结果。 | 人工评审获批并齐备后执行。 |
| CAL01-B | 双验证器对照 | §7。版本、正确率、均值/方差、低成本质量、同预算前沿及差值 | R4 | V0 156/288、V1 143/288；使用两者共同短成本阈值和共同可估计前缀，保存判决转换与差值。[D9base][] | VERIFIED_COMPLETE | 人工比较见 CAL01-A2。 | — |
| CAL01-C | 截断诊断 | §8。根/非根、数据集、逐题和前缀、终答状态、长度候选及预算 | R4 | 39/288 触顶，统计及制品归档；方案随后在 R1 上获 1024 截面证据。[D9base][] · [D11][] | VERIFIED_COMPLETE | 2048 真机数据属未授权候选。 | — |
| CAL01-D1 | KL 局部数学 | §9.1。Taylor 余项、方差比、零方差及饱和等条件 | R4 | `KL_DRIFT_ANALYSIS.md`、数学残差；RQ02-T001 后续扩大到内点影响函数分析。[D9base][] · [D13][] | VERIFIED_COMPLETE | — | — |
| CAL01-D2 | 真实漂移逐前缀和重点案例 | §9.2。成本向量、参数、权重、ESS、实际/饱和 KL、其余前缀诊断 | R4 | 重点样例 B 固定 KL 约 0.6931，结构化数据保留全前缀和退化状态。[D9base][] | VERIFIED_COMPLETE | — | — |
| CAL01 | 数据、候选协议与资源 | §§10–14。30 题及嵌套四档 G 的统计和样本规则，G64/G128 规划 | R4 | `sampling_design.json`、候选 v2、独立 QA 和多种成本情景；真机只有 PRE01 G8 输入，后续正式 E001 已跑四档嵌套分析。[D9base][] · [D12][] | VERIFIED_COMPLETE | 阶段候选由后续正式冻结更新。 | — |
| CAL01 | 测试、归档、探索性审批 | §§15–20 及后续审批。回归、复现、版本与审批隔离 | R4 | Linux 79 通过、4 警告、CFVO 通过。V0 条件批准为主，V1 辅助，人工 PENDING。既有历史记录及审批另分版本核验。[D9base][] · [D9approval][] | VERIFIED_COMPLETE | — | — |

### LEN01 与 LEN01-R1

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LEN01 | 原始独立双预算执行 | §§5–7、16。6 题、18 前缀、4 seed，每路径独立生成 512/1024，逐 token 耦合检查 | R5 | 3/72 对获双输出，2 对匹配，第三对第 186 token 分叉后停止。6 个请求，144 计划行保留 138 缺失。[LENpair][] · [D10][] | PARTIAL | 69 对依预登记未启动，分叉根因未知。 | 批准的长度问题由 R1 接续。保留旧实验。 |
| LEN01 | 原始统计与长度决策 | §§8–11。双判、翻转、截断、成本、分层和前沿 | R5 | 只有一个 GSM8K 根前缀和 1/18 共同可估计；原报告未据此选定 cap。[D10][] | SUPERSEDED | 原设计无法完成完整对照。 | 采用 R1 单轨迹截面与适用条件。 |
| LEN01 | 双验证器与跨 G 集成 | §§12–13。保留完整上下文，两判并存，跨 G 同题配对 | R5 | PRE01 288 和 LEN01 6 条 CPU 回放一致，四 G 合成测试及共同支持。真实跨 G 随 E001 完成。[LENint][] · [D10][] · [D12][] | VERIFIED_COMPLETE | — | — |
| LEN01 | 回归、资源及失败归档 | §§14–19。G64/G128 估算、完整日志、原失败证据 | R5 | Linux 94 通过、4 警告，CFVO 通过；原始服务器索引 18/18 件匹配，归档状态 EXECUTED_INCOMPLETE。[D10][] | VERIFIED_COMPLETE | 吞吐代表性与长度判断等 R1。 | — |
| LEN01-R1 | 单轨迹与截面规则 | §§2–3、5。一次 T1024，按 token ID 截断，保留 EOS，双判和父 ID | R6 | 72/72 父轨迹、144/144 截面，所有两侧同父；边界 EOS、无强制 EOS、处理器与上下文检查。[D11][] | VERIFIED_COMPLETE | 独立 T512 理论等价以 512 前的转移核不随 cap 改变为条件。 | 不用该结果关闭 GPU 分叉原因。 |
| LEN01-R1 | 全量历史复用与新预算 | §4。三条旧 T1024 按同一规则复用或都不用；不复用旧 T512 | R6 | 3 条全部合规，69 新请求，22,952 新 token。215 份索引一致；独立旧 T512 仍留原档。[D11][] | VERIFIED_COMPLETE | — | — |
| LEN01-R1 | 双判、翻转、触顶和聚类 | §6。分层与实际分母，题级配对，恢复与反向变化 | R6 | 512 触顶 14/72，1024 触顶 0/72；V0 34→42、V1 30→38（各 /72），两版均 8 恢复、0 反向。重采样按题，恢复来自两道 MATH。[LENRreport][] | VERIFIED_COMPLETE | 六题开发诊断条件。 | — |
| LEN01-R1 | 成本、前沿、资源和正式长度建议 | §§6、10。描述性比较，以截断恢复和资源选建议长度 | R6 | 平均 +31.17 token（+10.45%），V0 前沿共同 11/18，65.51 token/s。G64/G128 资源外推；建议 1024，后获批准。[LENRreport][] · [Frozen][] | VERIFIED_COMPLETE | — | — |
| LEN01-R1 | 额外跨 G KL 与测试归档 | §§7–10。符号/绝对/超额/分位数与共同 Bootstrap，CPU 回归和 CFVO | R6 | 统计只新增 CPU 核验，四档六对；Linux 103 通过、4 警告，CFVO 通过；完整制品、日志、索引和清单。[D11][] · [E001nested][] | VERIFIED_COMPLETE | — | — |

### E001 正式探索性实验

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E001-FREEZE | 审批与冻结 | §§1–3。授权才 approved，固定模型、G、cap、预算、GPU 窗口、恢复、实际 Commit/SHA | R7 | G128、1024、冻结 BF16 Qwen 固定 revision，V0 主与 V1 辅，单共享 H20 限 120 小时，正式配置绑定执行提交。旧候选保留。[Frozen][] | VERIFIED_COMPLETE | G64 备选未启用。 | — |
| E001-FREEZE | 执行前检查 | §4。锁定资产、30 题清单、与开发题隔离、独立随机流、账本、原始 token 与双判 | R7 | 预检退出 0，原始 15+15、与开发题 ID 无交，23,040 个不同续写种子，180 批完整；恢复通过代码及回归覆盖，实际未触发。[D12][] | VERIFIED_COMPLETE | — | — |
| E001 | 参考和续写 | §5。90 计划槽，23,160 请求、23,600,760 新 token 上限，无训练 | R7 | 90/90，23,040 续写+120 参考，8,087,767+7,800 新 token，续写生成 30.904 小时，调用约 31.02 小时，重试 0。[E001exec][] | VERIFIED_COMPLETE | — | — |
| E001 | 两套 A/B 估计目标 | §6。A 拟合、B 固定验证，另 A/B 分别同预算。四档 KL 和两验证器 | R7 | 固定参数与同预算的 KL、ESS、收益、区间和排除原因全有，V0 主预算均 85/90 可估计。[E001science][] | VERIFIED_COMPLETE | 权重收益适用于路径分布。 | — |
| E001-H1.1 | 增益大小、尾部与覆盖 | §6、REV-A04。质量/10% 候选门槛、低成本尾部及独立批重复 | R7 | V0 同预算 8.14%（题级 95% 区间 7.19%–9.24%），质量 80/90，联合达质量/收益/尾部 18/90；固定参数 8.61%、53/90、10/90。[E001science][] · [E001coverage][] | VERIFIED_COMPLETE | 部分探索性支持。主预算平均收益低于 10%。 | 保留主预算和原阈值。 |
| E001-H1.2 | 独立预测与稳健性 | §6、REV-A04。A 特征预测留题 B 的绝对/相对收益，两类估计、各对照 | R7、R8 | 题级 CV 全有，V0 可估计同预算相对误差加方差后 MSE 降约 35.44%；控制数据集/前缀与复拟合区间已由 RQ02-T001 补做。[E001science][] · [T001h][] | VERIFIED_COMPLETE | 较强探索性支持。独立确认性题库仍待后续阶段。 | — |
| E001-H1.3 | 同题等长前缀的独立复现 | §6、REV-A04。A 定方向，B 同预算相对收益主分析，固定参数与绝对收益补充 | R7 | V0 同预算质量群体 24/30 有效，方向 14/24；有向效应 +1.38 个百分点，归档 95% 区间约 +0.34–+2.52，独立 Bootstrap 约 +0.37–+2.57。分母、缺失与补充指标有记录。[E001science][] · [科研对话][] | VERIFIED_COMPLETE | 初步探索性支持。方向复现区间包含 50%，不支持因果解释。 | — |
| E001 | V0/V1 敏感性与共同支持 | §6。V0 主、V1 辅；共同可估计及质量群体 | R7 | 13,329/23,040 与 10,405/23,040 自动正确。逐行原标签、共同支持与题级重采样分别归档。[E001verifier][] | VERIFIED_COMPLETE | 真实数学正确性校准 PENDING。 | — |
| E001 | 嵌套 G 与 KL 漂移 | §6。G16/32/64/128、u、方差、ESS、覆盖、收益、正负/绝对/超额/分位数、题级配对 | R7 | 四档六对、两验证器、四预算；主条件 V0 四 G 共同可估计 73 前缀。[E001nested][] · [D13][] | VERIFIED_COMPLETE | G128 为有限经验参考，层级共享路径。 | — |
| E001 | 完整证据及回归 | §§7–8。配置、日志、逐路径审计、环境、计算、源、索引、哈希和复现 | R7 | Linux 106 通过、4 警告、CFVO 通过；GPU/CPU 导出均退出 0；41 项归档清单核验，46,513 原文件有元数据索引。[D12][] | VERIFIED_COMPLETE | 执行报告的 PENDING_REVIEW 是归档时点，独立科研对话随后通过。 | 如需让 GitHub 单独承载审批，追加独立审核记录并保留旧报告。 |

### RQ02-T001 有限样本估计理论

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RQ02-T001 | 输入和主数值独立复核 | §3。覆盖、收益、KL 和四档共同支持 | R8 | 23,040 路径、90 槽、85 双批，主预算 V0 的 36/85 超 0.1、30/85 绝对漂移超 0.025、17/85 超 0.125；共同 73 前缀平均绝对漂移依次 0.078718、0.037567、0.032049、0.021838。[T001e][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001-A | 固定 u 的影响函数 | §4。污染路径、中心化、渐近方差、适用假设及有限差分 | R8 | 证明及合成计算，污染有限差分最大绝对差 2.92e-9。[D13][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001-B | 内点参数渐近式 | §5。导数、线性化、方差、内部解与零成功/零方差/饱和/边界 | R8 | 理论及成立条件，经验求根严重偏离渐近方差的近饱和案例如实保留。[D13][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001-C | A/B 漂移与随机成功数 | §6。总体 KL、独立 B 偏差与两经验分布差异、条件样本数 | R8 | 条件 M 的推导，独立 A/B 的两项方差；独立精确二点枚举另归档。[T001r][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001 | 合成 CPU | §7。六种分布、固定/随机 M、p/G/预算变化，方差/偏差/覆盖与超额 | R8 | 154 单元、每格 4,000 对、616,000 对；稀有尾、退化、近饱和及异常保留。[D13][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001 | E001 四预测器 | §8。G16/32/64/128、计划分母、成功数基线/方差比/影响函数/经验律重抽 | R8 | 两验证器、全计划/共同支持，重抽以 A128 的有限经验律为参考，当前 B 成本未用于选参；报告支持外极端漂移。[T001e][] | VERIFIED_COMPLETE | 无有限样本安全结论。 | — |
| RQ02-T001 | H1.2 稳健性补充 | §9。数据集、前缀控制、题级 CV、绝对/相对、可估计和共同质量、重拟合 | R8 | 题级五折、1,000 次复拟合重抽，共同质量 43 前缀来自 25 题。固定参数可估计群体增量区间跨零。[T001h][] | VERIFIED_COMPLETE | — | — |
| RQ02-T001 | 校准候选与抽样框 | §10。V0/V1 一致与不一致、多数据集/长度/截断，人工继续 PENDING | R8 | 192 条按 23 个框架层候选和模板已归档；授权私有题目与上下文包在 T002 生成。[D13][] · [D14][] | VERIFIED_COMPLETE | 后续人工任务仍等待评审。 | — |
| RQ02-T001 | 相关性、复现与独立精确枚举归档 | §§11–14 与 REVIEW01。文献边界、测试、复现、重新精确枚举 | R8、R9 | 113 通过、1 POSIX 跳过、4 警告；CFVO 通过。源码、失败和重跑日志及独立枚举齐全。CPU 执行 `36db8fb58d5ce6cfaed291b23ccd4f0e95ad2500`。[D13][] · [T001r][] | VERIFIED_COMPLETE | 执行平台为 Windows CPU，本项历史验收未强制独立 Linux 新跑。 | — |

### RQ02-T002 风险控制

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RQ02-T002-A | 确定性界与尖锐支持界 | §5。已知有界成本、端点最坏分布、风险预算与退化处理 | R9 | Popoviciu、精确分布无关界与数值核验，独立审查 MATHEMATICAL_PASS。[D14][] | VERIFIED_COMPLETE | — | — |
| RQ02-T002-B | DKW 风险证书 | §6。分布置信集合、允许未观测支持、随机 M 与自适应选参条件 | R9 | 矩盒、截剪联合及条件风险定理，边界检验；精确 DKW 对偶原型另归档，随后由 T003 完成。[D14][] · [T002r][] | VERIFIED_COMPLETE | 参数空间与数据依赖停止不在保证范围。 | — |
| RQ02-T002-C | 稀有尾与效用下界 | §7。漏采、不可辨识、总体风险和安全收益损失 | R9 | 两总体精确低成本尾的构造及收益损失下界，报告区别各类量。[D14][] | VERIFIED_COMPLETE | — | — |
| RQ02-T002-D | 独立二点精确枚举 | §8。M8 基准、更多 M/p/KL、饱和及回归 | R9 | 全二项状态枚举复核内部解约 98.25%、总体超额约 71.64%、B 经验超额约 38.93%、B 超 0.025 约 15.30%；6×5×4 额外网格保留。[D14][] | VERIFIED_COMPLETE | — | — |
| RQ02-T002 | 独立合成与风险/收益对照 | §§9–10。八类基线、已知总体 oracle、规模/分布/风险水平、全重复分母 | R9 | 36 开发加 88 独立评价单元、63,488 次；高收益启发式总体风险、证书低效用及缺失均保留。[D14][] | VERIFIED_COMPLETE | 实用效用有限属于实验结果。 | — |
| RQ02-T002 | E001 独立 B 再分析 | §11。A 选参，B 评价，四档 G、双判、共同支持、按题 | R9 | V0 G128 截剪 DKW 题均 5.67 token、B 超额 0/85；历史无上限根与当轮截顶根的 36/85 与 17/85 区分，补充同数据对照。[D14][] | VERIFIED_COMPLETE | B 经验观测与真实总体风险的对象不同。 | — |
| RQ02-T002 | E001 私有盲审包 | §12。现有 E001 候选，准备原始上下文材料，继续保留 PRE01 人工待审 | R9 | 192 条私有审核包及 SHA-256 已核对；真实人工 PENDING。[T002packet][] | VERIFIED_COMPLETE | 人工判定取决于外部评审者。 | — |
| RQ02-T002 | 测试、文献、结果和独立审查 | §§13–16 及 REVIEW01。归档完整实证与 DKW 原型 | R9、R10 | CPU 执行 `3fb94d050eb9c31c41d18691b1ed3b3be020eb58`，118 过、1 POSIX 跳过、4 警告、CFVO 过，PASS 与原型复算可追溯。[D14][] · [T002r][] | VERIFIED_COMPLETE | — | — |

### RQ02-T003 精确分布置信集和 S2 收尾

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RQ02-T003-A/B | 凸重构和一维对偶 | §§4–5。内层存在性、可交换条件、变换及证明 | R10 | 数学证明、条件与定向证书通过独立审核。[D15][] · [T003r][] | VERIFIED_COMPLETE | — | — |
| RQ02-T003-C | 分位端点合法性和定向证书 | §6。CDF 端点内部优化、处理广义逆、原始可行和数值间隙 | R10 | 区间/舍入证书、24 独立原始核对、2,160 个证书或回退记录；开发失败及修复有记录。[D15][] | VERIFIED_COMPLETE | — | — |
| RQ02-T003-D | 复算 T002 同网格原型 | §7。V0 G128 主预算 85 前缀及 V1/四 G 比较 | R10 | 5.669386→6.270090 token，64 前缀参数提高，B 经验超额 0/85；独立复算共 3,846 个 B 评价量，最大收益/KL 差 5.68e-13 token/2.11e-15 nat。[T003r][] | VERIFIED_COMPLETE | — | — |
| RQ02-T003-E | 一个替代置信带 | §8。带未观测支持、联合覆盖、随机成功条件、A 规则先定 | R10 | 11 结点二项顺序统计量带及 Bonferroni 覆盖，和 DKW 结果分列，B 未用于择带。[D15][] | VERIFIED_COMPLETE | — | — |
| RQ02-T003 | 保守性来源与合成评价 | §§9–10。支持界/置信集/求解和 oracle、风险与效用，保留全重复及已知总体 | R10 | 48 格、7,680 次，源研究的弱效用及负结果均保留，最佳收益保留 49.05% 低于预定 60%。[D15][] | VERIFIED_COMPLETE | 门槛未达到 | 保留阴性结果。 |
| RQ02-T003 | E001 与 S2 决策 | §§11–12。两验证器、四 G、90 槽、同域根收益、交独立审核 | R10 | E001 最佳 29.97% 低于 40%；理论通过，实用估计器未接受。S2 结束，T004 明确未授权，S3 机制研究获批。[T003sum][] · [T003r][] | VERIFIED_COMPLETE | 门槛未达到 | 沿用阶段决定。 |
| RQ02-T003 | 人工状态、复现、自动化与归档 | §§13–16 及 REVIEW01。保持人审 PENDING 与负面证据 | R10、R11 | CPU 执行 `3e766855def84fde3cad56c0071daef2e075ece1`；Linux 129 通过、4 警告、CFVO 过、已归档独立复算。PRE01 56/E001 192 仍 PENDING。[D15][] | VERIFIED_COMPLETE | — | — |

### RQ03-T001 参数空间变分可实现性

| 实验编号 | 子实验 | 原始要求 | 指令接收证据 | 执行证据 | 完成状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RQ03-T001-A | 一阶变分、score 与完整路径 KL | §4。参考支持、梯度、Fisher 与自然梯度的条件 | R11 | 数学证明、固定支持可枚举模型、双精度 autograd、方向差分和 KL Hessian。[S3src][] · [D16][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-B | 几何能量损失分解 | §5。表示残差、约束损失、正交投影和伪逆条件 | R11 | 独立数值能量残差最大 4.44e-16；重复列和近奇异模型参数差异保留。[S3src][] · [D16][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-C | 单边正确性和有限步边界 | §6。等值/不下降约束、KKT、非光滑与退化边界 | R11 | 活跃集、精确小问题独立 SLSQP 核对，单边优于等值或约束空间消失的情形。[D16][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-D | 同 KL 预算下的可实现率 | §7。局部完整路径 KL、可实现率与实际匹配的边界 | R11 | 五个冻结数值预算、精确与实际匹配对照、显示一阶偏差及退化。[S3src][] · [D16][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-E | 精确反例 | §8。普通 MLE 破坏正确性、一维无安全下降方向、有限步下降 | R11 | 三种可枚举反例与差分，保留初始 MLE 的 −0.016、自由方向 −0.15 及有限步失配。[S3counter][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-F1 | 嵌套精确期望 | §9。严格嵌套、同度量与约束下优化能量单调，完整/部分/零表示 | R11 | 一个固定基库 1–7 维精确切空间，能量和有效秩完整；理论和证据均有。[S3src][] · [S3num][] | VERIFIED_COMPLETE | — | — |
| RQ03-T001-F2 | 嵌套维度的有限样本对照 | §9 行 4626–4637。对嵌套及指定边界分别检验精确期望和有限样本 | R11 | `design.json`、`experiments.py` 登记和运行的有限样本只包含 `nested_5` 这一嵌套维度，另有冲突、协同、稀有成功、近奇异单模型。精确 1–7 维和有限样本两个分支在结构化结果分开。[S3design][] · [S3fs][] | PARTIAL | 缺少同一嵌套基库跨维度的有限样本比较，不能评价扩大空间时经验方向的偏差与约束违例变化。 | 计划 M1。 |
| RQ03-T001-F3 | 共享参数多前缀的有限样本对照 | §9 行 4634–4637及 §11。多前缀共享参数，精确与有限样本各测 | R11 | 双前缀混合、总体与逐前缀约束结果仅出现在 `numerical_results.json` 的精确分支，20 个有限样本格未包含该模型。[S3code][] · [S3num][] · [S3fs][] | MISSING | 缺独立 A/B 下总体/各前缀梯度误差、约束违例、退化与权衡。 | 计划 M2。 |
| RQ03-T001-G | 经验 F、b、g 与独立 A/B | §10。普通 score/自由自然/等值/单边/MLE，原始、中心、伪逆与阻尼 | R11 | 五模型 × 四 G × 160 = 3,200 对，35,200 个方法评价。A 选方向，B 和总体各自验导数、路径残差、局部度量，零成功和失配保留。[S3fs][] | VERIFIED_COMPLETE | 样本覆盖边界见 F2/F3。S2 证书与路径收益不直接传到参数空间。 | — |
| RQ03-T001 | 多前缀总体目标及精确约束 | §11。总体成功条件成本与题均区别，总体/逐前缀约束冲突 | R11 | 双前缀固定权重例、等值/不下降/总体等组合的精确界及 SLSQP。[S3src][] · [S3num][] | VERIFIED_COMPLETE | 有限样本覆盖见 F3。 | — |
| RQ03-T001 | 可枚举 CPU 数值与回归 | §§12、15、17。冻结设计、解析/AD/差分、谱/残差/负例、文献、复现归档 | R11 | 12 模型、7 层、20 格；Windows 主计算独立重跑 3 份 JSON 一致。Linux 137 过、4 警告，CFVO 过，首次导出错误留档。CPU 执行 `1961ec7726fe127b0a2f42d08058436c0ca67773`。[D16][] | VERIFIED_COMPLETE | 本轮已独立复算并给出限定结论。 | 以审核分支附录作为复核入口。 |
| RQ03-T001 | S3-PRE01 设计及资源 | §§13–14。核验 token、停止与实际采样，估算固定方向回放与需批步骤 | R11 | 已有 23,040 序列输入可恢复、候选 12 前缀/192 路径、16/32/64 维。原始无历史 logits/log-prob，候选已有序列回放可以避免新生成。资源为估计。[S3cand][] | VERIFIED_COMPLETE | 候选文档写 21,117 EOS。原始、归档 CSV 与元数据均为 22,117 EOS、923 截断。[S3meta][] | 计划 E1，追加勘误。 |
| RQ03-T001 | 真实模型的 H3.1–H3.3 | §§13–14、18。当前只做候选，真实 LLM 前后向/参数更新/续写另审批 | R11、T003 交接 | PR #16 有理论、CPU 和候选，无真实模型计算授权或日志；H3 三项待模型验证。[D16][] | NOT_AUTHORIZED | 真实模型验证属于后续候选任务。 | 经负责人单独批准后按新协议。 |
| RQ03-T001 | 校准状态与研究交接 | §§16–18。原盲审不变，提交 PR 并交回独立审核 | R11 | 两个队列真实判定 PENDING，PR 与制品远程可查，原归档为待审，独立复算已在本轮提交。[D16][] · [Task B](../RQ03_T001/REVIEW01.md) | BLOCKED | 人工裁决依然依赖评审者。 | 按原授权状态处理。 |

## 历史讨论、未激活的分支与证据边界

| 候选或旧状态 | 分类 | 决策与处理 |
| --- | --- | --- |
| S0-T01/T02/T03 的独立阶段验收 | UNKNOWN | 已有基础定理、既有 CFVO 核验、实验管理规范及后续各自冻结协议。可查范围未见一份独立的 S0 全阶段提示词、单独运行或独立总验收。保留为文件追溯项，当前无法认定遗漏计算。[S0][] · [Roadmap][] |
| 早期 G32、512、5,760 条正式采样；CAL01 候选长度暂未定 | SUPERSEDED | 旧配置保留可追溯，正式冻结为 G128、1024，并已执行。G64 独立 GPU 运行仅是资源备选，G64 嵌套统计已完成。[Frozen][] |
| 旧 LEN01 恢复 69 对、GPU 不确定性的底层实验 | SUPERSEDED | 原方法停在预登记分叉，R1 完成修订的问题。独立短预算与截面边际的一般等价、以及底层分叉原因仍属边界。追加 GPU 实验没有单独签发。[LENpair][] · [LENRreport][] |
| CAL01 的 2048、批量生成/vLLM 的一致性 | NOT_AUTHORIZED | 候选长度/替代后台需重新审批，E001 的批准口径使用 1024 与冻结串行后端。[D9base][] · [Frozen][] |
| E001 随机排列的 20 个重叠嵌套子集、另采留出随机批、多模型和跨任务确认 | BLOCKED | SAP 把这些写作未来方案。主计划使用固定顺序嵌套；RQ02-T001 的复用经验重采样另有完整 CPU 证据。新的独立题、模型及重复生成仍需新批次与预登记。[E001sap][] · [T001e][] |
| 历史 E-S2 的附加参考生成、预算分配/梯度对照及 RQ02-T004 | NOT_AUTHORIZED | 路线候选与已批准的 T001–T003 有别。T003 后 S2 理论结束、实用估计器未接受，T004 明确未授权。保持阴性效用结论。[Roadmap][] · [T003r][] |
| S3-PRE01 实际 score、真实模型局部干预和独立再生成 | NOT_AUTHORIZED | 当前有可回放资料及候选方案。固定参考点是否与历史采样数值一致、H3.1–H3.3 仍待实际机制研究，PI 单独审批是前置条件。[S3cand][] |
| S4 最小约束更新、S5 局部推理树、S6 GRPO/DRPO 等基线和综合训练消融 | NOT_AUTHORIZED | 路线图中的后期实验以更早阶段验收为依赖；S5 本来就是条件性增强。既有 BPO/CFVO 历史与 VPR 新实验不互相追认。[Roadmap][] · [科研对话][] |

原始数据存于获准环境。审计复算使用文件元数据、去文本表及聚合统计，报告不含原始模型输出或私有路径。当前可读的 chat、GitHub 和服务器文件只能证明可追溯的记录。脱离这些证据的执行、线下人工标注及未同步审核仍为 UNKNOWN。已执行的 E001、RQ02 和 RQ03 CPU 主要结果均有正式可读制品。E001 独立审核正文在原科研对话，归档报告保留当时状态；这是审批入口的追溯差异。

下一步的验收粒度及审批依赖见 [遗漏实验补做计划](MISSING_EXPERIMENTS_PLAN.md)。



## VPR 之前的单独审计清单

范围来自历史「实验数据作用解释」「欧拉拉格朗日用于GRPO」科研对话、VPR 迁入理论，以及独立 BPO 私有仓库固定提交 `c62710edcf68ea65ea784c701e42d3b6ccd824be` 和授权历史服务器。原 9 月对话对附件的复核文字可访问，当前工具未返回附件正文。旧实验的二手统计单列，原始轨迹、运行代码和批准资料缺失处不补写。BPO 历史服务器记录复核仅输出清单、哈希和计数。原迁移清单 SHA-256 为 `c60213ab2939f176a7854aab4ba01b0a9bc647bdff59e913f8e13c793a66cafb`。

| 历史编号 | 子实验 | 原始要求 | 指令与来源 | 实际证据与归档 | 状态 | 遗漏内容 | 补救方案 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EL-GRPO-Stage-0B | Stage 0B 名称及执行映射 | 恢复确切版本和阶段对应 | 旧预算校准与工程记录可定位，未见用 Stage 0B 标识的独立协议或执行收件。 | 现有对话有旧 κ 校准 v1/v2 和 32 步 pilot，未将其与 Stage 0B 按名等同。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | UNKNOWN | 缺精确协议、阶段编号和运行标识的对应记录。 | 恢复独立任务原件后追溯。 |
| EL-GRPO-CAL-v1 | 早期 κ 校准失败 | 固定旧参考预算并检查工程完整性 | 9 月 20 日科研对话回顾首次校准失败；原执行指令未找到。 | 历史记录明确失败；2026-12 的 BPO 校准属于另一批。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 原失败日志、冻结配置和实际记录尚不可读。 | 寻回原日志；保留失败证据。 |
| EL-GRPO-CAL-v2 | 旧 K259 校准 v2 | 在 C0 的非截断成功轨迹中冻结临界成本 κ | 09-09 科研对话载用户提交报告，原 Codex 收件未找到。 | 历史复核给出 κ≈259.57645，512 截尾和成本口径；聊天附件无法直接读取。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 缺可下载原校准表、代码版本及完整截止记录。 | 追回原协议和校验文件。 |
| EL-GRPO-PILOT32 | 旧 32 步双臂 pilot | 固定参考点比较旧代理 reward 的组内信用反转 | 09-09 用户转交结果并被历史科研对话复核，原执行指令未找到。 | 历史报告每臂 32 步、1,024 轨迹、128 个 G8 组，483/483 crossing 对符合反转预测。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 原训练日志与轨迹层验证表未取得，未独立复算。 | 仅追回已有证据。 |
| EL-GRPO-E1-S42 | Experiment 1 首个长程基线 | 单 seed 下旧 EL-GRPO 代理与 Vanilla 完整 1,600 步比较 | 09-16 用户转交完整旧结果，历史科研对话有过程回顾。 | 先有 seed 42 单独历史记录，后纳入三 seed 汇总。旧日志与 checkpoint 未直接读取。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 原执行提交和单 seed 检查点索引不可核验。 | 与多 seed 归档的 seed 42 对账，避免重复计数。 |
| EL-GRPO-E1-3-SEEDS | Experiment 1／K259 三 seed | 旧代理与 Vanilla 各三种子、1,600 步及独立测试 | 09-19 用户转交 4 件，旧研究曾作独立技术复核；原附件正文当前不可读。 | 迁入 VPR v4.1 明列 6 次训练、42/42 检查点，验证成功成本 286.452→125.522，正确率 71.54%→64.63%；历史 H1/H3/H4 不支持，H2 支持，H5 不确定。 [证据](https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/theory/foundations/PROJECT_THEORY_v4.1_CFVO.md#L48) | PARTIAL | 执行有两层历史记录，原逐路径、运行代码和多 seed 结果原件未在已查范围取得。 | 以旧研究负对照引用，恢复非迁入的原始报告。 |
| EL-GRPO-E2-STAGE2A | Experiment 2 Stage 2A 四臂筛选 | 单训练 seed 下比较 κ 控制反转强度，固定其他设置 | 09-21 用户转交 3 件供审核，旧科研对话引用原报告。 | 历史报告四新臂 800/800 步、20/20 验证，测试题仍保留。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 缺原对照 manifest 与可复查训练产物，独立重算未进行。 | 追回指定版本，不把单 seed 当成确认性。 |
| EL-GRPO-E2-K512 | Stage 2A 的 K512 子臂 | 在该设计中去掉 success–failure inversion，观察成本与正确率 | 同 Stage 2A 收件。 | 历史结果无反转，成功成本约 −92.90 token、正确率 −4.56 个百分点。与四臂记录重叠。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | PARTIAL | 仍是单 seed 筛选，原样本与分析未直接核验。 | 只引用范围限定的历史结果。 |
| EL-GRPO-E2-STAGE2B | Stage 2B 的多 seed 复验 | 在另一批种子上确认 Stage 2A 无反转仍失正确率的结果 | 09-21 明确尚未启动；09-22 仍是建议。未定位其后的正式授权或执行收件。 | 未找到实际日志、种子清单或原始路径。后续 VPR 新研究未继承该 GPU 义务。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | UNKNOWN | 阶段在该时点未启动，后期情况缺证据。 | 如历史留档补充，核对授权与原件；当前不列为 VPR 漏项。 |
| EL-GRPO-VERIFIED-ACTION | 旧逻辑轨迹认证与作用量 | 离线比较 Vanilla、K259、K512 的合法结构、动作与长度 | 10 月研究对话有方案，无已送达执行和批准证据。 | 明确是建议的后续条件实验，未发现结果。 [证据](https://chatgpt.com/c/6aa07739-71d4-83ee-a291-1a731d0be351) | NOT_AUTHORIZED | 真实轨迹或新检查点回放均未批准为本轮任务。 | 保留方案，按独立研究方向决定。 |
| BPO-20261202-V1 | 首次冒烟的失败与修复 | 固定冻结模型与评估，测试采样链 | BPO 同期配置、服务器作业和 Git 证据；原任务聊天未找到。 | 首次读取数据前失败；v1r1 产生 112 条，保留旧判分和失败。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-02-server-smoke/README.md) | VERIFIED_COMPLETE | 按失败诊断及历史对照验收；成功完整冒烟另计。 | 保留失败与旧结果。 |
| BPO-20261202-V2 | 四臂概率干预与独立估值 | 根采样、分叉、两节点四臂对照、成本及正确性 | 原配置、执行 manifest、原始账本对上；原任务聊天未找到。 | v2 真实生成 128 条，4 道题。四臂每臂 8 条并保留分叉访问数，推断受成功率饱和限制。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-02-server-smoke/README.md) | VERIFIED_COMPLETE | 正式 DeepSeek/MATH 不是这个阶段的承诺。 | 保持工程解释。 |
| BPO-20261202-CAL | 校准、概率 QA 及同配置重放 | 互斥开发校准、完整词表概率检查、跨进程确定性 | 历史服务端记录与 Git 互证，原任务聊天未找到。 | 校准 16 条，12 自动正确、0 截断；概率补测总判定 false；两个进程重放彼此 32/32，与旧 v2 0/32。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-02-server-smoke/README.md) | VERIFIED_COMPLETE | 未识别原版分叉底层成因。 | 留存失败结果与保护范围。 |
| BPO-20261203-ORACLE | 折扣与全尝试成本的精确枚举 | 比较折扣奖励与全尝试成本的排序和两节点方向 | 可执行原 Git 计划；服务器训练授权与该 CPU 例分开。 | 枚举、两节点解析/差分和结构化结果均在私有祖先仓库。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-03-variation-discount/README.md) | VERIFIED_COMPLETE | 属于合成机制对照。 | 保留定义和真实模型边界。 |
| BPO-20261203-STEP-V1 | 单步对照 v1 与共同格式问题 | 共同标签/环境奖励下五组评估，保留失败 | 历史 README 的固定设计、服务器 manifest 与结果。 | 原始 32 根样本和 80 评估全部在场，有 result.json；32 训练输出均无闭合标签，严格奖励为零。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-03-variation-discount/README.md) | VERIFIED_COMPLETE | 格式失败使该版本不具目标区分力。 | 保持负面结果，不用作算法胜负。 |
| BPO-20261203-STEP-V2 | 共同格式修订 v2 单步对照 | 用冻结共同评估规则完成计划五组各 16 条，比较实际更新与预算 | 历史 README 明确 v2 修订；原执行任务消息未找到，服务器有实际执行。 | 现存 root 32、estimate 两批各 16、confirm 16、extra_root 24、eval 44；冻结 80 个评估计划，缺 result.json。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-03-variation-discount/README.md) | PARTIAL | 当前运行存档缺 36 条计划评估和完成统计，其他续跑或错误原因未核实。 | 先查其他归档与退出日志；可用已存 44 条做覆盖审计。重启模型或参数更新需新批准。 |
| BPO-DEEPSEEK-32 | 正式 32 题机制实验及训练候选 | 原计划在新模型和 MATH 上检验双分叉及等预算对照 | BPO 原计划把模型/数据锁定、正式采样与训练作为下一阶段。 | 现有报告只覆盖旧 Qwen/GSM8K 工程试验和单步对照。无可确认的正式 32 题运行证据。 [证据](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiment-plan.md) | UNKNOWN | 未确认独立授权与执行状态；VPR 未承接此配置。 | 只查原项目交接和固定制品；保持 VPR 范围。 |

**确认的历史缺口。** VPR 的两个 RQ03-T001-F CPU 覆盖缺口见 M1/M2。旧 BPO v2 有明确数据缺口，计划 80 次评估，现存运行只保存 44 次，终局结果缺失。目前无法把缺失评估判为未执行，后续同名续作及退出成因仍 UNKNOWN。该档案问题单列在 M3，既往 v1 全 80 次与 v2 的 44 次不可混用。

**历史审计与独立技术审核。** VPR 主链完成情况、门槛和两项新增缺口与 `task_inventory.json` 一致。所有状态在 Task A 的来源与范围内解释。RQ03-T001 数值有效性及真实模型准备结论另见 [独立报告](../RQ03_T001/REVIEW01.md)，历史审计不会代替该结果。

[统一研究交接](../../RESEARCH_HANDOVER_AUDIT01.md) · [源证据与审核哈希](EVIDENCE_MANIFEST.json)
[科研对话]: https://chatgpt.com/c/6b0cd907-1f6c-83ee-8d30-d80bfe44baab
[Seed]: https://github.com/c15726592829-cdog/VPR/tree/c8366150de416894770a2b8528c3de0b4ce892a3/research/S1_path_frontier
[Roadmap]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/roadmap/CFVO_RESEARCH_ROADMAP_v1.0.md
[S0]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/research/S0_foundation/README.md
[D9base]: https://github.com/c15726592829-cdog/VPR/tree/24ffa2708f45472efcecd90df25e06803077f0e5/validation/RQ01_CAL01
[D9approval]: https://github.com/c15726592829-cdog/VPR/blob/e011b877bf1a45cdf30d1b2cf8bb7eef45606824/validation/RQ01_CAL01/APPROVAL_DECISION.md
[D9cal]: https://github.com/c15726592829-cdog/VPR/blob/24ffa2708f45472efcecd90df25e06803077f0e5/validation/RQ01_CAL01/CALIBRATION_REPORT.md
[PREperf]: https://github.com/c15726592829-cdog/VPR/blob/11faecca1183c37ca0add04eabf2821517b4209d/validation/RQ01_PRE01/RESOURCE_REPORT.md
[LENpair]: https://github.com/c15726592829-cdog/VPR/blob/1de10e5e4a8512b139efe6ab0ddd1045458a7091/validation/RQ01_LEN01/PAIRING_CHECK.md
[LENint]: https://github.com/c15726592829-cdog/VPR/blob/1de10e5e4a8512b139efe6ab0ddd1045458a7091/validation/RQ01_LEN01/VERIFIER_INTEGRATION_REPORT.md
[LENRreport]: https://github.com/c15726592829-cdog/VPR/blob/c63531fb11908df5d14fe6e1f00bbd7691240871/validation/RQ01_LEN01_R1/REPORT.md
[Frozen]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/APPROVED_PROTOCOL.md
[E001exec]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/EXECUTION_REPORT.md
[E001science]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/scientific_results.json
[E001coverage]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/coverage_summary.json
[E001verifier]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/verifier_sensitivity.json
[E001nested]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/nested_sampling_summary.json
[E001sap]: https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/research/S1_path_frontier/E001_STATISTICAL_ANALYSIS_PLAN.md
[T001e]: https://github.com/c15726592829-cdog/VPR/blob/70d526d980082df85b182fed367b25510dd9c290/validation/RQ02_T001/E001_FINITE_SAMPLE_ANALYSIS.md
[T001h]: https://github.com/c15726592829-cdog/VPR/blob/70d526d980082df85b182fed367b25510dd9c290/validation/RQ02_T001/H1_2_SENSITIVITY.md
[T001r]: https://github.com/c15726592829-cdog/VPR/blob/70d526d980082df85b182fed367b25510dd9c290/validation/RQ02_T001/REVIEW01.md
[T002r]: https://github.com/c15726592829-cdog/VPR/blob/446ffa7a1b4f4618cc103ba624bbc1d006d15651/validation/RQ02_T002/REVIEW01.md
[T002packet]: https://github.com/c15726592829-cdog/VPR/blob/446ffa7a1b4f4618cc103ba624bbc1d006d15651/validation/RQ02_T002/private_packet_summary.json
[T003r]: https://github.com/c15726592829-cdog/VPR/blob/bc4aecb3f84cd273bcdc9851cdbb4baedc100bc2/validation/RQ02_T003/REVIEW01.md
[T003sum]: https://github.com/c15726592829-cdog/VPR/blob/bc4aecb3f84cd273bcdc9851cdbb4baedc100bc2/validation/RQ02_T003/S2_FINAL_SUMMARY.md
[S3src]: https://github.com/c15726592829-cdog/VPR/tree/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/research/S3_parameter_realizability/T001
[S3design]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/research/S3_parameter_realizability/T001/design.json#L550
[S3code]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/research/S3_parameter_realizability/T001/experiments.py#L260
[S3fs]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/FINITE_SAMPLE_PROJECTION_ANALYSIS.md
[S3num]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/NUMERICAL_VALIDATION_REPORT.md
[S3counter]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/COUNTEREXAMPLES.md
[S3cand]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/S3_PRE01_CANDIDATE_PROTOCOL.md#L7
[S3meta]: https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/e001_replay_metadata.json#L9
[PR7]: https://github.com/c15726592829-cdog/VPR/pull/7
[D7]: https://github.com/c15726592829-cdog/VPR/tree/7088ac121f457bd662bbf8710ffaa9d536814bda/validation/RQ01_REV01
[PR8]: https://github.com/c15726592829-cdog/VPR/pull/8
[D8]: https://github.com/c15726592829-cdog/VPR/tree/11faecca1183c37ca0add04eabf2821517b4209d/validation/RQ01_PRE01
[PR9]: https://github.com/c15726592829-cdog/VPR/pull/9
[D9]: https://github.com/c15726592829-cdog/VPR/tree/e011b877bf1a45cdf30d1b2cf8bb7eef45606824/validation/RQ01_CAL01
[PR10]: https://github.com/c15726592829-cdog/VPR/pull/10
[D10]: https://github.com/c15726592829-cdog/VPR/tree/1de10e5e4a8512b139efe6ab0ddd1045458a7091/validation/RQ01_LEN01
[PR11]: https://github.com/c15726592829-cdog/VPR/pull/11
[D11]: https://github.com/c15726592829-cdog/VPR/tree/c63531fb11908df5d14fe6e1f00bbd7691240871/validation/RQ01_LEN01_R1
[PR12]: https://github.com/c15726592829-cdog/VPR/pull/12
[D12]: https://github.com/c15726592829-cdog/VPR/tree/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001
[PR13]: https://github.com/c15726592829-cdog/VPR/pull/13
[D13]: https://github.com/c15726592829-cdog/VPR/tree/70d526d980082df85b182fed367b25510dd9c290/validation/RQ02_T001
[PR14]: https://github.com/c15726592829-cdog/VPR/pull/14
[D14]: https://github.com/c15726592829-cdog/VPR/tree/446ffa7a1b4f4618cc103ba624bbc1d006d15651/validation/RQ02_T002
[PR15]: https://github.com/c15726592829-cdog/VPR/pull/15
[D15]: https://github.com/c15726592829-cdog/VPR/tree/bc4aecb3f84cd273bcdc9851cdbb4baedc100bc2/validation/RQ02_T003
[PR16]: https://github.com/c15726592829-cdog/VPR/pull/16
[D16]: https://github.com/c15726592829-cdog/VPR/tree/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001
