# 首轮封存与执行字节校验

运行 `e003-reproducibility-001`。按[事前协议](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/PROTOCOL.md)先生成 AB，固定 A 的逐题权重、同次增量和 A 权重在 B 上的预报。C、D 只使用另行派生的采样流。下列时间均为 UTC。

| 时间 | 可检查的事件 |
|---|---|
| 2026-12-18 06:59:34 | AB 四个工作进程开始，卡序 7、3、6、4，见[资源快照](export/AB_devices.json) |
| 2026-12-18 07:19:50 | 四个进程均返回 0，见[监测序列](export/AB_resources.json) |
| 2026-12-18 07:20:05 | 两个自动验证器完成判分，写入预测和承诺。见[日志](logs/AB.log) |
| 2026-12-19 17:23:11 | [AB 封存提交](https://github.com/c15726592829-cdog/VPR/commit/0e752751ce500fb5b2b865d33227c81fc940083e)的提交者时间。该时间不等于服务器作业结束或远程接收时间 |

[commitment.json](export/commitment.json) 的 SHA-256 为 `e171e76fa33ecf2f6cff7895d662cd6a172e19efaf170e506418df475090f6a9`。推送后读回 GitHub ref 和指定提交的文件内容，并对照远程树中十个 Git blob 及本地 SHA-256。第二批运行器再次检查同一清单。两个阶段之间的等待不计作占用 GPU。首轮和下一阶段的间隔可能伴随共享负载变化。

## 分母和资源

- 两库各 256 道。首轮按库检查 264、270 道，排除历史重叠 8、11 道和 MATH 提示过长 3 道。与既有 548 个历史题号隔离。未排查语义近重复和预训练污染。
- 128 个独立派生的批种子，每批 64 个位置，合计 8,192 条。990,880 个非填充输入、3,442,812 个实际输出，421 条触及长度限制并保留。128 和 8,192 均不能充当独立题目数。
- 四个进程合计 0.964 H20·h。按最慢进程所在阶段的监控墙钟保守计费，1,215.42 秒乘四卡，共计 1.350 H20·h。GPU 使用监测为 499 次离散观测。无论进程提前退出与否，监测都覆盖四张卡。
- [独立复算](logs/ab_check.log)重建两个模型共 1,024 个逐题预报，最大绝对误差 1.71×10⁻¹³，小于 1×10⁻⁹。Windows 和 Linux 均复算通过。属于数值核验，科学结论须由完整对照决定。

## 工程偏差

[原分析提交](https://github.com/c15726592829-cdog/VPR/commit/8185e9aa58aaebf81c885c16891966a89e229ae7)逐项将执行文件摘要对照 Git blob 摘要，初检在 experiments/CAL01/verifier.py 报错。可查[重现日志](logs/audit_eol_before.log)。Git 在 Windows 打包时有 9 个文本文件使用 CRLF。核对原执行包中的 30 项与服务器 preflight 指纹，全部相同。9 个文件均精确等于相应 Git 对象作 LF 到 CRLF 替换，另外 21 个与 Git 对象逐字节相同。

[封存版本](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/verify_e003.py)只接受[逐文件映射](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/execution_eol.json)列出的两种字节表示，并同时验证两端摘要。保留原始执行提交、源包和报错。没有修改生成、判分、抽样、预测或统计定义。Linux 全套回归见 [pytest](logs/pytest_full.log)，在原分析提交执行。封存版本另跑独立检查。
