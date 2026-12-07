# LEN01 独立审核修订映射

本分支从 PR #10 审核提交 1de10e5e4a8512b139efe6ab0ddd1045458a7091 建立。原 LEN01 的 PARTIAL PASS、第三对分叉、日志与实际发生的六次请求保留在原档。

| 审核事项 | 修订及主要证据 |
| --- | --- |
| 独立 GPU 调用无法确保相同 token 轨迹 | 一个 T1024 父轨迹，T512 只对 token IDs 截面。[运行代码](../../experiments/LEN01_R1/run.py) · [长度算子](../../experiments/LEN01_R1/design.py) |
| 保留固定模型、题目、前缀与解码设置 | PRE01 文件哈希、资产、原始 token 边界及上下文窗口复核。[环境和来源](environment.json) · [采样检查](sampling_audit.json) |
| 三条历史 T1024 全量复用或统一回退 | 仅用原始制品哈希、模型/数据 revision、前缀、seed、解码及账本验证。统一回退独立种子，原 T512 全部留在历史档。[协议](PROTOCOL.md) · [环境和来源](environment.json) |
| EOS 截面、双判和真实 GPU 请求数 | 测试提前 EOS、边界 EOS、长轨迹、无虚构 EOS 和单次请求。CPU 复验原始账本及两截面上下文。[测试](pytest.log) · [逐路径统计](paired_rollouts_audit.csv) |
| E001 跨 G 漂移可审计性 | 保留有符号漂移，增加绝对漂移、超目标幅度及比例、绝对漂移分位数。共用题级抽样索引及共同支持。[统计实现](../../experiments/E001/nested_pairs.py) · [合成核验](synthetic_nested.json) |
| 研究范围 | 同父轨迹截面诊断，独立 T512 的边际等同性需核不变性。人工盲审 PENDING，E001 仍为 draft / NOT_RUN。[限制](LIMITATIONS.md) |
