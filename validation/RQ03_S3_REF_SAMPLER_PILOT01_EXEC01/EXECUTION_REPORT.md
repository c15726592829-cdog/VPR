# PILOT01 EXEC01 执行报告

运行 `pilot01-exec01-001`，执行提交 `5ebc2249a04c9282ce177353fcacead32174de6a`，状态 `PILOT_EXECUTED_PENDING_REVIEW`。独立审核基线为 PILOT01-REVIEW01 的 CONDITIONAL_PASS。[PR #24](https://github.com/c15726592829-cdog/VPR/pull/24)

| 阶段 | 实际状态 | 执行数 / 上限或分母 | 外层墙钟秒 |
| --- | --- | ---: | ---: |
| C1 词表认证 | `PASS` | 18 / 18 | 109.72 |
| C2 最小采样 | `PASS` | 854 / 4096 | 281.17 |
| C3 独立回放 | `PASS` | 854 / 854 | 629.4 |
| C4 生产 Score | `PASS` | 854 / 854 | 89.02 |

C2 和 C4 的计数分别为已认证提交的 token 与已过原值门槛开始反传的位置。C3 以 C2 的实际位置为分母。全部登记的执行门槛通过，等待独立科研审核。[分段记录](execution_status.json) · [数值归档](numerical_results.json)

本轮启动的四段合计实际墙钟 1,109.32 秒，即 0.3081 H20·h 的串行占用窗口。执行前固定 D8/D48 首末 JVP 和中断核验规则。22 项相关 CPU 测试通过。历史 PRE02-EXEC01 批处理 FAIL、PRE02-EXEC02 后验限定和 56 个 FD 单档超限继续留在原归档。模型训练、正式 Fisher、参数扰动和持久更新均为 NOT_RUN。[补件协议](../../research/S3_parameter_realizability/REF_SAMPLER_PILOT01/EXEC01_PROTOCOL.md) · [CPU 日志](cpu_tests.log) · [限制](LIMITATIONS.md)
