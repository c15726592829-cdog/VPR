# LEN01 token 轨迹耦合

真实配对状态为 NOT_RUN。计划 72 对，两种 cap 均为 0 条已观测路径。真实前缀匹配率、提前 EOS 完整匹配率、首次差异位置和差异成因均未观测。

CPU 预检核验已构造前缀 token、配对 seed 和历史清单。CPU 测试覆盖相同提前 EOS、提前 EOS 后仍出现续写、短路径共享 512-token 前缀、长条件过早结束、首 token 不一致和已保存不耦合对的停止/重放。真实入口逐对比较 token，遇首条不匹配先保留已发生的请求及两条结果，再停止。相同 seed 只有在轨迹检查通过后才作为路径延长解释。

[全部计划槽与缺失原因](paired_rollouts_audit.csv) · [配对状态](pairing_summary.json) · [CPU 测试](pytest.log)
