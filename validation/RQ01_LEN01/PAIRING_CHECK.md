# LEN01 token 轨迹耦合

获批后在 model196 H20 6 号卡以原冻结串行语义启动。3/72 对获得双侧输出，共同 token 前缀完全匹配 2/3，T512 提前 EOS 的 3 对中完整匹配 2/3。两对接受配对的生成长度分别为 234 和 218。其余 69 对未启动。

第 3 对为 GSM8K 2791/P0，pair_id 为 len01-45d46cb0e6e7fb46。CPU 读取两条真实 token 序列，核对前 185 token 完全相同，1 起始位置 **186** 的 token IDs 为 369 和 421。两次请求前缀 token IDs 与配对 seed 完全一致，保存的解码配置只差 max_new_tokens。T512 与 T1024 分别在 280 和 322 token 提前 EOS。运行入口已保留这一对、全部六个请求及结果，在下一对发出前按协议停止。

检查了服务器上的确切采样实现。每次调用在生成前执行 torch.manual_seed，两 cap 均走 logits processor 后的 torch.multinomial 和 EOS 停止逻辑。配置中无强制截断终答 token。由于缺少逐 token logits 和 RNG 状态，发生差异的底层原因仍为 UNRESOLVED。本次数据证明同 seed 在观察条件下可能分叉，样本不足以估计复现率。配对翻转、配对增量和同一轨迹延长解释仅使用两条完全匹配的对。

[逐对统计](paired_rollouts_audit.csv) · [配对状态](pairing_summary.json) · [CPU 采样机制检查](sampling_review.log) · [逐条与账本复核](real_run_recheck.json)
