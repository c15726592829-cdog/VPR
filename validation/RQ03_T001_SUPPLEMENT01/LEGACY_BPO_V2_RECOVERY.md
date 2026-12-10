# 旧 BPO v2 只读证据追回

状态 **PARTIAL**。历史 Run `20261203-variation-discount-step-v2` 的数据集合、4/8 互斥题顺序、原脚本和全部 148 条已存记录的种子已在授权环境核对。服务器 manifest 中的脚本 SHA-256、同名服务器原源文件及固定 Git 历史文件均为 `4a746520a2c3217186af57c6530a8dbc1e04227332b1473de544441fabb0a8cf`。种子按原 salt 与题号/阶段/重复编号推导，eval 在各臂使用相同种子，按臂、题和重复号定位缺失。[固定代码](https://github.com/c15726592829-cdog/bpo-grpo-icml/blob/c62710edcf68ea65ea784c701e42d3b6ccd824be/experiments/2026-12-03-variation-discount/one_step_native.py)

| 评价臂 | 已存 / 计划 | 缺失 |
| --- | ---: | --- |
| base | 16/16 | 0 |
| grpo | 16/16 | 0 |
| discounted_grpo | 12/16 | 末两题各两次 |
| bpo_grpo | 0/16 | 全部 |
| discounted_matched_allowance | 0/16 | 全部 |
| 总计 | 44/80 | 36 |

追回运行日志 SHA-256 `31ef85846279487358edc5e417d1afc7ffcf9bd6850bbead60e19d772e64049d`。三行日志只写过一次分叉弃权及 base/grpo 的评估完成汇总。原始轨迹已包含其后的 12 条 discounted_grpo 记录；日志未出现退出码或可核实的终止原因。终版 result.json 和同次训练更新 checkpoint 仍未找到。原始参考 checkpoint 存在，小型配置和 tokenizer 指纹已重核；权重文件存在但本轮未加载、未重算其全文件哈希。代码仅在一次更新期间临时切换权重，所有臂结束后恢复并最后写总表。现存记录不足以重建未保存的各臂实际更新状态或补齐 36 条结果。旧 v1 记录排除在对账之外。Stage 2B 未找到新增运行证据，保持 UNKNOWN。

后续如需补齐真实评价，需原授权、冻结参考资产及能恢复完全相同更新的 checkpoint 或独立复现规则，并批准 GPU 窗口。现有最低缺口为 36 个评价槽，续写上限的理论计费为 36×512 = 18,432 新 token，未计训练恢复、梯度计算、前缀及工程复核。若无法恢复同次状态，新完整 80 槽会是另一次运行，不能拼接为旧结果。实际本轮只用读文件和哈希。[逐槽记录与种子](legacy_bpo_v2_recovery.json)
