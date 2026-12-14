# 数据与数值核验边界

## 封存与身份

核对原归档 21 项（含清单自身），清单 SHA-256 为 73cbb4a6df830967e67aa33475ff7a41cc3544151d82c0528cafbea4fb609dd6。对照 768 条 CSV 与 JSON、实际分片、独立随机流及各阶段结果哈希。384 A 和 384 B，共 277,653 个原生成位置，49,152 个有限 Score 分量。两次遍历原服务器受限索引的 9,456 个对象，哈希匹配。原 65 个盲审身份与抽样规则一致，同原题和联合解码答复逐一对应。受限新队列的 130 行与原件逐一核对。[清单](FROZEN_G32_INVENTORY.json)

## 交叉验证

- 通过原实现重建 6,000 次重复，24 个区间和非正则诊断逐值匹配。各次的共同支持另作计数。原 G32 归档另有[独立 Bootstrap 算法复核](../RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/independent_bootstrap_check.json)。
- 独立从逐路径数组重建矩量，直接解可逆 Fisher 线性方程并消去单等式乘子，核对自由与混合等值方向。其余约束的方向与原档逐值核对，独立计算所有 120 组 B 成本、正确率导数及二次量。另用 SciPy 平均秩和范数核查 26 个预测视图。
- 逐格核验 94,224 行选择哈希与键，独立构造 604 个编号方案。对 32,077 个可检本地等值单元以带主元 QR 求最小范数解，验证零能量处理、插值和独立评价。四个事后方阵极端值另用 80 位算术直接解。原始记录全部留存。
- 新增独立复算使用 $\lvert a-b\rvert/(1+\lvert b\rvert)$，程序比较上限 $10^{-7}$。最大缩放残差约 $1.46\times10^{-10}$，来自插值向量。自由与混合等值直接解约 $2.14\times10^{-13}$ 以内。这里的数值核对不更改冻结检验。原归档重建检查按原环境精确比较。

## 运行记录

| 阶段 | 实际源码 | CPU 秒 | 墙钟秒 | 状态 |
| --- | --- | ---: | ---: | --- |
| inventory | [989c454881](resource_inventory_989c454881.json) | 8.039 | 8.098 | PASS |
| resampling | [7fd1e87867](resource_resampling_7fd1e87867.json) | 122.906 | 122.804 | PASS |
| restricted | [4677f781f5](resource_restricted_4677f781f5.json) | 6.608 | 6.648 | PASS |
| subsets | [bda01448e0](resource_subsets_bda01448e0.json) | 31.732 | 31.619 | PASS |
| geometry_diag | [3f81ac7f7f](resource_geometry_diag_3f81ac7f7f.json) | 0.774 | 0.659 | PASS |
| checks | [fc23ff9a38](resource_checks_fc23ff9a38.json) | 9.961 | 9.867 | PASS |
| mechanisms | [f2b774cf57](resource_mechanisms_f2b774cf57.json) | 0.845 | 0.727 | PASS |

服务器数值作业合计 180.865 CPU 秒，约 0.05024 CPU·h。重采样与私有标签核验有时间重叠。每进程限制在两个逻辑 CPU，BLAS 单线程，最多两个进程同时运行。服务端工作目录含归档包共 29,267,157 字节。原始资产为只读输入。无 GPU、生成、梯度或参数更新。

[交叉复算结果](independent_verification.json) · [高精度和语法跟进](mechanism_checks.json) · [复现](reproduction_commands.md)
