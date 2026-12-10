# SUPPLEMENT01 CPU 执行报告

基线 `6f1da4e7e7792c7785cae815fbd04a987ad5a5c3`，负责人本轮明确批准 M1、M2 CPU 补做。协议提交 `c00ca0c669ca0f9a7db6d960c11e8258327d2d6d` 先于运行，归档使用其原设计与阈值。2026-12-10 13:13:05 北京时间启动两项单线程 Windows CPU 运行，使用 Python 3.12.16、NumPy 2.2.6。

| 项目 | 状态 | 母对 | 方向数 | 墙钟秒 | 峰值 RSS | 主结果体积 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 | COMPLETE | 640 | 49,280 | 22.66 | 819,789,824 bytes | 31,059,650 bytes |
| M2 | COMPLETE | 640 | 2,560 | 2.48 | 166,166,528 bytes | 3,994,846 bytes |

资源上限为每项 1,800 秒、8 GiB、100,000,000 bytes。三者均在限额内。M1 恢复旧五维全部母对后，仍保留每维完整的 A/B 评价及样本索引。M2 通过独立精确门槛后才开始随机样本。独立复算另用约 23.20 秒和 1.98 秒，两个初次核验失败及改正已留档。两次主科学运行均一次成功。GPU 请求、真实模型请求、权重加载和训练均为 0。

Linux CPU 原 137 项加 6 新增项，共 **143 项通过、4 条既有 SLSQP 警告**；Windows 142 通过、1 个 POSIX 用例跳过、4 条既有警告。Linux 和 Windows 的 CFVO 核验退出码均为 0。验证环境和命令见 [Linux 日志](linux_cpu_tests.log)、[Windows 日志](windows_cpu_tests.log) 和 [复现命令](reproduction_commands.md)。

[数值入口](numerical_results.json) · [M1](M1_NESTED_FINITE_SAMPLE_REPORT.md) · [M2](M2_SHARED_PREFIX_FINITE_SAMPLE_REPORT.md) · [独立复算](INDEPENDENT_RECOMPUTATION.md) · [产物清单](artifact_manifest.json)
