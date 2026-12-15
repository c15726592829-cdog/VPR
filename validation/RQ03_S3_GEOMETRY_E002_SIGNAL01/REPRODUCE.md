# SIGNAL01 复现与核验

在有完整 Git 历史的干净检出目录根部使用 PowerShell。Windows AMD64、Python 3.12.16、NumPy 2.2.6，回归另使用 SciPy 1.15.3、pytest 8.4.2 和已有项目依赖。无需下载模型或受限输出。

| 阶段 | 固定 Git 提交 |
|---|---|
| 输入表 | [930c2ab](https://github.com/c15726592829-cdog/VPR/commit/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0) |
| #31 基线 | [3a556ae](https://github.com/c15726592829-cdog/VPR/commit/3a556ae294f5110a604fc8b0ebca1496ccbf41e6) |
| 方案冻结 | [8d5e1f4](https://github.com/c15726592829-cdog/VPR/commit/8d5e1f455a83e9e99859af2d7e75432a63e96e9f) |
| 主程序执行 | [8f276d2](https://github.com/c15726592829-cdog/VPR/commit/8f276d2fe6306cf0e80dc277925dad4a56337804) |
| 独立实现与回归 | [e6fc168](https://github.com/c15726592829-cdog/VPR/commit/e6fc168a236179825a7fd96104e09dd42816d7b9) |
| 数值及日志 | [0d20c65](https://github.com/c15726592829-cdog/VPR/commit/0d20c65a8dcdac7a94b573562990623b695fc0ae) |

## 公共设置

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:NVIDIA_VISIBLE_DEVICES='void'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
foreach ($key in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','RAYON_NUM_THREADS','OMP_THREAD_LIMIT','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS') {
    Set-Item -Path "Env:$key" -Value '1'
}
$src='research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01'
$out='validation/RQ03_S3_GEOMETRY_E002_SIGNAL01'
```

## 在 PR 的最终归档 SHA 快速复核

```powershell
python -B "$src/check_archive.py"
python -B scripts/verify_s3.py --check-current
python -B "$src/verify.py" "$out"
python -B "$src/figures.py" "$out"
```

第一条读取 Git 对象并核验提交链、历史依赖及清单。最后两条针对干净工作区。图表若已存在按字节复核。核对退出码，非零即需检查。每个文件的 SHA-256 按 Git blob 字节计算，清单不自引用，最终 SHA 由 PR 描述给出。

## 从固定输入重算

在仅检出执行提交 `8f276d2fe6306cf0e80dc277925dad4a56337804` 的另一份干净副本中重设公共设置。执行入口检查输入与历史证据未改动，因此不能直接在含新归档的 HEAD 上生成。目标目录必须尚不存在。

```powershell
git rev-parse HEAD
$dest=Join-Path (Split-Path -Parent $PWD.Path) 'signal01-independent-run'
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_SIGNAL01.run "$dest"
```

回到最终归档副本，执行 `python -B "$src/verify.py" "$dest"`。程序读取冻结的 Git 对象。验证器独立按路径原子频数和加权二阶矩重构成功协方差，精确有理数计算条件二项参考。真实数据通过以首个成功为原点的差分协方差、不同索引和 KKT 增广方程复算，不导入主程序。检查每个合成计数、有效行、各维能量、仿真汇总、全部真实支持与可估核心量、逐题量及交换统计。缩放误差为 $|a-b|/(1+|b|)$，阈值 $10^{-8}$。

技术复算共享原始资料与 NumPy，无法验证真实数学正确性、受限模型资产、所有历史字段或总体假设。原 #31 的 512 交换 W 由主程序独立重建并与其汇总对照，未算作第二套验证器的新增实测格。

## CPU 回归

```powershell
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

与上轮同口径，排除六个历史模块。23 个相关 CPU 模块共 222 项通过，含 16 项新测试。4 条历史警告来自 SciPy SLSQP 边界裁剪，日志仅替换本地依赖目录。数学核验退出码 0。正式运行前另通过 36 项针对性测试。

## 资源与异常

- 数值库单线程。主程序报告 CPU 6.234375 秒，计时段墙钟 7.217 秒。合成计算 1.953125 CPU 秒，G32 与历史对照 3.84375 CPU 秒。独立复算 4.21875 CPU 秒，pytest 墙钟 16.07 秒。主程序状态文件前输出 9,842,358 字节。
- 归档中一次快照的工作树约 200 MB、运行目录约 10.3 MB。未系统级计量所有子进程 CPU 和峰值磁盘。未新增 GPU、模型调用、生成、反传或参数更新。
- 首次本地暂存时 Git 换行规范会改变 NPZ 容器字节。已在推送前对该类型登记二进制例外，核对 12 份输出与运行目录逐字节相同。统计数据和冻结方法未改动。未发生中止或条件替换。
