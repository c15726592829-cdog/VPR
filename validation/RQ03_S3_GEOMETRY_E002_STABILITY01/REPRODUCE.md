# STABILITY01 复现与审核

使用含完整 Git 历史的干净检出。以下命令在仓库根目录中运行，使用 PowerShell 和激活的 Python 环境。只读固定 Git 对象及脱敏表。无需联网、模型、GPU 或盲审数据。本轮使用 Windows AMD64、Python 3.12.16、NumPy 2.2.6。回归环境另含 SciPy 1.15.3、pytest 8.4.2 和项目既有依赖。

| 环节 | Commit |
|---|---|
| G32 数据 | `930c2aba2fa638ab4b2daf4b25e5fb5892a029c0` |
| 上轮 #32 固定基线 | `d114a5c79a6e301110e5827eaea2ffca89ee024c` |
| 协议和配置 | `26e872f4887b798fe1c05d4c39124a3694220b46` |
| 实际执行与测试源码 | `bd5a4aade8a30d96b7f098ae40a022d821f24f1a` |
| 独立复算程序 | `51ed4bf0cf961fdf957a4572a2b952b972ee3bd6` |
| 数值、审计与测试日志 | `6a0a1f3529737922c3fcdfaf5f9c23ddcba22df1` |

最终报告提交见独立 PR。清单记录该提交相对 #32 的全部文件，清单本身除外，SHA-256 以 Git 对象内容计算。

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
foreach ($k in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','OMP_THREAD_LIMIT','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS') {
    Set-Item -Path "Env:$k" -Value '1'
}
$src='research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01'
$out='validation/RQ03_S3_GEOMETRY_E002_STABILITY01'
$scratch=Join-Path (Split-Path $PWD.Path -Parent) ("stability01-"+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch
```

## 直接复核归档

在 PR 最终提交检出时运行。验证器不调用主实现。按照固定键重排 768 条路径，从原始位序读取每个交换，按同题成功样本对差重建协方差。对原设计矩阵作奇异值分解，增广方程显式约束被删特征向量及通过率方向。逐一验证状态、方向读数、B 尺度、配对标志、题级风险、左右半折和分位数。缩放误差限为 $10^{-8}$。两套程序共用数值库和输入，不能验证受限资产或自动标签的真实正确性。

```powershell
python -B "$src/check_archive.py"
python -B scripts/verify_s3.py --check-current
python -B "$src/verify.py" "$out" "$scratch/check"
python -B "$src/figures.py" "$out" "$scratch"
```

`check_archive.py` 针对本次固定归档提交执行。未来追加提交后请回到本次 PR 归档 SHA 核对。本地验证目录必须新建，图表写入工作树以外。

## 重新执行主程序

在干净的执行提交 `bd5a4aade8a30d96b7f098ae40a022d821f24f1a` 副本中使用上述公共环境，输出到新的仓库外目录。不要把新运行结果写回已归档文件。运行前检查协议父提交、Git 工作区、历史输入和先前证据。

```powershell
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_STABILITY01.run "$scratch/run"
```

在最终归档副本中以相同的 `$scratch` 和公共设置复核。

```powershell
python -B "$src/verify.py" "$scratch/run" "$scratch/recheck"
```

无新增随机种子，掩码来自 TRANSFER01 冻结的 `masks.csv` 前 128 项。跨平台浮点末位和计时可能变化。没有删除任何特征方向时 CUT 与 EQ 恒等。审计程序保留所有原始严格比较并单列按代数恒等更正的标志。此规则仅适用于精确等价的子空间，不以近似数值门槛改判其他方法。

## 测试

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

- 开发时有一条三样本手算测试把 W 的分子预期写为 −1。通过样本的成本是 9、7，均值 8，两个投影为 1、2，故 $(8-9)1+(8-7)2=1$。保存[更正前复现日志](precheck_failed.log)。只修正测试预期，之后 42 项针对性测试通过，再提交并执行。未改动科学判据。
- 同上轮排除 6 个历史模型或自动微分相关模块。实际运行 24 个 CPU 模块，238 项通过，含 16 项本轮新增测试，耗时 14.06 秒。4 条 SciPy SLSQP 边界裁剪警告来自旧测试。CFVO 与既有 S3 源检查退出码 0。日志移除本地依赖前缀和行末空格，统一换行。
- 数值线程 1，主程序 4.171875 CPU 秒，计时段墙钟 5.387444 秒，独立复算进程 6.078125 CPU 秒。执行时输出约 3.44 MB。归档前工作树和工作目录的一次大小检查分别约 200.2 MB 和 4.0 MB。未做操作系统级全程峰值磁盘和所有子进程累计 CPU 计量。模型前向、采样、反传、训练、参数改动均为零。
