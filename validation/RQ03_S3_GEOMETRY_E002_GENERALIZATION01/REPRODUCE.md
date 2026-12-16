# GENERALIZATION01 复现

需要包含相应历史 Git 对象的干净检出。在仓库根目录使用 PowerShell 与激活的 Python 环境。主程序、独立复核只需要 Git、Python 和 NumPy。Windows AMD64，Python 3.12.16、NumPy 2.2.6，回归另用项目既有依赖，包括 SciPy 1.15.3 和 pytest 8.4.2。没有新采样随机数，单元测试使用固定 20261216。

| 阶段 | 固定提交 |
|---|---|
| 数据与题号清单 | `930c2aba2fa638ab4b2daf4b25e5fb5892a029c0` |
| 上轮归档 | `c6bc6d56a6bf6ca2fef77be010f723cf32cda970` |
| 协议冻结 | `2281644654934331f38573dc385ef4eeaf75929c` |
| 实际运行 | `50c0ab59884fc44a5f944eb4d6977e193fa501d8` |
| 独立复算 | `eb14eeee1a75c1972eed1cc3fdd26107fc2ffbe3` |
| 数值证据及补充描述表 | `7a89150548c620a6a29f8df70e14b07f582a99ad` |

最终报告 SHA 见独立 PR。清单只排除清单自身，校验 Git 对象内容，避免 Windows 换行差异。

## 环境

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:NVIDIA_VISIBLE_DEVICES='void'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
foreach ($k in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','OMP_THREAD_LIMIT','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS') {
    Set-Item -Path "Env:$k" -Value '1'
}
$src='research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01'
$out='validation/RQ03_S3_GEOMETRY_E002_GENERALIZATION01'
$work=Join-Path (Split-Path $PWD.Path -Parent) ("generalization01-"+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work
```

## 在本次 PR 最终归档提交核对

```powershell
python -B "$src/check_archive.py"
python -B scripts/verify_s3.py --check-current
python -B "$src/verify.py" "$out" "$work/audit.json"
python -B "$src/review_tables.py" "$out" "$work"
python -B "$src/figures.py" "$out" "$work"
```

独立程序不导入主实现。逐个重建预期的留题集合、来源数据顺序和哈希，按通过路径成对差分计算梯度，直接对 C 样本矩阵作奇异值分解，在增广等式系统中求解并在白化坐标内重建权重。复算每条读数、汇总、联合标志、题对及缺失状态。核对同来源 OTHER 对应方向摘要一致，数值结果按 $|a-b|/(1+|b|)\le10^{-8}$ 复核。两套程序共享输入与 NumPy，无法独立验证受限模型资产或自动判分本身。

`review_tables.py` 在主结果与复算后整理已登记的双向组合，另列事后单题算术贡献。后者仅说明均值对个别题的敏感性，未用于选方法、调参、改判或删除记录。出图只读既有表。

## 从固定执行提交重算

在 `50c0ab59884fc44a5f944eb4d6977e193fa501d8` 的干净副本中使用上述设置，写入仓库外的全新目录。

```powershell
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_GENERALIZATION01.run "$work/run"
```

回到本轮最终归档副本，保持同一 `$work`，用 `python -B "$src/verify.py" "$work/run" "$work/recomputed.json"` 复核。同一设备上的指纹与浮点末位都可能受库版本影响。请保留新目录，避免覆盖历史记录。

## CPU 回归

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

- 针对性测试 59 项通过。延续 #33 的 CPU 范围，排除 6 个历史模型或自动微分模块，其余 25 个模块共 255 项通过，含本轮 17 项，耗时 14.39 秒。测试包括将留出题的 Score 替换为非有限值、修改标签与成本、倒置输入顺序后核对训练结果完全不变。四条历史 SciPy SLSQP 边界警告保留。CFVO 与历史 S3 清单复核退出码为 0。日志仅脱敏本地依赖前缀，规范换行和行末空格。
- 单数值线程。主程序 4.953125 CPU 秒，计时段墙钟 5.62866 秒。独立复核进程 3.078125 CPU 秒。主程序写入状态文件前产物 4,290,600 字节。归档过程一次快照的工作树约 208.7 MB，运行目录约 5.1 MB。未作系统级全程峰值磁盘及全子进程 CPU 计量。没有 GPU 作业、真实模型前向、生成、反传、训练或权重更新。
