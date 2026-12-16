# 复算、执行和证据链

从有完整 Git 历史的仓库根目录操作。以本 PR 的固定最终提交为审核入口。仅使用仓库中已脱敏的 G32 路径级统计和 #34 锚点。运行器拒绝已有输出目录、未提交改动及被修改的冻结证据。运行前在仓库外准备新目录。以下为 PowerShell。

| 环节 | 固定 SHA |
| --- | --- |
| G32 数据 | `930c2aba2fa638ab4b2daf4b25e5fb5892a029c0` |
| PR #34 基线 | `5eac820618fe5fb52d7c52664f6d78718663fb17` |
| 首次预登记 | `bbe5ed3b06d4b1043c14d7fb212fbd679cd2696b` |
| 执行前计数勘误 | `1d0bc4ab8f8772c1f4b749af79dbfffdb29be176` |
| 执行源码与新增测试 | `a6fbd86f5e359eb57f9fafe301e2020813f1166a` |
| 第二套 CPU 复算源码 | `61edc1d4d4d3a4f9b2a751cb1c98d75e46b61a9c` |
| 数值、复核与脱敏日志 | `c33f011e4ef68674ea47ff3e8116d7fdfc617ab3` |

首次登记把两个预测方向合计成一组。已在编程与运行前单独提交勘误。4 折 × 2 标签 × 3 维度 × 2 度量 × 12 题 × 4 方法共 2,304 组，两个方向共 4,608 条。条件、阈值与样本保持一致。最终归档 SHA 由 PR 记录，清单覆盖自 #34 起除清单自身之外的所有文件，按仓库中的 Git blob 内容计算 SHA-256。

## 在最终归档复核

实测环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。请使用已有项目环境。实验及复算只依赖 Python、Git 与 NumPy，历史测试额外使用项目依赖。

```powershell
$work=Join-Path (Split-Path -Parent $PWD.Path) ('separation-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01'
$val='validation/RQ03_S3_GEOMETRY_E002_SEPARATION01'
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
$env:PYTHONUTF8='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:NVIDIA_VISIBLE_DEVICES='void'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
foreach ($key in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','OMP_THREAD_LIMIT','RAYON_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS') {
    Set-Item -Path "Env:$key" -Value '1'
}
python -B "$src/check_archive.py"
python -B "$src/verify.py" "$val" "$work/rechecked.json"
python -B "$src/review.py" "$val" "$work/derived"
python -B scripts/verify_s3.py --check-current
```

[复算器](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/verify.py)不导入主实验程序。逐次按中心化 Score 重算模拟，按题与组偏差直接计算分量。用 SVD 及约束鞍点方程复算公共几何，对每个样本对用剩余池统计量求重分均值，直接求两个平方损失之差。共 292,092 项数值核对，最大缩放误差约 $5.54\times10^{-12}$ 以下。阈值为 $10^{-8}$。原始负号计数以保存值精确核对，独立算法在数值零邻域按容差核对。代码独立性仅指在相同归档与数学定义上重写数值方法，未重新生成模型数据，也不替代外部科研审核。

## 从执行 SHA 重跑

在另一个干净副本中使用上面的环境变量和同一个仓库外 `$work`。不要在有未保存工作的目录切换提交。

```powershell
git switch --detach a6fbd86f5e359eb57f9fafe301e2020813f1166a
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_SEPARATION01.run "$work/run"
```

回到最终归档副本，使用 `python -B "$src/verify.py" "$work/run" "$work/rerun_check.json"`。时间字段随执行变化。不同数值库可能影响浮点末位。主实验 CPU 3.17 秒、墙钟 3.91 秒，复算 CPU 3.92 秒，单数值线程。运行日志四列依次为阶段、累计或该段记录数、进程 CPU 秒及已写入字节数，末行的 8 是结果表数。模拟种子与生成形状见 [design.json](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/design.json) 和[预登记](../../research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/PROTOCOL.md)。没有读取服务器受限数据。

## 测试与限制

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

- 预检 77 项通过。沿用 #34 CPU 范围，未运行列出的 6 个历史模型或自动微分模块。26 个模块共 273 项通过，含本轮 18 项。保留旧 `test_frontier` 中 SLSQP 边界裁剪的 4 条警告。日志规范化换行、行尾空格及本地依赖路径。
- CFVO 数学程序与历史 S3 复核退出码均为 0。历史清单中的 HUMAN_PENDING 属于原始快照，后续不再安排真人校准。独立科研审核仍待完成。
