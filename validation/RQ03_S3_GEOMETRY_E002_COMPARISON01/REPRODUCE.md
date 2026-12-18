# COMPARISON01 · 复算与重建

| 阶段 | 固定提交 |
| --- | --- |
| [前置 PR #40](https://github.com/c15726592829-cdog/VPR/pull/40) | `c5534f8f53aa4a260f328d7614f5271625b523ac` |
| 方向更新 | `2fc4d30b5878271046f59d7476778b3201ef24e3` |
| 训练前预登记 | `00ead37e92bc6b9d7dcba88bd5b584c5b0c0af15` |
| 正式执行和同种子复跑 | `0e6bfcc3f4176631b3af5a41fa60636ab46444d9` |
| 独立核验与事后程序 | `5518293e3be85ad7e3c0fad3049af62f14aa32c8` |
| 数值归档 | `f371465b337c6eb7339d9bbec5b798d7c2ad36b7` |

[独立 PR #41](https://github.com/c15726592829-cdog/VPR/pull/41) 的本版报告提交是数值归档的直接子提交。取含完整历史的 Git 副本，在该报告提交根目录运行下方 PowerShell。Git 文件校验基于已提交的 blob，避免本地换行差异，清单不包含清单自身。环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6。回归另需历史依赖，包括 pytest 8.4.2 与 SciPy 1.15.3。

## 直接复算

```powershell
$archive=$PWD.Path
$work=Join-Path (Split-Path -Parent $archive) ('comparison-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01'
$val='validation/RQ03_S3_GEOMETRY_E002_COMPARISON01'
$env:PYTHONPATH="$archive;$archive\src"
$env:PYTHONUTF8='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
foreach($key in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'){
    Set-Item -Path "Env:$key" -Value '1'
}
python -B "$src/check_archive.py"
python -B "$src/verify.py" "$val" "$work/audit.json"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.diagnose "$val" "$work/derived"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.summarize "$val" "$work/derived"
python -B "$src/views.py" "$val" "$work/derived"
foreach ($name in 'projection.csv','posthoc.json','execution_status.json','numerical_results.json','overview.svg','explore.html') {
    if ((Get-FileHash "$work/derived/$name").Hash -ne (Get-FileHash "$val/$name").Hash) { throw $name }
}
python -B scripts/verify_s3.py --check-current
```

核对 audit.json 时排除 CPU 秒数。校验原始文件须使用未修改的归档。部署结果有非常接近零的差值，先核验网络枚举误差，再用已核验的归档精度复算严格符号。代码不使用 GitHub、外部模型或 GPU。

## 可选的完整训练重建

沿用上述环境。执行程序要求干净的固定执行提交和两个不存在的仓库外目标目录。已有正式复跑日志，无需重复执行即可审稿。

```powershell
git clone --local --no-checkout "$archive" "$work/code"
Set-Location -LiteralPath "$work/code"
git switch --detach 0e6bfcc3f4176631b3af5a41fa60636ab46444d9
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.run "$work/run"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.run "$work/replay"
Set-Location -LiteralPath $archive
$env:PYTHONPATH="$archive;$archive\src"
python -B "$src/replay_check.py" "$work/run" "$work/replay" "$work/replay_check.json"
python -B "$src/verify.py" "$work/run" "$work/rebuild_audit.json"
```

每个运行日志按阶段给出累计 CPU 秒、墙钟秒和当时输出目录字节数。执行提交的 run.py 先写训练与锁定证据，再枚举留出表现。跨平台可能有浮点和压缩实现差异。归档程序的同机重建要求非计时文件逐字节一致，未另增科学样本。

## 关联回归和历史核验

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_comparison.py tests/test_e002_robust.py tests/test_e002_constrained.py tests/test_e002_exploration.py tests/test_e002_policy.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
Write-Output $tests.Count
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

预检用相同的相关测试列表，在正式执行提交上得到 88 项。独立核验提交新增 5 项。历史真实模型或自动微分相关的六个测试模块不在本轮范围内。
