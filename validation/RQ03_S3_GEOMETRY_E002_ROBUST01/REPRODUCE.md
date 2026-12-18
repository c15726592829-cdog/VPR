# ROBUST01 · 复现与证据链

| 阶段 | 固定提交 |
| --- | --- |
| 前置 [PR #39](https://github.com/c15726592829-cdog/VPR/pull/39) | `3a4f324f342cc21b38b45b376be64c28e032c94e` |
| 训练前登记 | `715fda3848ea8626abb383d72e86bdb66297e216` |
| 正式执行 | `e41de23cd0e80e5cdd4196db250901e735c335cc` |
| 独立核验与事后解释 | `ac8de5a51a9813308df985d0b21fc1c4b3835210` |
| 数值证据 | `943323d20a8c1959260b51fe5f11b7f6ff490bf8` |

[本轮 PR #40](https://github.com/c15726592829-cdog/VPR/pull/40) 的最终归档是数值证据提交的直接子提交。取包含该提交及完整 Git 历史的副本，在最终归档提交的仓库根执行以下 PowerShell。检查脚本要求 HEAD 为最终归档提交。环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。历史回归另需原项目依赖。数值训练与主表只需 Git、Python 和 NumPy，复算沿用的前轮模块还需 SciPy。

## 直接从归档复算

```powershell
$archive=$PWD.Path
$work=Join-Path (Split-Path -Parent $archive) ('robust-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01'
$val='validation/RQ03_S3_GEOMETRY_E002_ROBUST01'
$env:PYTHONPATH="$archive;$archive\src"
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
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.verify "$val" "$work/audit.json"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.diagnose "$val" "$work/derived"
python -B "$src/views.py" "$val" "$work/derived"
foreach ($name in 'diagnostics.csv','item_repeats.csv','posthoc.json','overview.svg','explore.html') {
    if ((Get-FileHash "$work/derived/$name").Hash -ne (Get-FileHash "$val/$name").Hash) { throw $name }
}
python -B scripts/verify_s3.py --check-current
```

[清单校验](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/check_archive.py)按 Git blob 核对 SHA-256，覆盖相对 #39 的所有变更，清单自己除外。[独立核验](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/verify.py)重建 7,864,320 个配对世界，使用增广最小二乘复算路线差，求上包络最小值核验 58,880 个局部解，再检查校准、逐格终局、逐次风险与 20,000 组配对重抽。审计对象包含已归档网络的输出。复算回执中的 CPU 秒数随机器变化。运行 [事后程序](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/diagnose.py) 只读取锁定证据。

## 从冻结代码重建训练与复跑

沿用上方环境，在独立的新副本重建。首次运行和同种子复跑的输出目录均需不存在。原执行要求干净工作树及指定协议父节点。归档复核代码按最终归档版本运行。

```powershell
git clone --local --no-checkout "$archive" "$work/code"
Set-Location -LiteralPath "$work/code"
git switch --detach e41de23cd0e80e5cdd4196db250901e735c335cc
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.run "$work/run"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.run "$work/replay"
Set-Location -LiteralPath $archive
$env:PYTHONPATH="$archive;$archive\src"
python -B "$src/replay_check.py" "$work/run" "$work/replay" "$work/replay_check.json"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.verify "$work/run" "$work/rerun_audit.json"
```

[主入口](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/run.py)先完成[配对估值](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/estimation.py)与[提案和校准](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/control.py)，锁定后才枚举留出题，应用[统计规则](../../research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/analysis.py)。运行日志列为阶段、累计 CPU 秒、墙钟秒、当时落盘字节。跨系统浮点差异可能改变训练轨迹。归档的同机复跑见 [replay_check.json](replay_check.json)，不计作新样本。

## 回归与数学检查

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_robust.py tests/test_e002_constrained.py tests/test_e002_exploration.py tests/test_e002_policy.py tests/test_e002_conditional.py tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
Write-Output $tests.Count
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

[本轮测试](../../tests/test_e002_robust.py)和前轮相关回归共 169 项，包含于 31 个 CPU 测试模块的 365 项中。六个历史模型或自动微分模块不在这次测试范围内。保留旧求解器的四条 SciPy 警告。
