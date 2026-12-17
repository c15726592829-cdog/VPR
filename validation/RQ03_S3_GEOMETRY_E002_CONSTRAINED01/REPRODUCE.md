# CONSTRAINED01 · 复现与证据链

| 阶段 | 固定提交 |
| --- | --- |
| 前置 [PR #38](https://github.com/c15726592829-cdog/VPR/pull/38) | `b5460bfaea9bb19477cfb6aeb0a044f45f81ce57` |
| 训练前登记 | `098fcf30b98b1aafd0772746ed2cd1b874a7beee` |
| 正式执行 | `19ca29c3ac1e2b93b2dc6d2ab20ae4df879c73dd` |
| 独立核验与事后解释 | `1f6e5dda8ad0e14aad43714f366d5f456fea105e` |
| 数值证据 | `7abafcd4500d07320fa8f6711fc86c6ab96c1f8a` |

[本轮 PR #39](https://github.com/c15726592829-cdog/VPR/pull/39) 的最终归档是数值证据提交的直接子提交。取包含该提交及完整 Git 历史的副本，在最终归档提交的仓库根执行以下 PowerShell。检查脚本要求 HEAD 为最终归档提交。环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。历史回归另需原项目依赖。数值训练与主表只需 Git、Python 和 NumPy，独立 LP 使用 SciPy。

## 直接从归档复算

```powershell
$archive=$PWD.Path
$work=Join-Path (Split-Path -Parent $archive) ('constrained-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01'
$val='validation/RQ03_S3_GEOMETRY_E002_CONSTRAINED01'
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
python -B "$src/verify.py" "$val" "$work/audit.json"
python -B "$src/diagnose.py" "$val" "$work/derived"
python -B "$src/views.py" "$val" "$work/derived"
foreach ($name in 'mechanism.csv','posthoc.json','overview.svg','explore.html') {
    if ((Get-FileHash "$work/derived/$name").Hash -ne (Get-FileHash "$val/$name").Hash) { throw $name }
}
python -B scripts/verify_s3.py --check-current
```

[清单校验](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/check_archive.py)按 Git blob 核对 SHA-256，覆盖相对 #38 的所有变更，清单自己除外。[独立核验](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/verify.py)重建 7,864,320 个配对世界，按不同节点顺序做 Cholesky 回归，用校准差向量的协方差求标准误，用后验而非正向联合概率验算成功率，按重复权重重算分位数，以占用量 LP 复核费用下界。复核需要 CPU 时间，输出中的用时允许不同。

[页面测试](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/browser_check.py)可生成测试副本。运行 `python -B "$src/browser_check.py" "$val/explore.html" "$work/check.html"` 后在浏览器打开该副本，确认显示 `PASS 78 browser combinations`。本轮已在 Edge 无头模式下核对 78 组切换、排序和数值显示。

## 从冻结代码重建训练与复跑

沿用上方环境，在独立的新副本重建。首次运行和同种子复跑的输出目录均需不存在。原执行要求干净工作树及指定协议父节点。归档复核代码按最终归档版本运行。

```powershell
git clone --local --no-checkout "$archive" "$work/code"
Set-Location -LiteralPath "$work/code"
git switch --detach 19ca29c3ac1e2b93b2dc6d2ab20ae4df879c73dd
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01.run "$work/run"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01.run "$work/replay"
Set-Location -LiteralPath $archive
$env:PYTHONPATH="$archive;$archive\src"
python -B "$src/replay_check.py" "$work/run" "$work/replay" "$work/replay_check.json"
python -B "$src/verify.py" "$work/run" "$work/rerun_audit.json"
```

[主入口](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/run.py)先执行[配对学习与校准](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/allocation.py)，全部锁定后才运行[留出枚举](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/evaluate.py)及[预登记统计](../../research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/analysis.py)。每次运行的日志列依次为阶段、累计 CPU 秒、墙钟秒、当前落盘字节。跨系统浮点差异可能改变后续策略训练轨迹。原执行和复跑的文件哈希见 [replay_check.json](replay_check.json)。

## 回归与数学检查

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_constrained.py tests/test_e002_exploration.py tests/test_e002_policy.py tests/test_e002_conditional.py tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
Write-Output $tests.Count
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

[本轮新增测试](../../tests/test_e002_constrained.py)包括错误分母、空组、回退、候选平局、非法再查、配对标准误、首查选择权、相同随机数、匹配费用、可达下界与负向审核。历史模型与自动微分测试不属于此次 CPU 执行范围。
