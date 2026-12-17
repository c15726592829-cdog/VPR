# EXPLORATION01 复现与独立核验

| 阶段 | 不可变提交 |
| --- | --- |
| PR #37 基线 | `31c9f53d1da727745428190b697b7baa6f416bce` |
| 训练前发布的协议 | `891e295e6fcdb88462839f81f968c2be63710e5d` |
| 正式执行 | `dd955f633d15aeb8bd2de32d98afbc064a9850a8` |
| 独立核验与事后归因 | `4fc86857c493d1cba1e8d9b16d8c077fd14f6972` |
| 数值与测试归档 | `287ab4f772c55f0553b635d8217a3b96548f791c` |

在 [PR #38](https://github.com/c15726592829-cdog/VPR/pull/38) 所列最终提交的仓库根运行。需要完整 Git 历史，不能只下载 ZIP。命令使用 PowerShell，输出写到版本库外的新目录。原环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3 和 pytest 8.4.2。执行和归档核验仅用 Git、标准库及 NumPy，历史回归沿用项目依赖。

## 从现有表复算，不训练

```powershell
$archive=$PWD.Path
$work=Join-Path (Split-Path -Parent $archive) ('exploration-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01'
$val='validation/RQ03_S3_GEOMETRY_E002_EXPLORATION01'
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
python -B "$src/account.py" "$val" "$work/derived"
python -B "$src/views.py" "$val" "$work/derived"
foreach ($name in 'attribution.csv','accounting.json','overview.svg','explore.html') {
    if ((Get-FileHash "$work/derived/$name").Hash -ne (Get-FileHash "$val/$name").Hash) { throw $name }
}
python -B scripts/verify_s3.py --check-current
```

[归档程序](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/check_archive.py)按 Git blob 读取 SHA-256 清单，检查相对 #37 的所有修改，清单自身除外。它要求 HEAD 正好是最终证据提交。[第二套程序](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/verify.py)未导入训练或统计程序。它重新生成全部随机流摘要与初始参数，模拟 96 个首批次，核对全程计数恒等式。它从干预计数按价格顺序排点，用 Cholesky 分解重建回归，以线索后验重写条件期望，再按频数权重重抽配对重复。它不重写完整优化器，也不从零重建每个干预样本的成败。完整训练的一致性另由同种子复跑检查。工程核验不能代替独立科研审核。

[事后程序](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/account.py)逐格检查费用和回报分解。[展示程序](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/views.py)使用原表生成静态图与离线页面。浏览器已逐一切换 9,900 种组合，检查结果行数和缺失显示。

## 重跑固定训练

保留上述环境设置。仅在另一份干净、独立的仓库副本中切换到执行提交，避免改动正在工作的分支。运行器拒绝修改过的工作树、错误协议父节点和已存在的输出目录。第一次与第二次调用完全共用随机种子。第二次仅用于复核。

```powershell
git switch --detach dd955f633d15aeb8bd2de32d98afbc064a9850a8
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_EXPLORATION01.run "$work/run"
python -B -u -m research.S3_parameter_realizability.GEOMETRY_E002_EXPLORATION01.run "$work/replay"
Set-Location -LiteralPath $archive
$env:PYTHONPATH="$archive;$archive\src"
python -B "$src/replay_check.py" "$work/run" "$work/replay" "$work/replay_check.json"
python -B "$src/verify.py" "$work/run" "$work/rerun_audit.json"
```

[执行入口](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/run.py)先固定随机流和预算，依次运行[三种训练安排](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/learner.py)及[独立估值](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/value.py)，锁定所有拟合结果后才能[枚举测试](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/evaluate.py)和[汇总对照](../../research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/statistics.py)。计时日志列为阶段、进程累计 CPU 秒、墙钟秒、当时落盘字节数。原运行、复跑与第二套程序分别用 CPU 38.94、33.88、3.41 秒，不含测试及整理。定点归档保留合成计数、全部留出历史动作概率及重建随机流所需的种子、哈希与算法。原始随机数组和模型参数不对外发布。计时随环境改变，跨平台浮点差异可能改变后续训练轨迹。

## CPU 回归

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_exploration.py tests/test_e002_policy.py tests/test_e002_conditional.py tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

[回归测试](../../tests/test_e002_exploration.py)包含无安排时与原模拟器的一致性、强制动作梯度排除、费用、未访问分支、退化决策、错误预测和错误成本检测等。执行前相关测试 133 项通过，追加测试后 136 项通过。同一 CPU 范围最终覆盖 29 个模块，332 项通过。保留历史 `test_frontier` 的 4 条 SLSQP 边界警告。未运行 6 个历史模型或自动微分模块。CFVO 与历史 S3 核验退出码均为 0。日志规范化换行、行尾空白和本地包路径。
