# 复算 POLICY01

用保有完整提交历史的仓库，在 [PR #37](https://github.com/c15726592829-cdog/VPR/pull/37) 给出的最终证据提交根目录运行。所有输出写到仓库外的新目录。完整清单按 Git blob 内容计算 SHA-256，包含相对 PR #36 的全部变化，排除清单自身。

| 环节 | 不可变提交 |
| --- | --- |
| PR #36 基线 | `c023e86f9ac1cf1c56b2fef0d89533a99642ba3d` |
| 训练前推送的协议与设计 | `aab49fc0d2b849fa36ab158673d73886fd7ba1a2` |
| 初始训练与评价 | `4ed8f6bf90ee97dc8029b8aed23ec5d9cd2986a3` |
| 首次输出隔离与独立核对器 | `09301cd9cabe997e059a20a0444a5dca14a699d0` |
| 离线更正及负向测试 | `6c3085aa0c3c4108641725ce516fd6d295baf1a7` |
| 经复算的数值表 | `13a7da31eccc8010ec8617c2ac1c4ffe62e544ad` |

Windows AMD64，Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。主实验和数值复算使用 NumPy、Python 标准库和 Git，历史回归需要仓库原有依赖。下列命令使用 PowerShell。

## 直接审核已归档的数字

```powershell
$work=Join-Path (Split-Path -Parent $PWD.Path) ('policy-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_POLICY01'
$val='validation/RQ03_S3_GEOMETRY_E002_POLICY01'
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
python -B "$src/diagnose.py" "$val" "$work/derived"
python -B "$src/views.py" "$val" "$work/derived"
foreach ($file in 'loss_accounting.csv','loss_summary.json','root_only.json','overview.svg','explore.html') {
    if ((Get-FileHash "$work/derived/$file").Hash -ne (Get-FileHash "$val/$file").Hash) { throw $file }
}
python -B scripts/verify_s3.py --check-current
```

[独立核对器](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/verify.py)不导入训练或评价实现。它按不同分块复建全部外生流哈希与初始化，独立模拟 48 个首批次，对后续每轮检查计数、费用、探索率与净回报。它核对全部历史动作概率的合法性，重建概率树，用枚举求最优策略，按重复出现次数计算配对区间。输入为保存的动作概率，没有第二套完整的 Adam 训练实现。使用相同 NumPy 版本与随机数库。跨平台的微小浮点差异和计时字段不应当作新的训练重复。

[归档程序](../../research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/check_archive.py)检查指定 PR 提交链、Git 对象、历史隔离、协议与执行代码身份。它还按隐藏符号与首线索的联合概率直接积分，复核事后估计中的强制取证价值、最优取证价值、实际净回报和差距。核对 4,800 组，无需访问模型或重新抽样。展示程序从归档数据生成离线页面。用浏览器逐一切换了 300 个组合，每个组合显示 16 行训练结果。

## 重现首次执行和错误

只需核对结果时跳过本节。在单独的干净仓库副本中保留上面的环境设置及外部工作目录。初始运行器要求执行提交的父节点为冻结 SHA。它会重现错误的 MASK60，产物只与 `initial/` 比较，不能用于最终 H4。

```powershell
git switch --detach 4ed8f6bf90ee97dc8029b8aed23ec5d9cd2986a3
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.run "$work/run"
git switch --detach 09301cd9cabe997e059a20a0444a5dca14a699d0
python -B "$src/verify.py" "$work/run" "$work/initial_check.json"
```

最后一行预期在固定价格干预处失败，见[原记录](initial/verified.log)。更早一次核对器把整数和浮点字符串直接比较，见[首条失败日志](initial/verification.log)。同种子、同实现复跑 9 份非计时文件字节一致，执行状态除计时字段外也一致。复跑与原运行共用样本，均不能证明计算规则正确。

## 仅重建修正后的价格干预

使用干净副本，目录内包含已隔离的首次结果，修正程序校验其哈希与直接父节点。无须重训。纠错输入是已归档的同一训练记录，提取真实显示价格为 0.060 的 FULL 历史概率，仍按每个题格的原价扣费。

```powershell
git switch --detach 6c3085aa0c3c4108641725ce516fd6d295baf1a7
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.correct "$work/recomputed"
python -B "$src/verify.py" "$work/recomputed" "$work/corrected_check.json"
```

修正范围见[记录](correction.json)。在同一环境下可对比 4 个重写表与顶层同名文件，计时随运行变化。主程序 CPU 9.844 秒、墙钟 10.341 秒，修正 CPU 2.453 秒，独立核对 CPU 2.234 秒。各数分别计时，不含同种子复跑、测试或整理证据的时间。单数值线程，未启动 GPU 工作。

## CPU 回归

在最终归档的干净副本中用同一环境运行。

```powershell
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_policy.py tests/test_e002_conditional.py tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

初次预检 113 项、CPU 回归 309 项通过，仍遗漏固定价格输入错误。补入两项测试后，预检 115 项、28 个 CPU 模块共 311 项通过。6 个历史模型或自动微分模块未运行。两份回归日志均保留旧 test_frontier 的 4 条 SciPy SLSQP 边界警告。CFVO 数学检查、历史 S3 来源核验均成功退出。日志对换行、行尾空格与本地依赖路径做了规范化。历史人工审核状态为当时快照，本轮未加入人工校准。
