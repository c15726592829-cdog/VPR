# 执行与独立复核

| 环节 | 固定提交 |
| --- | --- |
| PR #35 基线 | `c9ffa42551a0032e8aaba392101bdaaea002b411` |
| 推送在先的协议与研究方向 | `6d5ae0b434d5893334126731ca4b0a962f7aefb2` |
| 实验执行 | `f07c475c9be9d26eedbcf76dd1315ca0f81f3dd6` |
| 独立复算 | `d89edea73ca14c8152af24fd33cccbb53d63569f` |
| 数值归档 | `e45fecdcae869d692a0cf74e3dc24e4702a6bac3` |

最终提交见 PR #36。清单使用 Git blob 原始内容的 SHA-256，覆盖自 #35 起除清单自身外的全部修改。运行环境为 Windows AMD64、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。主程序和第二套数值复算只需 Python、NumPy 和 Git，历史回归使用原项目依赖。路径均相对于有完整历史的仓库根。

## 在最终归档核验

```powershell
$work=Join-Path (Split-Path -Parent $PWD.Path) ('conditional-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$src='research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01'
$val='validation/RQ03_S3_GEOMETRY_E002_CONDITIONAL01'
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
python -B "$src/display.py" "$val" "$work/views"
python -B scripts/verify_s3.py --check-current
```

[第二套程序](../../research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/verify.py)未导入原程序。按扁平随机序列、累计终局计数、正交设计闭式系数及两个状态分块核矩阵复算，独立用动作字符串排序，核对全部 157,440 条选择，并用频数权重重算配对区间。3,000,765 项字段核对，决策完全相同，最大浮点缩放差 $4.91\times10^{-14}$，容差 $10^{-8}$。使用同一随机数库、设计和数据，独立实现的目标是发现计算错误，外部科研审核另行记录。

## 重跑实验

用单独的干净仓库副本，保留同一 `$work`。在副本根执行以下命令。运行器要求执行提交的直接父节点为冻结 SHA，禁止覆盖已有目录。

```powershell
git switch --detach f07c475c9be9d26eedbcf76dd1315ca0f81f3dd6
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_CONDITIONAL01.run "$work/run"
```

回到最终归档副本，执行 `python -B "$src/verify.py" "$work/run" "$work/recomputed.json"`。日志列为阶段、记录数、CPU 秒、已落盘字节数。最后一行只计表数。实测主程序 CPU 2.23 秒，墙钟 2.89 秒，独立程序 CPU 2.14 秒，单数值线程。时间字段随运行变化。未请求 GPU 资源。

## CPU 测试

```powershell
python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_e002_conditional.py tests/test_e002_separation.py tests/test_e002_generalization.py tests/test_e002_stability.py tests/test_e002_signal.py tests/test_e002_transfer.py
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

- 初次预检 95 通过、1 失败。手写测试预期忽略了两状态 0.65 与 0.95 的平均值恰为 0.80，故较便宜的直接作答加另一动作合格。保留该边界断言，另以 0.64 检验必须使用两个较贵动作的情形。执行前修正测试，预检 96 通过。无协议、真值、决策逻辑或样本调整。
- 沿用 #35 CPU 范围，27 个模块、292 项测试通过，包含 19 项本轮测试。6 个历史模型或自动微分文件未运行。保留旧 `test_frontier` 的 4 条 SciPy SLSQP 边界警告。CFVO 数学检查及历史 S3 清单程序退出码为 0。日志规范化换行、行尾空格与本地依赖前缀。历史 HUMAN_PENDING 为旧快照。
- 交互页由[展示程序](../../research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/display.py)读取汇总和决策表生成，离线查询，不含外部资源。用浏览器离线检查了全部 2,460 个条件、档位和方法组合的控件切换与渲染。展示层不参与模型拟合、阈值判读或成绩计算。
