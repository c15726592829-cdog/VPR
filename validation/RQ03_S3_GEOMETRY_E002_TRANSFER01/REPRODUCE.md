# 复现说明

使用包含完整前置历史的干净私有检出目录。所有命令都从对应版本的仓库根目录运行。归档复核无需真实模型或服务器。Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2，Windows AMD64，回归测试另使用已有仓库依赖。

| 内容 | Git 锚点 |
|---|---|
| 原始路径表 | [930c2ab](https://github.com/c15726592829-cdog/VPR/commit/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0) |
| #30 复核基线 | [1f7c103](https://github.com/c15726592829-cdog/VPR/commit/1f7c103f27a5d212d01488341d78878d18d06303) |
| TRANSFER01 冻结方案 | [fc27802](https://github.com/c15726592829-cdog/VPR/commit/fc27802751bfd3bc1298c2b4a4662c8a63891c76) |
| 实际运行源码 | [19e4836](https://github.com/c15726592829-cdog/VPR/commit/19e483635775f20b33d073bbf8e70d0d9eeb7c20) |
| 技术交叉复核与回归 | [6c1eb55](https://github.com/c15726592829-cdog/VPR/commit/6c1eb55e2a5cf29e9c509972cc83b317ef64f0eb) |

## 设置

在每份检出目录执行。新结果写在仓库外。复算脚本读取已有结果，不覆盖数值文件。

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:NVIDIA_VISIBLE_DEVICES='void'
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
foreach ($k in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS','OMP_THREAD_LIMIT','VECLIB_MAXIMUM_THREADS') {
    Set-Item -Path "Env:$k" -Value '1'
}
$source='research/S3_parameter_realizability/GEOMETRY_E002_TRANSFER01'
$archive='validation/RQ03_S3_GEOMETRY_E002_TRANSFER01'
```

## 核查归档

在本 PR 的最终固定提交执行。第一条针对 Git 对象逐一核对本次变更，清单自身排除，其余命令检查工作区数据。清单内给出执行与复算提交，归档自身 SHA 在 PR 描述中固定。任一步非零退出均需检查原因。

```powershell
python -B "$source/check_archive.py"
python -B "$source/verify.py" "$archive"
python -B "$source/figures.py" "$archive"
python -B scripts/verify_s3.py --check-current
```

`figures.py` 在新目录中创建 SVG 和 HTML，已有图表时按字节核对。图表的四个面板共用显示范围，既有工作格与图表展示分开。

## 原始检查和重新生成

在 #30 原提交 `1f7c103f27a5d212d01488341d78878d18d06303` 的单独检出中运行。原清单检查要求 HEAD 恰为 #30 的归档提交。

```powershell
$prior='research/S3_parameter_realizability/GEOMETRY_E002'
$priorData='validation/RQ03_S3_GEOMETRY_E002'
python -B "$prior/check_archive.py"
python -B "$prior/export_tables.py" "$priorData" --check
python -B "$prior/verify_results.py" "$priorData"
```

在执行提交 `19e483635775f20b33d073bbf8e70d0d9eeb7c20` 的干净检出中重算。要求 `$dest` 尚不存在。执行入口保护历史证据树，不能直接在已经包含新归档的提交重跑。再在归档版中把 `verify.py` 参数改为新的输出目录交叉复算。

```powershell
$dest=Join-Path (Split-Path -Parent $PWD.Path) 'transfer01-independent-run'
python -B -m research.S3_parameter_realizability.GEOMETRY_E002_TRANSFER01.run "$dest"
```

回归测试在 `6c1eb55` 执行，沿用 E002 的 CPU 范围，排除六个历史模块，未对模型测量或 AD 链重新验收。

```powershell
$skip=@('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests=Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q -p no:cacheprovider --tb=short @tests
python -B validation/CFVO_v4.1_math_check.py
```

## 实际资源与界限

- 数值库单线程。前置复算程序报告 30.4375 进程 CPU 秒。TRANSFER01 计算 4.203125 CPU 秒，计时段墙钟 4.944 秒，写出状态前共 2,597,618 字节。独立复算报告 1.828125 CPU 秒。回归墙钟 16.19 秒，警告中本地库路径已脱敏。
- 以上为所列进程内部计时，未计入所有子进程、包导入、打包及其他复查。没有系统级峰值监控。归档期间一次快照显示新增工作树约 190 MB，运行目录约 3.1 MB。上限 8 线程、24 CPU·h、1 GiB 新增工作空间。
- 新 GPU 作业、真实模型前向、生成 token、反传、训练与更新均为零。无人工标签写入。数值复现按协议的缩放残差核验，不要求跨平台浮点输出逐字节相同。
