# 复核与复现 · geometry-e002-001

使用有完整 Git 历史的私有仓库，在仓库根目录运行。Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2，Windows AMD64。回归还使用仓库已有依赖。主分析和独立复算均为 CPU FP64，分数枚举用 Python Fraction。无需受限模型、原始文本或人工审阅文件。

| 锚点 | 固定提交 |
|---|---|
| 直接前置 #29 | [ac4f221](https://github.com/c15726592829-cdog/VPR/commit/ac4f221f01dcddfd19b1334c74a29103ededc443) |
| 预先冻结本轮分析细则 | [945d34a](https://github.com/c15726592829-cdog/VPR/commit/945d34a875bc7c4bf00486384aaf05d2bc358787) |
| 数值执行 | [7ec5fff](https://github.com/c15726592829-cdog/VPR/commit/7ec5fffaac20fa7a04e115b4cd59e7939196644b) |
| 独立数值复算程序 | [a6920e8](https://github.com/c15726592829-cdog/VPR/commit/a6920e8d6bd385566067239bc5a4d84a5395c0f7) |
| 原始数值输出及日志 | [3d907e4](https://github.com/c15726592829-cdog/VPR/commit/3d907e4e89adb72f7474baaaf297a6ced3041080) |

## 1. 先核对 PR 归档

在 PR 的报告归档提交执行以下 PowerShell 命令。`check_archive.py` 核对 HEAD Git 对象，表校验及数值复算读取工作区中的输出，宜使用干净检出。归档清单以 Git blob 原字节计算 SHA-256，包含压缩文件本身，排除清单自身。最终提交由外部 PR 的固定 SHA 标识。

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:NVIDIA_VISIBLE_DEVICES='void'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONPATH="$($PWD.Path);$($PWD.Path)\src"
foreach ($key in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMEXPR_MAX_THREADS','OMP_THREAD_LIMIT','RAYON_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS') {
    Set-Item -Path "Env:$key" -Value '1'
}
$src='research/S3_parameter_realizability/GEOMETRY_E002'
$out='validation/RQ03_S3_GEOMETRY_E002'
python -B "$src/check_archive.py"
python -B scripts/verify_s3.py --check-current
python -B "$src/export_tables.py" "$out" --check
python -B "$src/verify_results.py" "$out"
```

检查每条命令的退出码。表转换脚本去掉 `--check` 只可向尚无三张 CSV 的新结果目录导出。原始表 SHA-256 为 `d79e27565aaaeba1c1bcf30079703c3872c9d2e6b985590a753150bbe224ab6a`。复算程序从 G32 的 Git 对象重新读入原表，按冻结种子重建行号，以 Cholesky 白化、独立最小二乘和 BVLS 重拟合所有已观察到的满秩格。覆盖支持、秩、A 的 W、B 的 W、J、条件量、L、最差与均值导数、全路径量、KL 二次量及两套标签主读数和区间。程序遇到秩亏直接报错，仅适用于这份归档。CPU 秒数随机器变化。

## 2. 相关 CPU 测试

实际回归在 `a6920e8` 执行，包括 [10 项 E002 测试](../../tests/test_s3_geometry_e002.py)。明确排除下列六个历史模块，不对模型或自动微分流程重新验收。警告中的本地环境目录已替换为 `<site-packages>`，保留文件名、行号和内容。

```powershell
$skip = @('test_pre01.py','test_sampling.py','test_rq03_t001.py','test_s3_pre01_diag01.py','test_s3_pre02_exec01.py','test_s3_pre02_exec02.py')
$tests = Get-ChildItem -LiteralPath tests -Filter 'test_*.py' -File | Where-Object { $_.Name -notin $skip } | Sort-Object Name | ForEach-Object { "tests/$($_.Name)" }
python -B -m pytest -q --tb=short -p no:cacheprovider @tests
python -B validation/CFVO_v4.1_math_check.py
```

## 3. 从头生成同规格统计量

在另一个干净、完整历史的复现副本中检出 `7ec5fffaac20fa7a04e115b4cd59e7939196644b`，从该副本根目录重设第 1 节环境变量。使用全新、仓库外的目录。执行器要求冻结后的历史依赖与证据树未变，因此请使用指定执行提交。原归档保留不动。

```powershell
git rev-parse HEAD
$dest = Join-Path (Split-Path -Parent $PWD.Path) 'e002-independent-reproduction'
python -B -m research.S3_parameter_realizability.GEOMETRY_E002.run "$dest"
```

回到报告归档副本，针对 `$dest` 运行 `verify_results.py`。比较浮点量采用 $|a-b|/(1+|b|)\le10^{-8}$，不要求跨 BLAS 或操作系统的文件字节完全一致。协议阈值、支持和方向规则以 [design.json](../../research/S3_parameter_realizability/GEOMETRY_E002/design.json) 及 [PROTOCOL.md](../../research/S3_parameter_realizability/GEOMETRY_E002/PROTOCOL.md) 为准。

## 实际资源

[主计算](execution_status.json)使用单 Python 进程、数值库单线程，CPU 25.328125 秒，计时段墙钟 25.994 秒。写入状态文件前输出共 17,525,163 字节。[独立复算](independent_verification.json)报告 CPU 13.4375 秒。两段合计约 38.77 进程 CPU 秒，不含 Git、回归测试和打包开销。pytest 墙钟 9.23 秒。全工作流未安装系统级 CPU 或磁盘峰值计量器，不能把两段计时当作整轮精确总量。预算为 8 线程、24 CPU·h、1 GiB 新增工作盘。新 GPU 作业、模型前向、生成、反传和参数更新均为 0。
