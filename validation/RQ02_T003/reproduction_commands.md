# T003 可复现命令

在仓库根目录使用 [CPU 依赖版本](../../experiments/E001/requirements-cpu.txt)。冻结配置见 [design.json](../../research/S2_finite_sampling/T003/design.json)。源码提交 `3e766855def84fde3cad56c0071daef2e075ece1` 用于 Windows 主计算和 Linux CPU 测试。主程序核验 E001 输入的已登记 SHA-256。当前归档提交另提供复核脚本与报告。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
python -u -m research.S2_finite_sampling.T003.run --out t003-replay
python -m validation.RQ02_T003.verify_archive --evidence t003-replay
```

Linux CPU 全量测试在已配置的隔离 Python 3.10.21 环境执行。代码来自固定提交的 Git archive，测试和数学核验不需要 GPU 资源。

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
```

主分析在 Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3 同一环境重跑。对三个结构化文件递归去掉 elapsed_seconds 和 selection_seconds 字段，然后以 UTF-8 JSON 排序键紧凑序列化，计算 SHA-256。重新生成的哈希与首次结果一致。测试日志中的本地或服务器路径已替换为占位符。
