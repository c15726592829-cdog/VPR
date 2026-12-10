# RQ02-T001 复现命令

从仓库根目录运行。登记设计提交为 a728fc2e8a81508a9c87eb816f6ca74d3ebe83db，实际 CPU 计算源码提交为 36db8fb58d5ce6cfaed291b23ccd4f0e95ad2500。该源码读取 E001 审核证据提交 cca4b3d4490db06f652747087695192dc728d8bb 所包含的固定文件。分析入口会核验输入 SHA-256。

环境使用 Python 3.12.16 和 [现有锁定 CPU 依赖](../../experiments/E001/requirements-cpu.txt) 中的 NumPy 2.2.6、SciPy 1.15.3 等。归档核验程序加入于计算后，以下命令使用当前证据 checkout。在新输出目录和选定 CPU Python 环境运行。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
$out='rq02-reproduction'
python -m pip install -r experiments/E001/requirements-cpu.txt
python -u -m research.S2_finite_sampling.run --out $out
python -m validation.RQ02_T001.verify_reconciliation --evidence $out
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
Get-FileHash "$out/numerical_results.json","$out/finite_sample_summary.json","$out/h1_2_sensitivity.json","$out/calibration_candidate_sample.json" -Algorithm SHA256
```

POSIX shell 可用如下等价设置。

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONIOENCODING=utf-8
python -u -m research.S2_finite_sampling.run --out rq02-reproduction
python -m validation.RQ02_T001.verify_reconciliation --evidence rq02-reproduction
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
```

归档中用于同环境逐字节重复核验的是四件结构化计算结果。跨系统浮点值可因 BLAS 和数学库出现末位差异，归档对照检查使用 1e-9 容差。环境时间戳和运行耗时按次记录。

盲审候选通过审核后，管理员可以用只读源制品填充获准的外部队列目录。输出只供分配到的盲审人员读取，联结表由管理员单独保管。

```bash
python -m research.S2_finite_sampling.calibration \
  --sample validation/RQ02_T001/calibration_candidate_sample.json \
  --private-rollouts "$AUTHORIZED_E001_ROLLOUTS" \
  --private-questions "$AUTHORIZED_E001_QUESTIONS" \
  --private-output "$AUTHORIZED_REVIEW_QUEUE"
```

此命令针对审核材料的准备，真实文本包的生成和人工标注均为 PENDING。
