# RQ03-T001 复现与核验

源协议登记为 `47c6d3419e1f32cda5e24f71c235dcec691fcadf`。完成的计算、回放资源库存和 Linux 测试使用 `1961ec7726fe127b0a2f42d08058436c0ca67773`。当前归档提交另含结果复核脚本。CPU 依赖使用 [原项目依赖](../../experiments/E001/requirements-cpu.txt) 及 CPU 可运行的 PyTorch。主计算实测用 Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、Torch 2.9.1+cpu，Linux 测试用既有环境 Python 3.10.21、Torch 2.13.0，autograd 张量均直接创建在 CPU。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
python -u -m research.S3_parameter_realizability.T001.run --out rq03-t001-replay
python -m validation.RQ03_T001.verify_archive --evidence validation/RQ03_T001
```

第二条命令额外读取从既有授权存储导出的去文本元数据文件，使用归档目录作验证。重跑在同一 Windows CPU 环境得到 numerical_results.json、projection_summary.json、candidate_replay_inventory.json 三个结果的相同 SHA-256。

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
```

掌握 E001 原始数据权限的管理员可选择仅在既有存储运行如下硬校验。输出只含计数和校验信息。参数来源于 [元数据锁定值](../../research/S3_parameter_realizability/T001/e001_metadata_lock.json)。

```bash
python -m research.S3_parameter_realizability.T001.metadata_audit \
  --settings research/S3_parameter_realizability/T001/e001_metadata_lock.json \
  --rollouts "$AUTHORIZED_E001_ROLLOUTS" \
  --prefixes "$AUTHORIZED_E001_PREFIXES"
```
