# T002 复现命令

在仓库根目录使用登记 CPU 依赖 [requirements-cpu.txt](../../experiments/E001/requirements-cpu.txt)。当前计算使用 Windows Python 3.12.16，NumPy 2.2.6、SciPy 1.15.3，配置与种子见 [design.json](../../research/S2_finite_sampling/T002/design.json)。E001 冻结原输入文件的 SHA-256 由 T001 输入核验程序重查。

```powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
python -m pip install -r experiments/E001/requirements-cpu.txt
python -u -m research.S2_finite_sampling.T002.run --out rq02-t002-reproduction
python -m validation.RQ02_T002.uncapped_reference
python -m validation.RQ02_T002.verify_archive --evidence rq02-t002-reproduction
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
```

主要运行源码提交为 `3fb94d050eb9c31c41d18691b1ed3b3be020eb58`。后加的无上限复算使用归档主结果及登记种子，以实际交付提交运行。相同环境重跑三件主要结构化结果逐字节一致，环境耗时文件随运行而变动。非同环境可出现末位浮点差异。

仅授权数据管理员可运行私有审核包材料生成，原始审计路径必须位于既有授权存储中。SHA-256 参数取自 E001 去路径索引中相应的两件记录。读取原始题目和完整 assistant 文本后只写入管理员指定的私有目录，目录及文件分别检查 0700 和 0600。

```bash
umask 077
python -m research.S2_finite_sampling.T002.private_packet \
  --sample validation/RQ02_T001/calibration_candidate_sample.json \
  --private-rollouts "$AUTHORIZED_E001_ROLLOUTS" \
  --private-questions "$AUTHORIZED_E001_QUESTIONS" \
  --rollouts-sha256 "$VERIFIED_E001_ROLLOUTS_SHA256" \
  --questions-sha256 "$VERIFIED_E001_QUESTIONS_SHA256" \
  --private-output "$AUTHORIZED_REVIEW_QUEUE"
```

盲审队列仅包含不透明标识、题目和完整 assistant 回答，由数据管理员分配。结构化证据只归档其脱敏元数据。
