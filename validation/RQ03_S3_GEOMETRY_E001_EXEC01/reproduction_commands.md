# EXEC01 复算与阶段入口

CPU 测试使用现有依赖环境，全部输入为人工数据或原归档公开元数据。多进程测试从模块启动。

```bash
python -B -m unittest discover -s tests -p 'test_s3_ref_sampler_pilot01*.py' -v
python -B -m unittest discover -s tests -p 'test_s3_geometry_e001*.py' -v
python -B -m pytest -p no:cacheprovider tests/test_rq03_t001.py -q
```

真实阶段沿用原冻结入口与文件边界。先检出本轮已冻结的执行提交，校验工作区和设计 SHA，再生成对应明确获批的阶段许可。Q 的聚合回执与 A/B/C 正式计划必须引用完全相同的执行提交。

```bash
m=research.S3_parameter_realizability.GEOMETRY_E001
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
umask 077
execution_commit="$(git rev-parse HEAD)"
export CUDA_VISIBLE_DEVICES="$APPROVED_PHYSICAL_GPU" EXEC01_DRIVER="$APPROVED_DRIVER"
timeout --kill-after=5s "$APPROVED_MAX_SECONDS" python -B -m "$m.qualify" device \
  --approval "$DEVICE_APPROVAL" --e001-source "$E001_SOURCE" --snapshot "$AUTH_SNAPSHOT" \
  --pilot-run "$PILOT_RUN" --execution-commit "$execution_commit" --output "$DEVICE_RESULT"
python -B -m "$m.qualify" compare --device "$FIRST_DEVICE_RESULT" --device "$SECOND_DEVICE_RESULT" --output "$RUN/qualification.json"
```

原始计划与设备证明放在授权目录，公开种子承诺后，分别为 sample、replay、score 生成许可并先验证前置全量回执。原复算文档记录各阶段 collect、标签及正式分析命令。执行前需有相应负责人批复。[原命令](../RQ03_S3_GEOMETRY_E001/reproduction_commands.md) · [审批](APPROVAL_CHECKLIST.md)
