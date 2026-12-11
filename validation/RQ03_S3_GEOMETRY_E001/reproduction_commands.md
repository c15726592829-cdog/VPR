# 复算与分段执行入口

CPU 工程检查在具备 NumPy 的现有 Python 环境运行。两组测试使用模块入口，使进程 spawn 可重复。服务器保管原冻结 E001、PILOT 及源 Parquet。以下输出均为脱敏摘要。

```bash
m=research.S3_parameter_realizability.GEOMETRY_E001
python -B -m unittest discover -s tests -p 'test_s3_ref_sampler_pilot01*.py' -v
python -B -m unittest discover -s tests -p 'test_s3_geometry_e001.py' -v
python -B -m "$m.review_baseline" --output "$PILOT_REVIEW_RECHECK"
python -B -m "$m.prefixes" --source "$E001_SOURCE" --data-root "$PINNED_DATA" --output "$PREFIX_EXPORT"
python -B -m "$m.qualify" plan --e001-source "$E001_SOURCE" --pilot-run "$PILOT_RUN" --output "$PROBE_EXPORT"
python -B -m "$m.cpu_certification" --pilot "$PILOT_RUN" --index validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01/raw_data_index.json --output "$CPU_EXPORT"
```

批准后固定全新执行 checkout、设计 SHA 与权限记录，指定单个实际 H20，设置 CUDA PCI BUS 顺序、冻结驱动、offline、TF32 禁用的确定性环境。阶段外部进程时限同批准，剩余资源按运行期 Budget 审计。以下入口各自检查批准与证据。原始产物仅存授权服务器。

```bash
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

# sample、replay、score 各自取得阶段授权。每段各卡完成后先独立 collect。
timeout --kill-after=5s "$APPROVED_MAX_SECONDS" python -B -m "$m.production" shard "$APPROVED_PHASE" \
  --run "$RUN" --approval "$PHASE_APPROVAL" --e001-source "$E001_SOURCE" --snapshot "$AUTH_SNAPSHOT" \
  --seed-commitment "$ARCHIVED_SEED_COMMITMENT" --execution-commit "$execution_commit"
python -B -m "$m.production" collect "$APPROVED_PHASE" --run "$RUN"

python -B -m "$m.labels" --run "$RUN" --approval "$LABEL_APPROVAL" --e001-source "$E001_SOURCE" \
  --snapshot "$AUTH_SNAPSHOT" --execution-commit "$execution_commit" --output "$PRIVATE_LABEL_RESULT"
python -B -m "$m.analysis" --approval "$SCIENCE_APPROVAL" --score-receipt "$RUN/score_COMPLETE.json" \
  --label-receipt "$PRIVATE_LABEL_RESULT/COMPLETE.json" --labeled-dataset "$PRIVATE_LABEL_RESULT/labeled_score_dataset.json" \
  --execution-commit "$execution_commit" --output "$SCIENCE_RESULT"
```

运行计划由明确获批记录生成，需包含执行提交、设计与前缀 manifest SHA、资格回执 SHA、依序通过的设备摘要、已提交种子记录 SHA 和每阶段/设备额度，累计不得超过获批实际预算。每段输出前检查先行完整回执和逐路径结果摘要。G32 候选路径用 SQLite 保存可恢复的同一次抽样，锁定粒度为同一阶段与设备，受限公开索引后续从实际回执生成。
