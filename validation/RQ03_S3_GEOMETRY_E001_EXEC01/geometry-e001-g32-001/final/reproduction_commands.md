# 正式运行证据复算

冻结生成、回放与 Score 的执行提交为 f3b5b0ca616becf4457626e619c7dceda1265d8f。前置验收和原命令保存在对应提交。CPU 复算读取保存的证据。[冻结执行入口](../../reproduction_commands.md)

美元变量 RUN 指已授权的原始运行目录，EVIDENCE 指当前归档目录。最后两个命令可直接对 GitHub 脱敏数据运行，需要 NumPy。

```bash
python audit-geometry-run.py --run "$RUN" --output "$NEW_RESTRICTED_AUDIT"
python audit-geometry-moments.py "$EVIDENCE"
OPENBLAS_NUM_THREADS=1 python audit-geometry-bootstrap.py "$EVIDENCE" "$OUTPUT_JSON"
```

CPU 独立重算从 SQLite 和已封账 JSON 校验 HMAC 位流、区间见证、历史、概率和全部已封账 Score。受限数据访问遵循原权限。生成前承诺、完整样本审计和科研分析均保留 SHA-256。[证据目录](../README.md) · [校验清单](artifact_manifest.json)
