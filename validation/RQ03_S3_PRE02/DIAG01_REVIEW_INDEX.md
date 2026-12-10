# 前置证据与复算索引

- [DIAG01 独立科学审核](../RQ03_S3_PRE01_DIAG01/REVIEW01.md) · [可复算数据](diag01_recomputed.json) · [原诊断证据清单](../RQ03_S3_PRE01_DIAG01/artifact_manifest.json)
- [DIAG01 归档 PR #20](https://github.com/c15726592829-cdog/VPR/pull/20) · [原 S3-PRE01 FAIL PR #19](https://github.com/c15726592829-cdog/VPR/pull/19)
- [M1/M2 补做 PR #18](https://github.com/c15726592829-cdog/VPR/pull/18) · [M1 报告](../RQ03_T001_SUPPLEMENT01/M1_NESTED_FINITE_SAMPLE_REPORT.md) · [M2 报告](../RQ03_T001_SUPPLEMENT01/M2_SHARED_PREFIX_FINITE_SAMPLE_REPORT.md) · [独立复算](../RQ03_T001_SUPPLEMENT01/INDEPENDENT_RECOMPUTATION.md)

M1、M2 固定归档 SHA 为 `c0957828c1c5069e4b87318d880c9c9e1c568fe6`。执行均为 COMPLETE，独立复算均为 PASS。各有 640 个 A/B 母对，M1 有 49,280 项方向评价，M2 有 2,560 项。本轮只读复核清单、执行与独立复算分母。两项 CPU 实验均未重跑。

从含基线 Git 对象的仓库根目录执行。Python 只使用标准库。

```bash
v=validation/RQ03_S3_PRE02
python -m research.S3_parameter_realizability.PRE02.audit_diag01 --output "$v/diag01_recomputed.json"
python -m research.S3_parameter_realizability.PRE02.select_paths --output "$v/engineering_paths.json"
```

[工程路径清单](engineering_paths.json) · [参考测度规范](REFERENCE_MEASURE_SPEC.md) · [审批](APPROVAL_CHECKLIST.md)
