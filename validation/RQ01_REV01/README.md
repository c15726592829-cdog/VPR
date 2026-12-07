# REV01 GitHub 审核证据

本目录归档 VPR-RQ01-REV01 的逐项回应、完整日志、数值误差与阈值、结构化合成核验、脱敏环境和复现步骤。正式 E001 模型采样为 NOT_RUN，真实人工校准为 PENDING。

| 材料 | 内容 |
| --- | --- |
| [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md) | REV-A01–A04、数学复核、服务器及验收逐项对应 |
| [pytest.log](pytest.log) · [baseline_pytest.log](baseline_pytest.log) | 修订与基线完整测试输出、失败、警告及结束码 |
| [math_check.log](math_check.log) · [numerical_results.json](numerical_results.json) | 原 CFVO 日志、残差、阈值及独立数值检查 |
| [synthetic_test_summary.json](synthetic_test_summary.json) · [synthetic_sample.json](synthetic_sample.json) | 合成完整流程、缺失压力测试、有限样例 |
| [environment.json](environment.json) | CPU 依赖版本及去标识的 model196 只读探测 |
| [reproduction_commands.md](reproduction_commands.md) | 复现代码和只读准备的命令 |
| [artifact_manifest.json](artifact_manifest.json) | 被测代码提交、Git tree、证据来源、大小和 SHA-256 |
| [LIMITATIONS.md](LIMITATIONS.md) | 待验证项、当前风险和排除的材料 |

代码与文档提交先于生成证据。manifest 的 tested_commit 指向运行 CPU 验证的代码，后续提交只归档证据。日志仅替换根目录和用户目录标识，测试输出与返回码完整保留。
