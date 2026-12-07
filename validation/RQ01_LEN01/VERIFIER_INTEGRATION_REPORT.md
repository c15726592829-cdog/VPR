# 探索性 E001 双验证器接入

E001 正式入口沿用 V0 的顶层主标签、原有主 frontier/analysis 路径和 draft 拦截。新记录附 V0、CAL01-V1.0 的版本、提取终答、验证状态和正确性，并保存原始生成 token、原始续写、chat prompt、assistant 预填前缀及联合解码的完整答复。辅助 V1 使用独立的 frontier_v1 和 analysis_v1 文件。配置声明的验证器若与已批准角色不符则报错。两版解析失败、超时和未决判定分别留存。

CPU 接线使用同一 tokenizer 重新联合解码 PRE01 的 288 条原始续写，完整上下文、V0 原判与 CAL01 归档 V1 均逐行吻合。LEN01 的 6 条实测路径也用相同实现核验上下文、两版标签和两套请求账本，复算完全吻合。每 cap 各有 1 条 V0/V1 二值判定分歧。人工校准仍为 PENDING。报告的正确率和成功条件均按注明的自动验证口径解释。论文级确认研究前须依 CAL01 决定复审测量误差。

[PRE01 接线结果](integration_summary.json) · [LEN01 实测接线复核](real_run_recheck.json) · [接线实现](../../experiments/E001/verify_dual.py) · [结果 schema](../../results/E001/dual_verification.schema.json) · [CAL01 审批](../RQ01_CAL01/APPROVAL_DECISION.md)
