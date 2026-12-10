# E001 EOS 计数勘误

[S3-PRE01 原候选协议](https://github.com/c15726592829-cdog/VPR/blob/a83e0972dbf73427d6ac24aee61f06c210f5b4ae/validation/RQ03_T001/S3_PRE01_CANDIDATE_PROTOCOL.md#L7) 的 EOS 数字是 21,117。对固定 E001 的逐路径审计按 `finish_reason` 重新计数，**EOS 为 22,117、达生成长度上限为 923、合计 23,040**。逐行 token 终止的历史独立审核也给出同一计数。原协议文本 SHA-256 为 `e6428f107d742d302b8b65082d5cbb82735ffb2db6333cd83dee3bffd823aedb`，历史文件和 E001 冻结制品保留在各自提交。

[固定 E001 审计表](https://github.com/c15726592829-cdog/VPR/blob/cca4b3d4490db06f652747087695192dc728d8bb/validation/RQ01_E001/rollout_audit.csv) · [独立 token 核对](../RQ03_T001/review01_reproduction.log)
