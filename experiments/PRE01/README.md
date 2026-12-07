# VPR-PRE01 工程试运行

PRE01 从已审核 REV01 派生，独立于正式 E001。使用 [固定配置](config.yaml)，实际执行前必须有 model196 的明确单卡分配记录和有效时段。E001 草案审批、配置和 32 条/批的候选门槛仍依照原协议。

## 只做制品准备

在服务器仓库根目录设置 PYTHONPATH。以下入口只读数据与模型文件、计算校验值并加载 tokenizer。它屏蔽 GPU，无法触发模型推理。

~~~bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
"$VPR_ROOT/environments/pre01-cpu/bin/python" -m experiments.PRE01.run \
  --config experiments/PRE01/config.yaml \
  --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --datasets "$VPR_ROOT/datasets" --output "$VPR_ROOT/results/PRE01" \
  --run-id pre01-preparation
~~~

如已有确认性题表，以 JSON 数组提交 question_id 和 normalized_question_sha256 供 --confirmation-exclusions 排除。尚未登记的确认性题集须使用 data_manifest 的 future_confirmation_must_exclude 查重。准备快照使用独立 Run ID，保证模型制品更新不会覆盖旧证据。

## 有明确分配后的执行

研究负责人或管理员需确认一张 H20 的设备 UUID、许可开始和截止时间、独占或批准共享模式及授权参考。外部 allocation JSON 包含 task、server、gpu_uuid、mode、approval_reference、valid_from、valid_until，时间须带时区。task 取 VPR-RQ01-PRE01，server 取 model196，mode 为 exclusive 或 authorized_shared。保存到项目私有目录，保持仓库外。

批准后以独立的 pre01-cuda venv 和适配的 CUDA PyTorch 执行。由入口校验分配并设置 CUDA 可见性，保留调度系统已设的单设备限制。

~~~bash
export VPR_ROOT="/data1/$(id -un)/vpr"
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
"$VPR_ROOT/environments/pre01-cuda/bin/python" -m experiments.PRE01.run \
  --config experiments/PRE01/config.yaml \
  --model "$VPR_ROOT/models/qwen2.5-1.5b-989aa798" \
  --datasets "$VPR_ROOT/datasets" --output "$VPR_ROOT/results/PRE01" \
  --run-id pre01-gpu-001 --execute \
  --authorization "$VPR_ROOT/experiments/PRE01/gpu-allocation.json"
~~~

在单条最多 32 token 的检查通过后才开始 P0/P1/P2、A/B 的试运行。续写最大 288 条，计划产生最多 149,016 token，最小检查另计。未完成或无法确认消耗的请求保留原始预约并停止，代码无自动重试。完成的预约可复用。进程异常留下 active.lock 时，经检查进程退出且账本没有未知请求后，将锁移到外部日志目录再恢复。已确认的阶段部分文件会保留为 interrupted 并从账本重建派生产物。发现其他任务冲突、批量校验异常或磁盘故障时保存日志并提交审核。

[PRE01 协议](../../research/S1_path_frontier/PRE01_PROTOCOL.md) · [部署和证据入口](../../validation/RQ01_PRE01/README.md)
