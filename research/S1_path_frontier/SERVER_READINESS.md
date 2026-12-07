# E001 model196 运行准备

## PRE01 更新

model196 的固定模型资产和八个数据分片已校验。共享 0 号 H20 获得负责人授权后通过 BF16 CUDA 算术和 PRE01 单条最小真实路径检查。运行进程使用 VPR 独立 venv，PyTorch 的 allocator 上限为 8 GiB。正式 E001 的调度、模型运行和协议审批仍须单独完成。[部署、环境及实测](../../validation/RQ01_PRE01/README.md)

## 只读观测

2026-12-07，SSH 可达。8 张 NVIDIA H20-3e，每张 143,771 MiB，探测时均有非零显存占用。NVIDIA 驱动 595.71.05，nvidia-smi 报告驱动支持 CUDA 13.2，PATH 未发现 nvcc。未安装 CUDA 运行环境，PyTorch CUDA 和 GPU 推理测试均为 NOT_RUN。

系统 Python 3.10.12 有 venv 模块，缺少 ensurepip。系统分发环境未发现 torch、transformers、Math-Verify、huggingface-hub 或 pyarrow，也未发现 uv。/data1 剩余约 2,437 GiB，项目账户的数据父目录可写；候选 VPR 环境、独立数据目录及 HF 缓存均未建立，默认和候选缓存均未发现固定版本快照。

对固定 Qwen 权重、GSM8K 训练分片和 MATH 示例分片做 HTTP HEAD 均超时（curl 28）。PyTorch CUDA 12.8 索引 HEAD 返回 200。HF 的服务器端下载可行性仍为 PENDING，HEAD 也不代表权重或依赖可完整下载。完整逐卡快照、依赖状态及连接结果见 [脱敏环境证据](../../validation/RQ01_REV01/environment.json)。

## 批准后部署

以 Linux x86-64、独立 CPython 3.12 venv、PyTorch 2.9.1+cu128 为候选组合。驱动版本满足 CUDA 12.8 文档的 Linux 最低要求，待实际确认运行时。先从获准制品源获取并核验 Linux x86-64 的独立 CPython 3.12 运行时，以及可选的 uv。运行时、venv、缓存和实验数据均放在本项目的 /data1 区域。以下命令使用已放置于该目录的独立 CPython，须经批准后执行。 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/) · [NVIDIA CUDA 12.8 发布说明](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

~~~bash
export VPR_DATA_ROOT="/data1/$(id -un)"
export VPR_RUNTIME="$VPR_DATA_ROOT/vpr-python"
export VPR_ENV="$VPR_DATA_ROOT/vpr-env"
export HF_HOME="$VPR_DATA_ROOT/vpr-cache/huggingface"
export PIP_CACHE_DIR="$VPR_DATA_ROOT/vpr-cache/pip"
export TMPDIR="$VPR_DATA_ROOT/vpr-cache/tmp"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$VPR_DATA_ROOT/vpr-data"
"$VPR_RUNTIME/bin/python3.12" -m venv "$VPR_ENV"
"$VPR_ENV/bin/python" -m pip install \
  'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple
"$VPR_ENV/bin/python" -m pip install -r experiments/E001/requirements-generation.txt
"$VPR_ENV/bin/python" -m pip check
"$VPR_ENV/bin/python" -m pip freeze > "$VPR_DATA_ROOT/vpr-data/e001-server-pip-freeze.txt"
~~~

独立 Python 制品应包含 ensurepip。若批准的 Python 制品使用 uv 创建环境，用经核验的用户级 uv 替代 venv/ensurepip，缓存仍设在 /data1。依赖清单固定直接版本，服务器安装输出记录完整传递依赖，供冻结和重放核对。

若 HF 连接恢复，获准后在独立缓存按 YAML 的 revision 预置模型和数据。模型权重 SHA-256 以 [已核验的发布记录](VALIDATION.md)为基准，数据分片按 YAML SHA-256 验证。持续超时则在获准联网机器准备 HF 模型缓存、8 个数据分片和 Linux wheelhouse，校验 SHA-256 后传到项目 /data1。保持 Hugging Face snapshot、refs、blob 与相对符号链接结构。服务器可使用 HF_HUB_OFFLINE=1、--data-source-dir 和 pip 的 --no-index --find-links 安装离线制品。正式运行前需批准并核对 GPU 分配、安装包哈希、模型/数据快照和端到端启动记录。[候选配置](../../experiments/E001/config.yaml)
