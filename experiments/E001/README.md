# VPR-E001 实验工程

正式实验仍为草案。先阅读 [协议](../../research/S1_path_frontier/PROTOCOL.md)、[验收候选阈值](../../research/S1_path_frontier/ACCEPTANCE.md) 和 [环境核验](../../research/S1_path_frontier/VALIDATION.md)。

## CPU 本地复现

从仓库根目录运行。使用 Python 3.10–3.12。下列命令不下载 Qwen 模型，也不调用 GPU。

~~~powershell
$env:PYTHONPATH = 'src'
uv pip install --python .venv\Scripts\python.exe -r experiments/E001/requirements-cpu.txt
.venv\Scripts\python.exe validation/CFVO_v4.1_math_check.py
.venv\Scripts\python.exe -m pytest -q -rP
.venv\Scripts\python.exe -m experiments.E001.run_smoke_test
~~~

安装可选的 CPU PyTorch 和 Transformers 后，测试套件还会运行无预训练权重的微型 Qwen2 后端检查。纯数据检查可运行 experiments.E001.prepare_data 模块，给定 --config 和仓库外 --output。传入 --data-source-dir 时按数据集简称和分片子路径读取文件，Hub 下载和本地读取都核验分片 SHA-256。

## 批准后正式启动

在仓库根目录、Linux、独立环境和获准的 GPU 上执行。先按宿主 CUDA 安装匹配的 PyTorch，再安装固定版本的依赖。下面以已经确认的 GPU 0 为例。冻结配置应在仓库内，protocol_status 由负责人审阅后改为 approved，提交并填入完整批准 SHA。

~~~bash
python -m pip install -r experiments/E001/requirements-generation.txt
export PYTHONPATH="$PWD/src"
export HF_HOME=/data1/caijunqiang/vpr-cache/huggingface
python -m experiments.E001.run \
  --config experiments/E001/config.yaml \
  --freeze-commit "$VPR_APPROVED_SHA" \
  --output /data1/caijunqiang/vpr-data/E001 \
  --run-id e001-pilot-001 \
  --device cuda:0
~~~

正式入口检查批准版本、与冻结配置的匹配度和仓库工作区的已跟踪变更，之后才加载模型。在没有联网权限的节点，可事先按固定 revision 填充 HF_HOME 并使用 HF_HUB_OFFLINE=1；数据另可从经 SHA-256 核对的 --data-source-dir 读取。

## 产物与中断

按 Run ID 在仓库外保存运行 manifest、选题与数据校验、前缀与参考构造成本、逐批原始检查点、验证后的 Rollout、逐前缀前沿、分析及完成校验单。运行 manifest 保存实际 Git SHA、冻结 SHA、命令、软件和硬件。完成校验单记录生成与预填充 token、采样时间和文件 SHA-256。输出文件已存在时不覆盖，已完成批可复用。若中断留下 .partial 文件，先保留中断运行与偏差记录，将对应 .partial 文件移出目标路径，再用原命令恢复；其他已验证产物按 Run ID 追踪。

工程使用顺序和格式见 [结果说明](../../results/E001/README.md) 与 [逐条 Rollout schema](../../results/E001/schema.json)。
