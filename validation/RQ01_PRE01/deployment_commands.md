# PRE01 部署命令

服务器 VPR 数据根为 /data1 下获准使用的账号目录。Python 3.12.16 portable runtime 官方 SHA-256 为 9c494efad4224aa6f6ed2e0083ff26abd2a743c6698451fd99758974b453a617，下载和传输后均验证。将该制品及 requirements-cpu.txt 放到 cache/staging。 [Astral 发布](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201)

~~~bash
v="/data1/$(id -un)/vpr"
umask 077
mkdir -p "$v"/{repository,environments,runtimes,cache/{huggingface,pip,tmp,staging},datasets,models,experiments/PRE01,results/PRE01,logs}
bash experiments/PRE01/deployment/setup_cpu.sh
~~~

保留已审核 Hugging Face 快照中的 tokenizer、配置及数据分片。权重用 Qwen 官方 ModelScope 的不可变提交 a3c2dc17129625b1e51caf21ab486d32d1f12982 传输，整文件必须等同于审核要求的 Hugging Face 权重。 [Qwen 官方发布](https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct) · [固定 Hub revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

~~~bash
python3 experiments/PRE01/deployment/fetch_verified_weights.py "$v"
~~~

独立 CUDA 环境的候选直接安装命令如下。若复用可信已有运行时，只向 VPR 独立 venv 复制允许的 CUDA 发行包，记录版本差异，再按固定 requirements 安装与验证。 [PyTorch 官方安装矩阵](https://pytorch.org/get-started/previous-versions/)

~~~bash
export TMPDIR="$v/cache/tmp" UV_CACHE_DIR="$v/cache/uv" CUDA_VISIBLE_DEVICES=""
uv="$v/runtimes/uv-x86_64-unknown-linux-gnu/uv"
"$uv" venv --python "$v/runtimes/cpython-3.12.16-20261201/python/bin/python3.12" "$v/environments/pre01-cuda"
"$uv" pip install --python "$v/environments/pre01-cuda/bin/python" \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple --index https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-first-match -r experiments/E001/requirements-cpu.txt \
  'transformers==4.57.6' 'torch==2.9.1+cu128'
~~~

本次回退先从可信 Python 运行时复制 CUDA 发行包到 VPR 独立 venv。网络恢复步骤把三个大型 wheel 从加速端点取回，逐个对照 PyPI 发布 SHA-256，用显式本地 wheel 取代慢速下载。缺少的 setuptools、protobuf 和 backports-strenum 安装在同一 VPR venv，经 uv pip check 后冻结。原始安装输出和 wheel 哈希列于归档。

~~~bash
bash experiments/PRE01/deployment/setup_cuda_from_runtime.sh "$VPR_TRUSTED_CUDA_PYTHON"
dest="$v/environments/pre01-cuda-reuse"
wheelhouse="$v/cache/staging/wheelhouse-verified"
"$uv" pip install --python "$dest/bin/python" -r experiments/E001/requirements-cpu.txt \
  'transformers==4.57.6' "$wheelhouse"/{numpy,scipy,pyarrow}-*.whl
"$uv" pip install --python "$dest/bin/python" 'setuptools==83.0.0' 'protobuf>=6.30.2,<7' backports-strenum
"$uv" pip check --python "$dest/bin/python"
"$uv" pip freeze --python "$dest/bin/python"
~~~
