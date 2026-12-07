# PRE01 复现实验准备与核验

在归档 manifest 的被测提交内，使用记录的依赖环境和 CPU 掩码。pytest 保存 stdout、stderr、警告与退出码。

~~~powershell
$env:PYTHONPATH='src'
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONUTF8='1'
.venv\Scripts\python.exe -m pytest -v -rA --color=no
.venv\Scripts\python.exe validation/CFVO_v4.1_math_check.py
~~~

~~~bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
CUDA_VISIBLE_DEVICES="" "$VPR_TEST_PYTHON" -m pytest -v -rA --color=no
CUDA_VISIBLE_DEVICES="" "$VPR_TEST_PYTHON" validation/CFVO_v4.1_math_check.py
CUDA_VISIBLE_DEVICES="" "$VPR_TEST_PYTHON" experiments/PRE01/deployment/probe_readonly.py
~~~

[受限 GPU 运行与资产准备的命令](../../experiments/PRE01/README.md) · [部署命令](deployment_commands.md)
