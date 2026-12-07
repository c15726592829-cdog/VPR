# REV01 复现命令

## 被测提交与依赖

从 [manifest](artifact_manifest.json) 读取 tested_commit。日志归档提交与被测代码提交分开。下列 PowerShell 从该提交的干净 worktree 执行。CPU PyTorch 的小型随机权重生成测试不会下载预训练模型。

~~~powershell
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r experiments/E001/requirements-cpu.txt
uv pip install --python .venv\Scripts\python.exe 'transformers==4.57.6'
uv pip install --python .venv\Scripts\python.exe 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
$python=(Resolve-Path '.venv\Scripts\python.exe').Path
& $python validation/CFVO_v4.1_math_check.py
& $python -m pytest -v -rA --color=no
& $python -m experiments.E001.run_smoke_test
~~~

基线为 c8366150de416894770a2b8528c3de0b4ce892a3。在该提交的干净 worktree 中用相同 Python、依赖和 pytest 命令复验。捕捉日志时保存 stdout/stderr 和退出码，首行或命令前记录基线提交。原日志与本轮日志已经归档。

## 只读探测和归档

从被测提交的工作区运行。使用仓库外的临时证据目录，保留已有归档。服务器脚本仅运行元数据查询和公共 HTTP HEAD，输出过滤为允许字段。

~~~powershell
$stage = 'D:\icml\vpr-rev01-reproduction'
New-Item -ItemType Directory -Path $stage -Force | Out-Null
$probe = Get-Content -LiteralPath 'validation/RQ01_REV01/server_readonly_probe.sh' -Raw -Encoding utf8
$response = $probe | ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=7 model196 'tr -d "\r" | bash'
if ($LASTEXITCODE -ne 0) { throw 'read-only server probe failed' }
($response -join [Environment]::NewLine) | Set-Content -LiteralPath (Join-Path $stage 'server_probe.json') -Encoding utf8NoBOM
& $python -m validation.RQ01_REV01.capture_evidence capture --output (Join-Path $stage 'captured') --baseline-log (Join-Path $stage 'baseline_pytest.log') --server-probe (Join-Path $stage 'server_probe.json')
~~~

baseline_pytest.log 使用前一节真实运行生成的日志，可直接使用归档副本。重复采集时不应要求日志用时、GPU 占用和时间戳与原档一致。将生成材料和受审文档放在同一目录，再运行以下命令生成同格式 SHA-256 清单。

~~~powershell
& $python -m validation.RQ01_REV01.capture_evidence manifest --directory validation/RQ01_REV01
~~~

数学证据还可直接导入 numerical_checks.py。真实校准的抽样命令与服务器独立部署说明只供获批后的准备工作，本轮未执行正式采样或标注。

~~~bash
PYTHONPATH=src python -m experiments.E001.calibrate_verifier \
  --config experiments/E001/config.yaml \
  --questions "$E001_RUN/questions.jsonl" \
  --rollouts "$E001_RUN/rollouts.jsonl" \
  --blinded-dir "$E001_RUN/reviewer-only" \
  --restricted-dir "$E001_RUN/restricted-linkage"
~~~

[服务器准备及部署命令](../../research/S1_path_frontier/SERVER_READINESS.md) · [正式入口与审批前置条件](../../experiments/E001/README.md)
