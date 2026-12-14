# G32 复现与核查范围

使用本 PR 的完整 Git 检出和完整历史，须可读取 G32、CALDIAG01 以及七个 CPU 阶段的提交。单独下载 GitHub ZIP 或只有主分支时缺少这些对象。所有命令从仓库根目录运行。脚本缺失历史或证据不一致时以非零状态退出。

## 核查固定提交

```bash
python -B scripts/verify_s3.py
python -B scripts/verify_s3.py --check-current
python -B -m scripts.recheck_s3_costs
```

前两条只需 Python 3.10+ 标准库和 Git。后者额外比较已跟踪的原始证据目录，范围不含未跟踪文件。最后一条需要 NumPy，使用已归档的方向，不拟合 B 批。命令仅向标准输出写入 JSON，不会覆盖历史文件。[证据校验程序](../../scripts/verify_s3.py) · [成本复算程序](../../scripts/recheck_s3_costs.py)。

- [原校验器](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/research/S3_parameter_realizability/GEOMETRY_E001_CALDIAG01/verify_archive.py)以 `HEAD` 为归档，适用于原提交。在 b1286b1 实测通过。在新增复核目录后的 06b1132 实测按其历史范围保护规则退出 1，报 `Unexpected historical edits`。不要删除旧规则或改写旧清单以求通过。
- [decomposition.json](decomposition.json) 是前次脱敏数值文件，归档时仅将 CRLF 转为 LF。其 `previous` 字段标识更早的本地审计文件，当前核算仅依赖两个固定提交和本目录。新程序逐组核对原方向、A 侧尺度、B 侧局部二次量、成本、正确率导数、零成功支持和解析重排参照。复现容差为绝对差 $10^{-8}$，不影响原科学验收规则。
- [auxiliary_summary.json](auxiliary_summary.json)仅为以前核查的聚合导出，列出原聚合回执摘要。GitHub 资料不足以对原回答重新提取表达式或进行真人裁决。禁止据此生成替代裁决。

## CPU 回归

实测环境为 Windows、Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3、pytest 8.4.2。使用已有项目依赖。复核新增测试仅需 Git、NumPy、pytest 和上述历史对象。

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_s3_review.py
```

本轮复跑原来 19 个 CPU 回归文件并新增 1 个。测试名单限定在非模型计算范围，未运行模型采样、前向、反传或自动微分相关测试文件。PowerShell 复现命令如下。

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:NVIDIA_VISIBLE_DEVICES = 'void'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONPATH = $null
$env:PYTHONUTF8 = '1'
foreach ($name in @('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS')) {
  Set-Item -Path "Env:$name" -Value '1'
}
$files = @(
  'cal01','e001_formal','frontier','len01','len01_r1','rev01_analysis','rev01_math',
  'rq02_t001','rq02_t002','rq02_t003','rq03_supplement01','s3_geometry_e001',
  's3_geometry_e001_exec01','s3_ref_sampler_pilot01','s3_ref_sampler_pilot01_exec01',
  's3_review','statistics','verification','verifier_calibration','weighting'
) | ForEach-Object { "tests/test_$_.py" }
python -B -m pytest -q -p no:cacheprovider --tb=short @files
if ($LASTEXITCODE -ne 0) { throw 'CPU regression failed' }
python -B validation/CFVO_v4.1_math_check.py
if ($LASTEXITCODE -ne 0) { throw 'CFVO math verification failed' }
```

修订前人工设置路径的 CPU 基线 164 项通过，4 条 SLSQP 越界裁回警告。另在无 `PYTHONPATH` 环境复现旧导入失败。修订后清除临时导入路径，[186 项通过，4 条原警告保留](pytest.log)。日志仅将本机依赖根目录替换成 `<site-packages>`。

[CFVO 数学核验](math_check.log)退出码为 0。普通残差最大 $1.0232\times10^{-12}$，阈值 $10^{-8}$。振幅导数、成功概率有限差分与成本有限差分残差分别为 $2.2151\times10^{-10}$、$2.2204\times10^{-11}$、$4.7179\times10^{-9}$，阈值均为 $10^{-6}$。

本次复核没有读取受限原件或运行真实模型。对外引用以 [G32 固定报告](https://github.com/c15726592829-cdog/VPR/blob/930c2aba2fa638ab4b2daf4b25e5fb5892a029c0/validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/SCIENTIFIC_RESULTS.md)和 [CALDIAG01 固定报告](https://github.com/c15726592829-cdog/VPR/blob/b1286b19e7866984bae87520311a77d6e1fda40e/validation/RQ03_S3_GEOMETRY_E001_CALDIAG01/SCIENTIFIC_DECISION_REPORT.md)为基线。
