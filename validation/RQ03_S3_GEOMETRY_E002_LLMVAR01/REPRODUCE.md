# 复核和复现

## 只用 GitHub 数字证据

从包含本报告的固定归档检出并进入根目录，使用 Python 3.12.16、NumPy 2.2.6、SciPy 1.15.3。无需 GPU、模型、私有 token 或答案。以下 Bash 命令将结果写入新临时目录。清单按提交中的 Git blob 核对，避免本地换行转换。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
S=research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01
V=validation/RQ03_S3_GEOMETRY_E002_LLMVAR01
python -B "$S/manifest.py" HEAD
python -B "$S/verify.py" "$V"
D=$(mktemp -d)
cp -R "$V/export" "$D/"
python -B "$S/analysis.py" "$D"
python -B "$S/accounting.py" "$D"
python -B "$S/figure.py" "$D"
python -B "$S/verify.py" "$D"
for f in results.json per_question.csv compute.json label_diagnostics_posthoc.json paired_effects.svg
do
  diff --strip-trailing-cr "$V/$f" "$D/$f"
done
```

统计程序的 PCG64 种子为 295331153913261361，分别按题号排序、再按库抽样。不同 BLAS 或求解器版本可能有末位差异，按 verify.py 的数值容差解释。完整 QA 在包含 Git 历史的 Linux 源码副本、选路锁定提交 `a4ca4939f5a4650f9d5aaf87f680b178579a071b` 上运行。使用原运行环境，pytest 8.4.2。仅执行 CPU 测试时禁用 GPU。

```bash
export PYTHONPATH="$PWD:$PWD/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES="" python -B -m pytest -q -p no:cacheprovider --tb=short tests
python -B scripts/verify_s3.py --check-current
python -B validation/CFVO_v4.1_math_check.py
```

最初的 Windows 全量收集因 resource 模块失败。第一次 Linux 精简打包仅包含 src、experiments、scripts、tests、research、theory、pytest.ini、validation/RQ03_T001、validation/RQ03_T001_SUPPLEMENT01 与验证脚本。完整 Git 克隆补齐旧模式和 Git 对象后同一命令全部通过。日志剔除了绝对路径，异常、用例名和告警均保留。

## 授权服务器执行记录

下列命令记录实际工作流，供有独立生成权限及相同受限资产的复现者使用。不得在原运行目录重跑。服务器环境 Python 3.10.21、PyTorch 2.13.0+cu130、Transformers 4.57.6 及其他版本见 [preflight](export/preflight.json)。设置 MODEL 为已核验模型目录，DATASETS 为两库分片根目录，RUN 为一个全新受限目录，REPO 为带完整历史的仓库。共享设备依靠实时资格选择。不得把新抽样视为原运行的精确逐位恢复。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
EXEC=793392d84f556d21c879598cdce24628b9717f41
LOCK=a4ca4939f5a4650f9d5aaf87f680b178579a071b
S=research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01
V=validation/RQ03_S3_GEOMETRY_E002_LLMVAR01
mkdir "$RUN"
cd "$RUN"
mkdir source restricted export tmp
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" HF_HOME="$PWD/tmp/hf" CUDA_CACHE_PATH="$PWD/tmp/cuda"
git -C "$REPO" archive --format=tar "$EXEC" src/vpr experiments/E001/prepare_data.py \
  experiments/CAL01/verifier.py experiments/E001/formal.yaml validation/RQ01_E001/rollout_audit.csv \
  validation/RQ01_PRE01/asset_preparation.json "$S" tests/test_e002_llmvar.py > run.tar
sha256sum run.tar
tar xf run.tar -C source
export PYTHONPATH="$PWD/source:$PWD/source/src"
python -B "source/$S/prepare.py" "$MODEL" "$DATASETS" "$EXEC"
python -B "source/$S/launch.py" "$MODEL" fit
python -B "source/$S/label.py" "$MODEL" fit
python -B "source/$S/policy.py"
sha256sum export/commitment.json
```

执行分段运行器时将标准输出写入 fit.log 或 test.log 并记录退出码。原实验证实 GitHub 已收到锁定提交，重新读取承诺文件字节后才向下一段传入其摘要。新的实验若重跑必须有自己的锁定提交、题次及明确授权。以下展示原测试段的前置条件，任何差异均停止。

```bash
export PUBLISHED_LOCK_SHA256=0890d8fd82a7a0aacfb6b67bdc6e8d8f448267e36748be0059b538863b152aa1
git -C "$REPO" show "$LOCK:$V/export/commitment.json" | cmp - export/commitment.json
python -B "source/$S/launch.py" "$MODEL" test
python -B "source/$S/label.py" "$MODEL" test
git -C "$REPO" show "$LOCK:$S/audit_server.py" > audit_server.py
CUDA_VISIBLE_DEVICES="" python -B audit_server.py "$MODEL"
python -B - "$MODEL" "source/$S" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[2])
import prepare
assert prepare.model_files(sys.argv[1]) == json.load(open('export/preflight.json'))['model_sha256']
PY
```

受限目录包含题目、金标、原始 token 和解码。完整交付只同步 export、脱敏后的测试与生成日志、分析代码和报告。[受限文件索引](export/restricted_audit.json)给出逻辑名、字节数及 SHA-256。
