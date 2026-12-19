# E003 复算和复现

## 公开归档

使用包含 Git 历史的克隆，在仓库根目录执行。统计环境为 Python 3.12.16、NumPy 2.2.6，服务器环境见 [preflight](export/preflight.json)。生成代码、统计代码与首次封存见本目录 README。仅检查首轮时，执行第一段即可。完整统计须有 CD 数据。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
S=research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY
V=validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY
L=e171e76fa33ecf2f6cff7895d662cd6a172e19efaf170e506418df475090f6a9
OUT=$(mktemp -d)
python -B "$S/verify_e003.py" "$V" "$OUT" "$L" --ab-only
```

```bash
python -B "$S/statistics_e003.py" "$V" "$OUT"
python -B "$S/resources.py" "$V" "$OUT"
python -B "$S/verify_e003.py" "$V" "$OUT" "$L"
python -B "$S/figure_e003.py" "$OUT" "$OUT" "$OUT"
python -B "$S/manifest.py" HEAD
for f in results.json resources.json question_effects.csv intervals.svg independent_check.json
do
  cmp "$OUT/$f" "$V/$f"
done
cmp "$OUT/intervals.tex" papers/VPR_E003_replication/intervals.tex
```

以仓库根目录下的原始字节为准。独立实现分别用平移指数、标量求和、直接按索引重新抽题复算权重、双向配对差值及主区间。绝对容差 1e−9。字节比较仅适用于同环境。跨平台时，可向空 OUT 复制归档的 results.json 与 question_effects.csv，再执行 verify_e003.py。公开数据不允许复原回答或未脱敏的人工标注。

## CPU 检查

分析提交 `8185e9aa58aaebf81c885c16891966a89e229ae7` 的独立 Linux 检出副本运行完整回归和数学检查。要保留历史 Git 对象以检验旧版本。预检使用原执行提交的 11 个 E003 测试。两者的 CPU 进程均禁用 GPU。

```bash
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
python -B scripts/verify_s3.py --check-current
python -B validation/CFVO_v4.1_math_check.py
python -B -m pytest -q -p no:cacheprovider --tb=short tests
```

## 授权服务器的执行记录

另获生成权限的复现者才能使用此节。使用新 shell、同一模型及数据资产和全新受限目录。不得覆盖原账本。REPO 为带完整历史的仓库，ANALYSIS 为封存提交的检出，MAIN、SMALL 为两个锁定模型目录，DATASETS 为八个分片的根目录。小模型使用[固定配置和权重](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/design.json)，其余六个文件与主模型同源、逐字节相同。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
EXEC=d149a5fc48f75475001652561767cc0916a77be2
S=research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY
cd "$RUN"
mkdir source restricted export tmp
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" HF_HOME="$PWD/tmp/hf" CUDA_CACHE_PATH="$PWD/tmp/cuda"
git -C "$REPO" -c core.autocrlf=true archive --format=tar --output="$RUN/run.tar" "$EXEC" src/vpr experiments/E001/prepare_data.py experiments/CAL01/verifier.py experiments/E001/formal.yaml validation/RQ01_E001/rollout_audit.csv validation/RQ01_PRE01/asset_preparation.json research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01 validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/roster.json validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/policies.json research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY tests/test_e003_reproducibility.py
sha256sum run.tar
tar -xf run.tar -C source
printf '%s\n' "$EXEC" > source/.execution
export PYTHONPATH="$PWD/source:$PWD/source/src"
python -B "source/$S/build_roster.py" "$MAIN" "$SMALL" "$DATASETS" "$EXEC"
python -B "source/$S/guard.py" AB "$MAIN" "$SMALL"
CUDA_VISIBLE_DEVICES="" python -B "source/$S/grade_panel.py" AB "$MAIN"
sha256sum export/commitment.json
```

本次 Windows 源包 SHA-256 为 `cd2505812f310bdccaa9b91c456a3d6be977dc5678bf7ea1ae492245b3d78262`。显式设置 core.autocrlf=true 用于复现原打包行为。Git 版本可影响 tar 头。原包中 30 项 preflight 文件的 SHA-256 均与实测相符。9 项旧源码在 Windows 上导出为 CRLF。见[换行映射](../../research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY/execution_eol.json)及[初检错误复现](logs/audit_eol_before.log)。核验限定此清单，逐项检查原 Git 对象和执行字节。

AB 后停下，核查本次实验自己的预测与脱敏承诺。在 GitHub 封存后回读文件字节及全部清单项，用该次承诺设定 PUBLISHED_LOCK_SHA256。不可套用历史承诺。本轮实际回读的提交为 [0e752751ce500fb5b2b865d33227c81fc940083e](https://github.com/c15726592829-cdog/VPR/commit/0e752751ce500fb5b2b865d33227c81fc940083e)，10 项均匹配。后续阶段的生成在独立进程中运行。

```bash
test -n "$PUBLISHED_LOCK_SHA256"
export PUBLISHED_LOCK_SHA256
python -B "source/$S/guard.py" CD "$MAIN" "$SMALL"
CUDA_VISIBLE_DEVICES="" python -B "source/$S/grade_panel.py" CD "$MAIN"
CUDA_VISIBLE_DEVICES="" python -B "$ANALYSIS/$S/audit_restricted.py" "$MAIN" "$SMALL"
```

固定种子只规定随机流的构造。新设备、批形状和底层算子可能影响逐位输出。公开可复算的是计费、标签使用、统计判定和预测误差。重新解码及验证标签须有服务器原始文件和访问授权。
