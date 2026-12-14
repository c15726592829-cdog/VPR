# CPU 复算与受限验证

读者可在 Linux 上用已安装的冻结依赖复算脱敏部分。用 Git 对象的 LF 字节，避免 Windows 自动换行转换影响清单。所有生成文件存放于新的受控工作目录。以下以本 PR 的归档提交为当前 HEAD，要求空白 OUT、两个可用逻辑 CPU 及原依赖环境。计算环境为 Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3、mpmath 1.3.0、transformers 4.57.6、tokenizers 0.22.2、Math-Verify 0.8.0、PyArrow 21.0.0。资源回执记录版本与源码。若跨平台复算出现浮点差异，应核查 BLAS、依赖和运行平台，保留失败记录。

## GitHub 脱敏输入

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 RAYON_NUM_THREADS=1
export BLIS_NUM_THREADS=1 ARROW_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset RUN FROZEN_SOURCE
export OUT="$(mktemp -d)"
mkdir "$OUT/work" "$OUT/private" "$OUT/release"
export TMPDIR="$OUT/private"
code=research/S3_parameter_realizability/GEOMETRY_E001_CALDIAG01
rev=$(git rev-parse HEAD)
python -B "$code/verify_archive.py"
git -c core.autocrlf=false archive HEAD research experiments src validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001 | tar -xf - -C "$OUT/work"
cd "$OUT/work"
for stage in inventory resampling subsets geometry_diag checks mechanisms
do
  taskset -c 0,1 python -B -u "$code/execute.py" "$stage" "$rev"
done
```

若 CPU 0、1 不在可用集合，改用实际可用的一对编号。无 RUN 时仅校验脱敏身份、原索引与结果关联，不访问受限数据，不生成盲包。输出中的受限字段与资源记录将不同。可据归档逐项核对浮点结果、共同支持和选择哈希。

## 授权管理员的原环境复现

须使用独立空白 OUT。按上节设置环境，在切换目录前将原始 G32 执行目录设为 RUN，原执行 checkout 设为 FROZEN_SOURCE。原环境要求原相对布局，含同级的历史 E001、数据分片与 tokenizer。禁止将原始资产拷入仓库。原受限核验只需要 tokenizer，无需加载模型。原始路径和映射禁止写入日志。两份分发副本使用系统随机盲码，只核对双射和内容，不能以复现为由分派替代样本。

```bash
export RUN="$AUTHORIZED_G32_RUN"
export FROZEN_SOURCE="$RUN/source"
git -c core.autocrlf=false archive 930c2aba2fa638ab4b2daf4b25e5fb5892a029c0 validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001 | tar -xf - -C "$OUT/work"
run_cpu_stage () {
  revision="$1"
  component="$2"
  cores="$3"
  git -c core.autocrlf=false archive "$revision" "$code" | tar -xf - -C "$OUT/work"
  (cd "$OUT/work" && taskset -c "$cores" python -B -u "$code/execute.py" "$component" "$revision")
}
run_cpu_stage 989c454881f31f3233c3fb692693c6158f9b0417 inventory 2,3
run_cpu_stage 7fd1e87867938b9b4b6862a66cbdc3e1a02ec663 resampling 2,3
run_cpu_stage 4677f781f5209463171a04820bf28dced73bb826 restricted 4,5
run_cpu_stage bda01448e0f1de364a3d8a5c8b93e4f5110ab6e9 subsets 4,5
run_cpu_stage 3f81ac7f7f01b969d8199de0548920fe7aad38a7 geometry_diag 4,5
run_cpu_stage fc23ff9a38a38479b8b754f4d45098675f8048d6 checks 4,5
run_cpu_stage f2b774cf57c5d6ab7175e76176ddf902aed071fa mechanisms 4,5
```

复现示例串行化运行，原作业 resampling 与 restricted 有重叠。分析只用旧数据。人工分派与裁决不由这些命令触发。运行标签重放时保留全部校验失败并停止关联环节。盲审材料、日志中的受限字段与身份表均不得上传。

## 证据校验

verify_archive.py 只读 Git 对象和脱敏文件。清单采用文件字节数和 SHA-256，自身摘要由 Git 提交和 PR 单独绑定。先按 SHA 校验，再按模块复算。原主检验的历史字段按[统计更正](BOOTSTRAP_INTERPRETATION_ERRATUM.md)解释。
