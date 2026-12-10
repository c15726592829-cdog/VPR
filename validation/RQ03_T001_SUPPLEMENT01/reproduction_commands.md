# 复现与只读核对命令

从补做归档提交的隔离 checkout 运行，保留冻结提交 `c00ca0c669ca0f9a7db6d960c11e8258327d2d6d` 在 Git 历史中。主程序会核对该提交的 design.json 字节和原始资料 SHA-256。以下 Linux 例中的 WORK 取空目录，CPU 环境包含 NumPy 2.2.6、SciPy 1.15.3、CPU Torch 和原项目依赖。Windows 用 PowerShell 设置同名环境变量，再使用同样的模块命令。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/src" PYTHONIOENCODING=utf-8
WORK="$(mktemp -d)"
MOD=research.S3_parameter_realizability.T001_SUPPLEMENT01
python -u -m "$MOD.run" M1 --output "$WORK/M1"
python -u -m "$MOD.run" M2 --output "$WORK/M2"
python -u -m "$MOD.independent" M1 "$WORK/M1" --output "$WORK/M1_independent.json"
python -u -m "$MOD.independent" M2 "$WORK/M2" --output "$WORK/M2_independent.json"
python -m pytest -ra
python validation/CFVO_v4.1_math_check.py
python -m "$MOD.direction_bank" "$WORK/direction_bank"
```

也可把独立核验的输入改为本证据目录的 M1/M2 子目录，只复算既有配对。输出包含壁钟和系统信息，这些字段随主机而变。压缩抽样与方向记录为 UTF-8 JSONL，无 PID、生成文本和 checkpoint。方向库的确定性以归档因子字节为准，QR 浮点库跨平台可能有微小差别。

E001 计数用固定 `validation/RQ01_E001/rollout_audit.csv` 的 `finish_reason` 汇总，并与 `validation/RQ03_T001/e001_replay_metadata.json` 核对。旧 BPO 用原脚本的 `seed(item_id, 'paired-eval', rep)` 和 manifest 中的 eval 顺序列出五臂×八题×两次，对照授权历史存储中 `20261203-variation-discount-step-v2` 的 manifest.json、rollouts.jsonl、sites.json、参考指纹与同名日志。核对过程从未调用旧执行脚本的更新或生成入口。

研究输出的 SHA-256 以各表及 [清单](artifact_manifest.json) 为准。
