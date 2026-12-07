# model196 独立部署结果

独立运行环境为 pre01-cuda-reuse，Python 3.10.21，PyTorch 分发版本 2.13.0，Transformers 4.57.6。使用共享 H20 前完成 CPU 回归及 CUDA BF16 检查。系统 Python 和现有项目环境未写入。选用兼容的服务器既有 Python/CUDA 发行包时，只将允许的发行包复制到专用 VPR venv。

固定模型 revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。权重 3,087,467,144 字节，SHA-256 dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee。tokenizer 与模板、EOS/PAD 已离线验证。GSM8K 和 MATH 的八个已审核分片均通过 SHA-256；按 ID 和内容排除 E001 计划题后共选 6 个开发题。

[资产校验](asset_preparation.json) · [服务器环境及版本](environment.json) · [部署命令](deployment_commands.md)
