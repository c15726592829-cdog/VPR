"""Export approved PRE01 summaries and sanitized logs without copying raw run data."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean

from vpr.io import rows, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def sanitize(text, root):
    text = text.replace(str(root), "<VPR_ROOT>").replace(str(Path.home()), "<USER_HOME>")
    text = re.sub(r"/data1/[^/\s]+/[^/\s]+", "<OTHER_ACCOUNT_PATH>", text)
    text = re.sub(r"GPU-[0-9a-fA-F-]{36}", "<ALLOCATED_GPU_UUID>", text)
    return text


def markdown(path, text):
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")


def report_result(directory, actual, performance, calibration, assets, environment, summary, raw_bytes):
    rows_text = []
    for question in actual["by_question"]:
        prefixes = question["prefixes"]
        estimated = sum(p["frontier"][2]["fixed_tilt_B"] is not None for p in prefixes)
        both = sum(p["frontier"][2]["independent_frontier_B"] is not None
                   and p["frontier"][2]["fit_A"] is not None for p in prefixes)
        rows_text.append(
            f"| {question['question_id']} | {sum(p['present'] for p in prefixes)}/3 | "
            f"{question['correct']}/{question['rollouts']} | {estimated} | {both} |"
        )
    accuracy = actual["observed_accuracy"]
    costs = actual["costs"]
    coverage = actual["coverage_by_conditional_kl"]["0.1"]
    first = coverage["fixed_tilt"]
    second = coverage["independent_frontier"]
    comparison = []
    for label, field in (("固定 u_A", "fixed_tilt_B"), ("同条件 KL", "independent_frontier_B")):
        estimates = [point[field] for q in actual["by_question"] for p in q["prefixes"]
                     for point in p["frontier"] if point["target_conditional_kl_nats"] == 0.1
                     and point["fit_A"] is not None and point[field] is not None]
        relative = [e["relative_gain"] for e in estimates if e["relative_gain"] is not None]
        comparison.append(f"- {label}。{len(estimates)} 个前缀的非加权平均绝对收益 "
                          f"{mean(e['gain'] for e in estimates):.3f} token。" if estimates else f"- {label}。没有可估计前缀。")
        if relative:
            comparison[-1] += f" {len(relative)} 个可估计相对收益的平均为 {mean(relative):.2%}。"
    success_cost = costs["correct"]["mean_generated_tokens"]
    failure_cost = costs["incorrect"]["mean_generated_tokens"]
    cost_text = lambda value: f"{value:.2f} token" if value is not None else "不可估计"
    markdown(directory / "SMOKE_TEST_REPORT.md", f"""
# PRE01 真实模型工程试运行

状态 ENGINEERING_EXECUTED_PENDING_REVIEW，真实轨迹已获得，正式 E001 和科学假设检验为 NOT_RUN。

- 模型为固定 Qwen2.5-1.5B-Instruct。单条最小检查新增 {summary['minimal_check']['new_tokens']} token，EOS/长度、主判分及 JSONL 读写通过。
- 共 {summary['question_count']} 题、{summary['planned_prefixes']} 个计划前缀，构造 {summary['constructed_prefixes']} 个。真实续写 {actual['generated_rollouts']} 条，自动正确 {actual['correct_rollouts']} 条，原始正确率 {accuracy:.2%}。
- 正确路径平均 {cost_text(success_cost)}，失败路径平均 {cost_text(failure_cost)}。判分及分布留原始统计。
- 主预算 0.1 nat，固定倾斜相对收益不可估计 {first['unestimable_of_all_planned']['count']} 个前缀，同预算相对前沿不可估计 {second['unestimable_of_all_planned']['count']} 个。达到 E001 诊断质量门槛的前缀分别为 {first['quality_pass_of_all_planned']['count']} 和 {second['quality_pass_of_all_planned']['count']} 个。
- 完整助手答复与后缀主判分的诊断分歧 {calibration['full_answer_primary_disagreements']} 条，抽出 {calibration['blinded_reviews']} 条进入盲审队列。人工标签 PENDING。

| 题目 ID | 构造前缀 | 自动正确 / 续写 | 可估计固定倾斜前缀 | 可估计同预算前沿前缀 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows_text)}

可估计列基于两批均有计算所需信息。全部四档 KL 的绝对与相对收益、ESS、实际 KL 及排除原因见 [前缀级摘要](frontier_summary.json) 和 [分层覆盖率](coverage_summary.json)。[真实样例](rollout_sample.jsonl) · [计算开销](performance.json)

主预算下的前缀级描述统计如下。缺失值未填零，等权均值只描述可计算前缀。

{chr(10).join(comparison)}
""")
    timing = performance["stages"]["rollout"]
    prefix = performance["stages"]["reference"]
    gpu = performance["device"]
    e001_projection = performance["e001_decode_ceiling_projection_seconds"]
    sample_mix = timing["seconds"] / timing["completed"] * 5760
    markdown(directory / "RESOURCE_REPORT.md", f"""
# PRE01 资源实测

model196 共享物理 GPU 0，进程只见一张 {gpu['model']}。CUDA 环境为 {environment['selected_environment']}。

| 指标 | 实测 |
| --- | --- |
| 模型加载 | {performance['model_load_seconds_this_invocation']:.3f} s |
| 模型参数量占用 | {performance['parameter_bytes'] / 2**30:.3f} GiB |
| 加载前后 allocated 差 | {performance['weight_memory_allocated_delta_bytes'] / 2**30:.3f} GiB |
| 峰值 allocated / reserved | {performance['peak_allocated_bytes_this_invocation'] / 2**30:.3f} / {performance['peak_reserved_bytes_this_invocation'] / 2**30:.3f} GiB |
| 续写 prefill / 新 token | {timing['prefill_tokens']:,} / {timing['generated_tokens']:,} |
| 参考构造 prefill / 新 token | {prefix['prefill_tokens']:,} / {prefix['generated_tokens']:,} |
| 续写生成时间与速度 | {timing['seconds']:.2f} s，{timing['tokens_per_second']:.2f} token/s |
| 续写延迟 p50 / p95 | {timing['latency_seconds_p50_p95'][0]:.3f} / {timing['latency_seconds_p50_p95'][1]:.3f} s |
| 验证 / 分析 / 端到端 | {performance['verification_seconds_this_invocation']:.2f} / {performance['analysis_seconds_this_invocation']:.2f} / {performance['end_to_end_seconds_this_invocation']:.2f} s |
| 运行数据逻辑大小 | {raw_bytes:,} bytes |
| 自动重试 / 未完成预约 | {performance['automatic_retries']} / {performance['abnormal_or_incomplete_requests']} |

按本轮平均逐条续写耗时外推，E001 的 5,760 条约需 {sample_mix/3600:.2f} 小时续写；按 2,949,120 个 token 上限及本轮速度换算约 {e001_projection/3600:.2f} 小时。两者均不含正式研究的全部流程开销。共享 GPU 利用率、实际响应长度、预填充和验证开销会影响正式运行。 [性能记录](performance.json) · [原始数据索引](raw_data_index.json)
""")
    model = assets["model"]
    weight = model["files"]["model.safetensors"]
    markdown(directory / "DEPLOYMENT_REPORT.md", f"""
# model196 独立部署结果

独立运行环境为 {environment['selected_environment']}，Python {environment['python']}，PyTorch 分发版本 {environment['packages']['torch']}，Transformers {environment['packages']['transformers']}。使用共享 H20 前完成 CPU 回归及 CUDA BF16 检查。系统 Python 和现有项目环境未写入。选用兼容的服务器既有 Python/CUDA 发行包时，只将允许的发行包复制到专用 VPR venv。

固定模型 revision {model['revision']}。权重 {weight['bytes']:,} 字节，SHA-256 {weight['sha256']}。tokenizer 与模板、EOS/PAD 已离线验证。GSM8K 和 MATH 的八个已审核分片均通过 SHA-256；按 ID 和内容排除 E001 计划题后共选 {assets['question_count']} 个开发题。

[资产校验](asset_preparation.json) · [服务器环境及版本](environment.json) · [部署命令](deployment_commands.md)
""")


def export(root, run_id, prepared_id, output):
    output.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    raw = root / "results/PRE01" / run_id
    prep = root / "results/PRE01" / prepared_id
    names = {
        "pre01-server-pytest.log": "server_pytest.log",
        "pre01-server-math-check.log": "server_math_check.log",
        f"{run_id}.log": "smoke_test.log",
    }
    for stored, exported in names.items():
        if (logs / stored).is_file():
            text = (logs / stored).read_text(encoding="utf-8", errors="replace")
            (output / exported).write_text(sanitize(text, root), encoding="utf-8", newline="\n")
    assets = read(prep / "asset_preparation.json")
    dump(output / "asset_preparation.json", assets)
    environment = read(logs / "pre01-resource-probe.json")
    environment["tested_commit"] = assets["tested_commit"]
    environment["selected_environment"] = (logs / "pre01-selected-environment.txt").read_text().strip()
    name = environment["selected_environment"]
    filename = logs / f"{name}-requirements.lock"
    lock_text = sanitize(filename.read_text(encoding="utf-8"), root)
    (output / "server_requirements.lock").write_text(lock_text, encoding="utf-8", newline="\n")
    dump(output / "environment.json", environment)

    artifact_files = {
        file.relative_to(raw).as_posix(): {"bytes": file.stat().st_size, "sha256": sha256(file)}
        for file in sorted(raw.rglob("*")) if file.is_file() and file.name != "active.lock"
    }
    status = "ENGINEERING_EXECUTED_PENDING_REVIEW" if "completion.json" in artifact_files else (
        "INCOMPLETE" if artifact_files else "NOT_RUN"
    )
    if status == "ENGINEERING_EXECUTED_PENDING_REVIEW":
        completed = read(raw / "completion.json")
        if completed["files"] != {key: value for key, value in artifact_files.items() if key != "completion.json"}:
            raise ValueError("The completed server artifacts differ from the run's recorded SHA-256 values.")
        environment["actual_pre01_cuda"] = "PASS"
        dump(output / "environment.json", environment)
    dump(output / "raw_data_index.json", {
        "tested_commit": assets["tested_commit"], "run_id": run_id, "status": status,
        "server_alias": "model196", "raw_data_root": f"$VPR_ROOT/results/PRE01/{run_id}",
        "access": "Server-side only over authorized SSH; VPR_ROOT=/data1/<authorized-account>/vpr.",
        "files": artifact_files,
    })
    summary = {"tested_commit": assets["tested_commit"], "run_id": run_id, "status": status,
               "formal_e001": "NOT_RUN", "annotation": "PENDING"}
    if "minimal_check.json" in artifact_files:
        summary["minimal_check"] = read(raw / "minimal_check.json")
    if status == "ENGINEERING_EXECUTED_PENDING_REVIEW":
        actual = read(raw / "analysis.json")
        summary |= {k: actual[k] for k in ("generated_rollouts", "correct_rollouts", "observed_accuracy", "costs",
                                          "verification_status_counts", "hypothesis_tests")}
        summary["planned_prefixes"] = sum(len(q["prefixes"]) for q in actual["by_question"])
        summary["constructed_prefixes"] = sum(p["present"] for q in actual["by_question"] for p in q["prefixes"])
        summary["question_count"] = len(actual["by_question"])
        manifest = read(raw / "run_manifest.json")
        summary["config_sha256"] = manifest["config_sha256"]
        summary["dataset_revisions"] = manifest["dataset_revisions"]
        summary["model_revision"] = assets["model"]["revision"]
        perf = read(raw / "performance.json")
        perf["device"].pop("physical_gpu_uuid", None)
        dump(output / "performance.json", perf)
        dump(output / "frontier_summary.json", {"tested_commit": assets["tested_commit"],
                                                "by_question": actual["by_question"]})
        dump(output / "coverage_summary.json", {"tested_commit": assets["tested_commit"],
                                                "by_conditional_kl": actual["coverage_by_conditional_kl"]})
        dump(output / "calibration_sampling_summary.json", read(raw / "calibration/summary.json"))
        sample = list(rows(raw / "audit_rollout_sample.jsonl"))
        with (output / "rollout_sample.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for row in sample:
                file.write(sanitize(json.dumps(row, ensure_ascii=False, allow_nan=False), root) + "\n")
        report_result(output, actual, perf, read(raw / "calibration/summary.json"), assets, environment, summary,
                      sum(item["bytes"] for item in artifact_files.values()))
    dump(output / "smoke_test_summary.json", summary)


def manifest(directory, commit):
    artifacts = {file.name: {"bytes": file.stat().st_size, "sha256": sha256(file)}
                 for file in sorted(directory.iterdir()) if file.is_file() and file.name != "artifact_manifest.json"}
    dump(directory / "artifact_manifest.json", {
        "tested_commit": commit, "previous_review_baseline": "7088ac121f457bd662bbf8710ffaa9d536814bda",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Committed PRE01 source, local/server CPU logs, checked public assets and authorized model196 run.",
        "formal_e001": "NOT_RUN", "artifacts": artifacts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    server = actions.add_parser("server-export")
    server.add_argument("--root", type=Path, required=True)
    server.add_argument("--run-id", required=True)
    server.add_argument("--prepared-id", required=True)
    server.add_argument("--output", type=Path, required=True)
    index = actions.add_parser("manifest")
    index.add_argument("--directory", type=Path, required=True)
    index.add_argument("--tested-commit", required=True)
    args = parser.parse_args()
    if args.action == "server-export":
        export(args.root, args.run_id, args.prepared_id, args.output)
    else:
        manifest(args.directory, args.tested_commit)
