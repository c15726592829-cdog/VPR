"""Collect one approved E001 run and publish its evidence after clean completion."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import sleep

REPOSITORY = "c15726592829-cdog/VPR"
BRANCH = "research/rq01-e001-formal-pilot"
BASELINE = "c63531fb11908df5d14fe6e1f00bbd7691240871"
FREEZE = "a46821850058700f9bc136b5f71173c0e354567b"
RUN = "e001-g128-001"
EVIDENCE = Path("validation/RQ01_E001")
EXPORT_FILES = (
    "rollout_audit.csv", "prefix_summary.json", "frontier_summary.json", "coverage_summary.json",
    "nested_sampling_summary.json", "kl_drift_summary.json", "verifier_sensitivity.json",
    "performance.json", "environment.json", "raw_data_index.json", "scientific_results.json",
)
LOGS = ("generation.log", "final_export.log")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "model196")
SCP = ("scp", "-q", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes")
PROXY = "http://127.0.0.1:7897"


def command(args, *, cwd=None, timeout=120, check=True):
    return subprocess.run(args, cwd=cwd, timeout=timeout, check=check, capture_output=True, text=True, encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_text(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def sanitize(log):
    log = re.sub(r"/data1/[^/\s]+/vpr/experiments/E001/[a-f0-9]{40}/repository", "<VPR_REPO>", log)
    log = re.sub(r"/data1/[^/\s]+/vpr/environments/pre01-cuda-reuse", "<PRE01_VENV>", log)
    log = re.sub(r"/data1/[^/\s]+/[^/\s]+/\.venv", "<SHARED_PYTHON_RUNTIME>", log)
    log = re.sub(r"/data1/[^/\s]+", "<AUTHORIZED_ROOT>", log)
    log = re.sub(r"GPU-[a-fA-F0-9-]{36}", "<GPU_UUID>", log)
    return "\n".join(line.rstrip() for line in log.splitlines()) + "\n"


def await_export(deadline):
    location = command([*SSH, f'printf "%s" "/data1/$(id -un)/vpr/experiments/E001/{FREEZE}/execution-{RUN}"']).stdout
    if not re.fullmatch(r"/data1/[A-Za-z0-9_.-]+/vpr/experiments/E001/[a-f0-9]{40}/execution-e001-g128-001", location):
        raise RuntimeError("Unexpected authorized server directory.")
    while datetime.now(timezone.utc) < deadline:
        try:
            result = command([*SSH, "test ! -f " + location + "/finalization_status || cat " + location + "/finalization_status"],
                             timeout=20, check=False)
            status = result.stdout.strip() if result.returncode == 0 else ""
        except subprocess.TimeoutExpired:
            status = ""
        if status == "CPU_EXPORT_EXIT=0":
            return location
        if status:
            raise RuntimeError(f"Server stopped without a completed scientific export: {status}")
        sleep(60)
    raise TimeoutError("The approved execution plus analysis wait window elapsed.")


def fetch_export(location, work):
    work.mkdir(parents=True, exist_ok=False)
    for name in (*EXPORT_FILES, *LOGS):
        remote = location + ("/evidence/" if name in EXPORT_FILES else "/") + name
        local = work / name
        for attempt in range(3):
            scp = command([*SCP, "model196:" + remote, str(local)], timeout=300, check=False)
            if scp.returncode:
                if attempt < 2:
                    sleep(10)
                continue
            expected = command([*SSH, "sha256sum " + remote], timeout=30, check=False)
            if expected.returncode == 0 and expected.stdout.split()[0] == digest(local):
                break
        else:
            raise RuntimeError(f"Could not verify transferred evidence {name}.")


def validate_export(directory):
    environment = read(directory / "environment.json")
    raw = read(directory / "raw_data_index.json")
    performance = read(directory / "performance.json")
    if (environment["git_commit"] != FREEZE or raw["actual_run_commit"] != FREEZE or raw["run_id"] != RUN
            or raw["status"] != "EXECUTED_PENDING_REVIEW" or not re.fullmatch(r"[0-9a-f]{64}", raw["completion_sha256"])
            or raw["config_sha256"] != environment["config_sha256"] or raw["protocol_sha256"] != environment["protocol_sha256"]):
        raise ValueError("The server export is not the approved completed E001 run.")
    prefix = read(directory / "prefix_summary.json")
    if prefix["planned_count"] != 90 or len(prefix["prefixes"]) != 90:
        raise ValueError("The full planned denominator is absent from the export.")
    with (directory / "rollout_audit.csv").open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    identities = {(r["dataset"], r["question_id"], r["prefix_id"], r["batch_id"], r["rollout_id"]) for r in records}
    expected = 256 * sum(row["constructed"] for row in prefix["prefixes"])
    if (len(records) != performance["rollout_count"] or len(identities) != len(records) or len(records) != expected
            or any(row["run_id"] != RUN or not 0 < int(row["generated_tokens"]) <= 1024 for row in records)
            or sum(int(r["generated_tokens"]) for r in records) != performance["generation_tokens"]):
        raise ValueError("The text-free rollout table does not reconcile to the complete run.")
    return environment, raw, performance, records


def report_results(directory):
    env, raw, perf, records = validate_export(directory)
    science = read(directory / "scientific_results.json")
    prefix = read(directory / "prefix_summary.json")
    active = sum(p["constructed"] for p in prefix["prefixes"])
    executed_refs = perf["prefix_reference_count"]
    result_log = sanitize((directory / "generation.log").read_text(encoding="utf-8"))
    # Topics and labels are static; only verified counts and observed estimands populate reports.
    if "E001 process exit_code=0" not in result_log:
        raise ValueError("A successful GPU exit is required for final archival.")
    write_text(directory / "generation.log", result_log)
    write_text(directory / "final_export.log", sanitize((directory / "final_export.log").read_text(encoding="utf-8")))
    report = [
        "# E001 执行报告", "", "**EXECUTED_PENDING_REVIEW**", "",
        f"已完成正式探索性 G128、1024 pilot。90 个计划前缀中构造 {active} 个。参考路径请求 {executed_refs} 次，"
        f"正式续写 {len(records):,} 次，生成 {perf['generation_tokens']:,} token，另生成 {perf['prefix_reference_generated_tokens']:,} 个参考 token。"
        "冻结模型和串行 backend 保持一致。请求及 token 用量由原始账本记录。", "",
        f"运行 ID {RUN}，GPU 实际执行提交 {FREEZE}。配置 SHA-256 {env['config_sha256']}。协议 SHA-256 {env['protocol_sha256']}。", "",
        f"正式续写 GPU 生成耗时 {perf['rollout_generation_seconds']/3600:.3f} 小时，参考生成耗时 "
        f"{perf['prefix_generation_seconds']:.2f} 秒。模型加载、峰值显存、总用量以及预填充见性能记录。", "",
        f"已保存 {len(raw['files']):,} 件原始文件的大小与哈希。授权窗口、设备和精确软件版本见环境记录。", "",
        "[性能](performance.json) · [环境](environment.json) · [逐路径账本表](rollout_audit.csv) · [原始数据索引](raw_data_index.json)",
    ]
    write_text(directory / "EXECUTION_REPORT.md", "\n".join(report) + "\n")
    scores = [
        "# E001 探索性结果", "", "H1.1–H1.3 的探索性结果已生成，等待独立科研审核。人工校准 PENDING。", "",
        "| 验证口径 | 自动正确 | 总路径 | 自动正确率 |", "| --- | ---: | ---: | ---: |",
    ]
    for label in ("V0", "V1"):
        n = sum(r[label+"_correct"] == "True" for r in records)
        scores.append(f"| {label} | {n:,} | {len(records):,} | {n/len(records):.2%} |")
    scores += ["", "主条件 KL 0.1 nat。以下为可估计群体的 B 相对收益题级平均值与各自质量通过覆盖。", "",
               "| 验证口径 | 估计目标 | B 相对收益 | 质量覆盖 |", "| --- | --- | ---: | ---: |"]
    for label in ("V0", "V1"):
        for mode in ("fixed_tilt", "independent_frontier"):
            row = science[label]["by_conditional_kl_nats"]["0.1"][mode]
            delta = row["effect_and_prediction_by_cohort"]["frontier_estimable"]["relative_gain_B"]["point"]
            coverage = row["coverage"]["quality_pass_of_all_planned"]
            value = f"{delta:.2%}" if delta is not None else "不可估计"
            scores.append(f"| {label} | {mode} | {value} | {coverage['count']}/{coverage['denominator']} |")
    scores += ["", "完整科学结果分别给出 H1.1 的收益及低成本尾部、H1.2 的留题预测与理论对照，以及 H1.3 的同题非根前缀配对。"
               "同一前缀的 V0/V1 与 G 层级差异据共同支持和题级 Bootstrap 审核。", "",
               "[科学结果全文](scientific_results.json) · [覆盖](coverage_summary.json) · [验证器敏感性](verifier_sensitivity.json) · "
               "[嵌套 G](nested_sampling_summary.json) · [KL 漂移](kl_drift_summary.json)"]
    write_text(directory / "SCIENTIFIC_RESULTS.md", "\n".join(scores) + "\n")


def archive_manifest(repo, status):
    directory = repo / EVIDENCE
    manifest = EVIDENCE / "artifact_manifest.json"
    changed = {path for path in command(["git", "diff", "--cached", "--name-only", "-z", BASELINE],
                                      cwd=repo).stdout.split("\0") if path and path != manifest.as_posix()}
    previous = {"validation/RQ01_LEN01_R1/raw_data_index.json", "validation/RQ01_PRE01/asset_preparation.json",
                "validation/RQ01_CAL01/sampling_design.json", "validation/CFVO_v4.1_math_check.py"}
    files = {}
    for path in sorted(changed | previous):
        blob = subprocess.check_output(["git", "cat-file", "blob", ":" + path], cwd=repo)
        files[path] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    execution = read(directory / "environment.json")
    write_text(repo / manifest, json.dumps({"status": status, "reviewed_baseline": BASELINE,
        "execution_commit": FREEZE, "run_id": RUN, "config_sha256": execution["config_sha256"],
        "protocol_sha256": execution["protocol_sha256"], "new_or_updated_paths": len(changed) + 1,
        "hash_basis": "Canonical Git blob bytes. Manifest excludes itself.", "files": files},
        indent=2, ensure_ascii=False) + "\n")


def publish(work, repo, expected_parent):
    git_env = {**os.environ, "HTTPS_PROXY": PROXY, "HTTP_PROXY": PROXY}
    current = subprocess.check_output(["gh", "api", f"repos/{REPOSITORY}/git/ref/heads/{BRANCH}",
                                      "--jq", ".object.sha"], env=git_env, text=True).strip()
    if current != expected_parent or command(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip() != expected_parent:
        raise RuntimeError("The publication branch changed. Export is retained for independent review.")
    directory = repo / EVIDENCE
    for name in (*EXPORT_FILES, *LOGS):
        shutil.copyfile(work / name, directory / name)
    report_results(directory)
    command(["git", "add", "--", EVIDENCE.as_posix()], cwd=repo)
    archive_manifest(repo, "EXECUTED_PENDING_REVIEW")
    command(["git", "add", "--", (EVIDENCE / "artifact_manifest.json").as_posix()], cwd=repo)
    command(["git", "diff", "--cached", "--check"], cwd=repo)
    command(["git", "commit", "-m", "Archive completed exploratory E001 GPU evidence"], cwd=repo)
    latest = command(["git", "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    for retry in range(3):
        result = command(["git", "-c", f"http.proxy={PROXY}", "-c", "http.sslBackend=openssl",
                          "-c", "http.version=HTTP/1.1", "-c", "http.lowSpeedLimit=1",
                          "-c", "http.lowSpeedTime=45", "-c", "credential.https://github.com.helper=",
                          "-c", "credential.https://github.com.helper=!gh auth git-credential",
                          "push", "origin", "HEAD:refs/heads/" + BRANCH], cwd=repo, timeout=240, check=False)
        seen = subprocess.run(["gh", "api", f"repos/{REPOSITORY}/git/ref/heads/{BRANCH}", "--jq", ".object.sha"],
                              env=git_env, capture_output=True, text=True, timeout=30)
        if seen.returncode == 0 and seen.stdout.strip() == latest:
            print(f"Final E001 evidence verified on GitHub at {latest}.", flush=True)
            return
        if seen.returncode == 0 and seen.stdout.strip() != expected_parent:
            raise RuntimeError("The remote branch no longer matches the reviewed publication base.")
        if retry < 2:
            sleep(30)
    raise RuntimeError("Final evidence is committed locally; the GitHub push could not be verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--expected-parent", required=True)
    parser.add_argument("--not-after", required=True)
    args = parser.parse_args()
    location = await_export(datetime.fromisoformat(args.not_after) + timedelta(hours=6))
    fetch_export(location, args.staging.resolve())
    publish(args.staging.resolve(), args.checkout.resolve(), args.expected_parent)
