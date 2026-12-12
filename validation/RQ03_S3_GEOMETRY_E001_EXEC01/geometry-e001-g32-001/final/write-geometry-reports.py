#!/usr/bin/env python3
"""Render a report from the actual, independently audited terminal run."""
import argparse
import csv
import json
import math
from pathlib import Path
import re


def load(path):
    return json.loads(path.read_bytes())


def number(value, places=6):
    return "不可估" if value is None else f"{value:.{places}g}"


def quantile(values, percentile):
    seq = sorted(values)
    if not seq:
        return None
    pos = (len(seq)-1)*percentile
    a, b = math.floor(pos), math.ceil(pos)
    return seq[a]+(pos-a)*(seq[b]-seq[a])


def write_data(out,name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def document(out,name,lines):
    (out/name).write_text("\n".join(lines).rstrip()+"\n",encoding="utf-8")


def safe_errors(run):
    output=[]
    for file in sorted((run/"supervision").glob("*.log")):
        lines=[]
        with file.open("r",encoding="utf-8",errors="replace") as stream:
            for line in stream:
                matched = re.fullmatch(r"(ValueError|RuntimeError|ResourceStop|ScoreGateError|PermissionError|AssertionError|torch\.OutOfMemoryError): ([A-Za-z0-9_. ():,=\-]{1,210})",line.strip())
                if matched:
                    lines.append(f"{matched[1]}: {matched[2]}")
        if lines:
            output.append({"log":file.name,"sanitized_errors":lines[-12:]})
    return output


def resources(run,rows,status):
    output={}
    for phase,stage in (("sample","A"),("replay","B"),("score","C")):
        job=status["stages"][stage]
        if job["status"]=="NOT_RUN":
            output[stage]={"status":"NOT_RUN"}
            continue
        obs=run/"supervision"/f"{phase}-resources.jsonl"
        samples=[json.loads(x) for x in obs.read_text().splitlines()] if obs.exists() else []
        devices=[]
        for worker in job.get("workers",[]):
            uuid=worker["device"]
            records=[x for sample in samples for x in sample["devices"] if x["uuid_sha256"]==uuid]
            part=[r for r in rows if r["device_sha256"]==uuid]
            successful=[r for r in part if r[f"{phase}_status"]=="PASS"]
            elapsed=[float(r[f"{phase}_wall_seconds"]) for r in successful]
            completed_positions=sum(int(r["cost_tokens"]) for r in successful)
            seconds=worker.get("wall_seconds")
            complete_path=run/phase/uuid/"COMPLETE.json"
            complete=load(complete_path) if complete_path.exists() else {}
            pending_ns=sum(int(r.get("sample_committed_tokens") or 0) for r in part) if stage=="A" else None
            entry={"physical_index":worker["physical_index"],"uuid_sha256":uuid,
                   "status":"PASS" if complete else job["status"],"planned_paths":len(part),
                   "paths_sealed":len(successful),"positions_sealed":completed_positions,"wall_seconds":seconds,
                   "h20_hours":seconds/3600 if seconds is not None else None,
                   "positions_per_second_sealed_over_window":completed_positions/seconds if seconds else None,
                   "sample_committed_tokens_including_partial":pending_ns,
                   "sample_count":len(records),"min_smi_free_mib":min((x["free_mib"] for x in records),default=None),
                   "mean_smi_utilization_percent":sum(x["gpu_utilization_pct"] for x in records)/len(records) if records else None,
                   "p50_path_seconds":quantile(elapsed,.50),"p95_path_seconds":quantile(elapsed,.95),
                   "observed_max_sealed_context":max((int(r["max_context_tokens"]) for r in successful),default=None),
                   "resource_snapshot":complete.get("resource"),"execution_counts":complete.get("counts"),
                   "phase_seconds":complete.get("phase_seconds")}
            if stage=="B":
                for key in ("replay_cpu_worker_service_seconds","replay_gpu_forward_and_value_wall_seconds",
                            "replay_queue_wait_seconds","replay_scalar_checks"):
                    entry[key] = sum(float(r[key]) for r in successful)
            devices.append(entry)
        output[stage]={"status":job["status"],"approved_total_H20_hours":sum(w["approved_seconds"]/3600 for w in job.get("workers",[])),
                       "observations":len(samples),"devices":devices,"min_disk_available_bytes":min(
                           (sample["disk_available_bytes"] for sample in samples),default=job.get("start_disk_available_bytes"))}
    return output


def science_report(archive):
    raw=load(archive/"formal_analysis.json")
    estimates=raw["V0_primary"]
    out=["# G32 Fisher 与 H3 科学证据","",
         "正式分析状态为 EXECUTED_PENDING_REVIEW。V0 为主自动验证器，CAL01-V1.0 为敏感性分析。人工正确性校准保持 PENDING，统计结论维持探索性。B 批用于独立评价。",
         "", "## 四项主要估计","", "| 对比 | V0 点估计 | Bonferroni 调整后名义 98.75% 区间 | 有效 Bootstrap |",
         "| --- | ---: | --- | ---: |"]
    names={
        "H3_1_free_B_correctness":"H3.1 自由方向的 B 正确率导数",
        "H3_1_free_minus_equal_B_cost":"H3.1 自由 − 等值的 B 条件成本导数",
        "H3_2_local_A_chi_B_cost_rank_correlation":"H3.2 A 可实现率与 B 条件成本导数的秩相关",
        "H3_3_equal_B_cost_d64_minus_d16":"H3.3 d64 − d16 的 B 等值条件成本导数",
    }
    for key,label in names.items():
        ci=estimates["stratified_primary_intervals"][key]
        text="不可估" if ci["interval"] is None else "["+", ".join(number(value) for value in ci["interval"])+"]"
        out.append(f"| {label} | {number(estimates['estimate'][key])} | {text} | {ci['valid_replicates']}/2,000 |")
    out.extend(["","H3.2 共同可估前缀为 "+str(estimates["details"]["H3_2_common_prefixes"])+"/12。按冻结标准判读 H3.3 时同时核对 A 的嵌套保留跨度及可行能量。区间以固定十二个前缀为条件。秩、活跃集、零成功、零能量及不可估分母见完整统计。",
                "", "## 几何与次要分析","","| 指标 | V0 A | V0 B | V1 A | V1 B |",
                "| --- | ---: | ---: | ---: | ---: |"])
    cells=[raw[section]["raw_score"][batch] for section in ("V0_geometry","V1_summary") for batch in ("A","B")]
    for field,title in (("p","自动正确率"),("mu_plus","成功质量加权成本"),("equal_question_cost","题均条件成本"),
                        ("V","条件中心化响应能量")):
        out.append(f"| {title} | "+" | ".join(number(cell[field]) for cell in cells)+" |")
    out.extend(["","完整归档保留三种维度的原始及条件中心化 Fisher、特征值、数值秩、条件数、五类约束的 A/B 评价、表示损失、正确性约束损失、可实现能量及 χ。次要 H3.2 保留逐前缀预测和对应 B 评价值。δ=0.01 nat 的 KL 匹配覆盖混合等值方向。设备分层和 V1 保留各自支持及 2,000 次 Bootstrap。名义置信水平受非正则情形影响。[统计和逐前缀数据](formal_analysis.json) · [逐路径指标](labeled_score_dataset.json)"])
    document(archive,"SCIENTIFIC_RESULTS.md",out)


def render(run,out):
    status=load(out/"execution_status.json")
    with (out/"rollout_audit.csv").open(encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    total=status["totals"]
    stages=status["stages"]
    q=load(run/"share/qualification_evidence.json")
    timing=resources(run,rows,status)
    write_data(out,"gpu_resource_summary.json",timing)
    failure=safe_errors(run)
    write_data(out,"execution_log_summary.json",{"worker_log_excerpts":failure,
                 "excerpts_contain_only_safe_error_codes":True,"raw_logs":"Recorded in the restricted artifact index"})
    reports=["# GEOMETRY-E001-EXEC01 执行报告", "",
             f"运行编号为 {status['run_id']}，执行提交为 {status['execution_commit']}，归档状态为 {status['status']}。",
             f"预生成承诺提交为 {status['pre_sampling_archive_commit']}。负责人六项授权分别受冻结的阶段验收约束。Q 使用两张已登记 H20，GPU 计算保持 FP32 eager canonical，路径概率与 Score 累加为 FP64。阶段批准及窗口见执行状态。",
             "", "## 阶段结果", "", "| 阶段 | 状态 | 已核验分母 |", "| --- | --- | --- |"]
    details={"Q":"2×27 个探针，2×20 次 JVP，新增生成 token 为 0",
             "A":f"{total['sample_complete_paths']}/768 条封账路径，{total['committed_tokens']:,} 个已提交 token",
             "B":f"{total['replay_complete_paths']}/768 条路径，{total['replay_verified_tokens']:,} 个已独立核验位置",
             "C":f"{total['score_complete_paths']}/768 条路径，{total['score_verified_positions']:,} 个已封账位置",
             "D":f"{total['dual_label_paths']}/768 条双标签，人工 PENDING",
             "S":"四项冻结主检验及预登记敏感性分析" if stages["S"]["status"]=="PASS" else "科学估计未执行"}
    for name in "QABCDS":
        reports.append(f"| {name} | {stages[name]['status']} | {details[name]} |")
    if status["status"]=="STOPPED":
        reports.extend(["",f"停止阶段为 {status['stopped_at']}，调度原因为 {status['stop_reason']}。"])
        for item in failure:
            for line in item["sanitized_errors"]:
                reports.append(f"- {item['log']} 记录 {line}。")
        reports.append("原始账本、未决位置及原始日志继续保存在授权服务器。未完成的路径和未执行阶段均保留计划分母。")
    if status.get("preflight_recovery"):
        reports.extend(["","第一轮启动前检查因 Windows 写入的七位小数 UTC 时间无法被服务器 Python 解析而停止。修正外部调度器的解析后沿用同一冻结提交、计划和原种子启动。该次预检中生成请求为 0。"])
    reports.extend(["", "## 实测资源", "",
                    f"Q 合计 {q['scheduler']['aggregate_device_wall_seconds']/3600:.4f} H20·h，资格范围为 DEVICE_IDENTITY_ONLY。"])
    for stage,item in timing.items():
        if item["status"]=="NOT_RUN":
            continue
        hours=sum(x["h20_hours"] or 0 for x in item["devices"])
        reports.append(f"{stage} 阶段设备作业窗口合计 {hours:.4f} H20·h。共享 GPU 负载、CPU 等待及路径成本见可机读资源归档。")
    reports.extend(["", "## 核验与数据边界", "",
                    "独立 CPU 审计读取保存的 SQLite、样本封条、随机位坐标及区间见证，重算实际覆盖、路径 log-prob 和已封账的路径 Score。有限探针及自动标签的科学适用范围沿用冻结协议。原始文本、逐词表原值、权重、随机位和种子留在授权服务器。",
                    "", "G64/G128、实际参数扰动和优化、训练及持久权重更新均为 NOT_RUN。项目保留原 CPU 回归日志及历史负面证据。"])
    if stages["S"]["status"]=="PASS":
        reports.extend(["","[探索性科学结果](SCIENTIFIC_RESULTS.md)"])
        science_report(out)
    reports.extend(["","[逐路径审计](rollout_audit.csv) · [实际状态](execution_status.json) · [独立核验](independent_verification.json) · [资源](gpu_resource_summary.json) · [原始数据索引](raw_data_index.json)"])
    document(out,"EXECUTION_REPORT.md",reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(args.run,args.output)
