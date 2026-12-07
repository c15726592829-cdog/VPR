"""Export only permitted statistics from completed or pending LEN01 plans."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from experiments.CAL01.provenance import read_json
from experiments.LEN01.analyze import analyze, public_rows, write_table
from experiments.LEN01.prepare import BASELINE, CONFIG, ROOT, load_config
from experiments.LEN01.resources import project_resources
from experiments.LEN01.run import check_pair, completion_index
from vpr.io import read_config, sha256, write_json


CAL01 = ROOT / "validation/RQ01_CAL01"
PRE01 = ROOT / "validation/RQ01_PRE01"


def observed_run(raw, plan, caps, config):
    if raw is None:
        return [], "NOT_RUN", {"status": "NOT_RUN", "actual_run_commit": None, "files": {}}, {}, {}
    manifest = read_json(raw / "run_manifest.json")
    if (manifest["profile"] != config or manifest["config_sha256"] != sha256(CONFIG)
            or read_json(raw / "plan.json") != {"pairs": plan, "caps": caps}):
        raise ValueError("LEN01 saved run and CPU plan disagree.")
    index = completion_index(raw)
    completion = raw / "completion.json"
    if completion.exists() and index != read_json(completion)["files"]:
        raise ValueError("The completed run differs from its SHA-256 manifest.")
    status = "EXECUTED_PENDING_REVIEW" if completion.exists() else "EXECUTED_INCOMPLETE"
    records = [read_json(p) for p in sorted((raw / "pairs").glob("*.json"))]
    for record in records:
        if check_pair(*record["rollouts"]) != record["pairing"]:
            raise ValueError("Unexpected pair mismatch against saved token IDs.")
    incomplete = {}
    for pair in plan:
        for cap in caps:
            ledger = raw / "request_ledger" / str(cap)
            seed = pair["pair_seed"]
            if (ledger / f"{seed}.result.json").exists():
                incomplete[pair["pair_id"], cap] = "GENERATED_NO_VERIFIED_PAIR"
            elif (ledger / f"{seed}.request.json").exists():
                incomplete[pair["pair_id"], cap] = "RESERVED_OUTCOME_UNKNOWN"
    perf_path = raw / "performance.json"
    performance = read_json(perf_path) if perf_path.exists() else {}
    checkpoint_logs = [read_json(p) for p in sorted((raw / "invocations").glob("*.json"))]
    performance["invocations"] = [{key: v for key, v in event.items() if key not in {
        "allocation_reference", "allocation_sha256", "device"}} |
        {"gpu_model": event["device"]["model"], "preload_used_mib": event["device"]["preload_used_mib"],
         "device_total_mib": event["device"]["total_mib"]} for event in checkpoint_logs]
    return records, status, {"status": status, "actual_run_commit": manifest["commit"],
                            "config_sha256": manifest["config_sha256"], "files": index,
                            "source": "Authorized model196 VPR LEN01 run directory"}, performance, incomplete


def export(cpu, output, raw):
    config = load_config()
    preflight = read_json(cpu / "cpu_preflight.json")
    plan = read_json(cpu / "plan.json")["pairs"]
    if len(plan) * 2 != config["max_requests"] or preflight["config_sha256"] != sha256(CONFIG):
        raise ValueError("CPU plan/config mismatch.")
    records, status, source, performance, incomplete = observed_run(raw, plan, config["caps"], config)
    table = list(public_rows(plan, records, config["caps"], status, incomplete))
    write_table(output / "paired_rollouts_audit.csv", table)
    for key, artifact in analyze(table, config["conditional_kl_nats"], status).items():
        write_json(output / (key + ".json"), artifact)
    bytes_total = sum(entry["bytes"] for entry in source["files"].values()) or None
    estimates = project_resources(read_config(BASELINE), read_json(PRE01 / "performance.json"), table,
                                  list(read_table_legacy()), bytes_total,
                                  complete=status == "EXECUTED_PENDING_REVIEW")
    prior = {(r["G"], r["cap"]): r for r in read_json(CAL01 / "resource_estimates.json")["rows"]}
    for estimate in estimates["rows"]:
        previous = prior[estimate["G"], estimate["cap"]]
        estimate["PRE01_based_logical_disk_mix_bytes"] = previous["raw_disk_logical_bytes_observed_mix"]
        estimate["PRE01_based_disk_length_stress_bytes"] = previous["raw_disk_logical_bytes_length_stress_scenario"]
    estimates["LEN01"] = status
    write_json(output / "resource_estimates.json", estimates)
    write_json(output / "performance.json", performance | {"LEN01": status, "actual_run_commit": source["actual_run_commit"]})
    write_json(output / "raw_data_index.json", source | {"PRE01_read_only_source": preflight["readiness"]["PRE01"],
                                                       "verified_prefix_file_sha256": preflight["readiness"]["verified_prefix_file_sha256"]})
    write_json(output / "environment.json", {k: preflight[k] for k in ("commit", "python", "platform", "packages", "config_sha256")}
               | {"cpu_cuda_visibility": "", "replay_status": preflight["verification"]["status"], "LEN01": status})
    write_json(output / "integration_summary.json", preflight["verification"] |
               {"readiness": preflight["readiness"], "cpu_tested_commit": preflight["commit"]})


def read_table_legacy():
    import csv
    with (CAL01 / "pre01_rollouts_audit.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            yield row | {"generated_tokens": int(row["generated_tokens"]), "V0_correct": row["V0_correct"] == "True"}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or (args.raw and output.is_relative_to(args.raw.resolve())):
        parser.error("Create evidence in a new directory outside the raw run.")
    output.mkdir(parents=True)
    export(args.cpu, output, args.raw)
    print(f"Archived {datetime.now(timezone.utc).date()} evidence ({'raw run' if args.raw else 'NOT_RUN'}).")


if __name__ == "__main__":
    main()
