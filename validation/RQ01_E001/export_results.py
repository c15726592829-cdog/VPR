"""Publish the completed exploratory E001 results without copying generated text."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from experiments.CAL01.design import SCALES, nested_analysis
from experiments.CAL01.provenance import read_json
from experiments.E001.coverage import ESTIMANDS
from experiments.E001.formal import FORMAL, PROTOCOL, validate_design
from experiments.E001.nested_pairs import point_values, prefix_key, question_bootstrap_index, summarize_changes
from experiments.E001.verify_dual import verifier_view
from vpr.io import _new_file, read_config, rows, seed_for, sha256, write_json


CSV_FIELDS = ("run_id", "dataset", "dataset_revision", "question_id", "prefix_id", "batch_id", "rollout_id",
              "seed", "prefix_tokens", "generated_tokens", "finish_reason", "elapsed_seconds",
              "V0_correct", "V0_verification_status", "V1_correct", "V1_verification_status")


def export_audit(path, inventory):
    with _new_file(path) as file:
        writer = csv.DictWriter(file, CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for item in inventory:
            writer.writerow({k: item[k] for k in CSV_FIELDS if k in item} | {
                f"{label}_{key}": item["verifiers"][label][key]
                for label in ("V0", "V1") for key in ("correct", "verification_status")})


def verified_index(raw, completion):
    signed = completion["sha256"]
    files = {file.relative_to(raw).as_posix(): file for file in sorted(raw.rglob("*"))
             if file.is_file() and file.name not in {"completion.json", "active.lock"}}
    if set(signed) - files.keys():
        raise ValueError("The completed raw file index is missing data.")
    result = {}
    for path, file in files.items():
        digest = sha256(file)
        if path in signed and digest != signed[path]:
            raise ValueError(f"The signed raw artifact has changed: {path}.")
        result[path] = {"bytes": file.stat().st_size, "sha256": digest,
                        "in_completion_record": path in signed}
    return result


def paired_verifiers(config, v0, v1, inventory):
    index = {"V0": {prefix_key(row): row for row in v0}, "V1": {prefix_key(row): row for row in v1}}
    planned = sorted(index["V0"])
    if len(planned) != len(v0) or sorted(index["V1"]) != planned or len(planned) != len(v1):
        raise ValueError("The verifier outputs do not share the full planned-prefix inventory.")
    options = config["analysis"]
    shared_seed = seed_for(config["base_seed"], "verifier_sensitivity_question_bootstrap")
    questions, draws, strata_ok = question_bootstrap_index(planned, options["clustered_bootstrap_repetitions"], shared_seed)
    estimates = {}
    for k, budget in enumerate(options["conditional_kl_nats"]):
        mode_results = {}
        for mode, field in ESTIMANDS.items():
            for cohort in ("estimable", "quality_pass"):
                old, new = {}, {}
                for label, output in (("V0", old), ("V1", new)):
                    for key in planned:
                        point = index[label][key]["frontier"][k]
                        value = point[field] if point["fit_A"] is not None else None
                        if cohort == "quality_pass" and not point["quality"][mode]["passed"]:
                            value = None
                        output[key] = value
                mode_results[mode + "/" + cohort] = {
                    metric: summarize_changes(
                        {key: old[key][metric] if old[key] else None for key in planned},
                        {key: new[key][metric] if new[key] else None for key in planned},
                        planned, questions, draws, strata_ok, options["confidence"])
                    for metric in ("gain", "relative_gain", "ess")
                }
        estimates[str(budget)] = mode_results
    label_pairs = Counter()
    for row in inventory:
        label_pairs[tuple(row["verifiers"][label]["correct"] for label in ("V0", "V1"))] += 1
    return {"estimand": "V1 minus V0 with shared question draws; only common support",
            "verifier_labels": {"V0": "primary", "V1": "sensitivity"},
            "automatic_label_cross_table": {f"V0_{a}_V1_{b}": label_pairs[a, b]
                                            for a in (False, True) for b in (False, True)},
            "question_bootstrap": {"seed": shared_seed, "draws": len(draws),
                                   "grouping": "questions stratified by dataset"},
            "human_calibration": "PENDING", "by_condition_kl": estimates}


def kl_summary(nested):
    fields = {"fixed_tilt_B_KL_drift", "fixed_tilt_B_absolute_KL_drift", "fixed_tilt_B_KL_budget_excess",
              "fixed_tilt_B_KL_budget_excess_fraction_of_target", "fixed_tilt_B_over_budget_indicator",
              "fixed_tilt_B_absolute_KL_drift_quantiles"}
    comparisons = nested["paired_cross_G"]
    return {
        "by_size": {
            size: [{"dataset": row["dataset"], "question_id": row["question_id"], "prefix_id": row["prefix_id"],
                    "points": [{"target_conditional_kl_nats": point["target_conditional_kl_nats"],
                                "B_actual_and_fit": point["fixed_tilt_B"],
                                "diagnostics": {k: value for k, value in point_values(row, i).items() if k in fields}}
                               for i, point in enumerate(row["frontier"])]}
                   for row in results["per_prefix"]]
            for size, results in nested["results"].items()
        },
        "paired": {pair: {budget: {k: v for k, v in metrics.items() if k in fields}
                          for budget, metrics in budgets.items()}
                   for pair, budgets in comparisons.get("comparisons", {}).items()},
        "bootstrap": comparisons.get("bootstrap"), "budget_rule": comparisons.get("KL_over_budget_rule"),
    }


def export(raw, allocation_path, output):
    config = read_config(FORMAL)
    budgets = validate_design(config)
    manifest = read_json(raw / "run_manifest.json")
    identity = manifest["identity"]
    if (manifest["configuration"] != config or identity["config_sha256"] != sha256(FORMAL)
            or identity["protocol_sha256"] != sha256(PROTOCOL)):
        raise ValueError("The exporter used a different E001 formal freeze.")
    completed = read_json(raw / "completion.json")
    indexed = verified_index(raw, completed)
    data = list(rows(raw / "rollouts.jsonl"))
    prefixes = list(rows(raw / "prefixes.jsonl"))
    if len(prefixes) != 90 or len(data) != completed["rollout_count"]:
        raise ValueError("E001 finished inventory does not match the protocol and completion record.")
    output.mkdir(mode=0o700)
    export_audit(output / "rollout_audit.csv", data)
    write_json(output / "prefix_summary.json", {
        "planned_count": 90,
        "prefixes": [{k: p[k] for k in ("dataset", "dataset_revision", "question_id", "prefix_id", "reference_seed")} |
                     {"constructed": p["prefix_token_ids"] is not None,
                      "prefix_tokens": len(p["prefix_token_ids"]) if p["prefix_token_ids"] is not None else None,
                      "missing_reason": "insufficient_distinct_eligible_references" if p["prefix_token_ids"] is None else None}
                     for p in prefixes],
    })
    primary, v1 = list(rows(raw / "frontier.jsonl")), list(rows(raw / "frontier_v1.jsonl"))
    write_json(output / "frontier_summary.json", {"V0": primary, "V1": v1})
    scientific = {"analysis": "exploratory pilot", "V0": read_json(raw / "analysis.json"),
                  "V1": read_json(raw / "analysis_v1.json"), "hypotheses": "PENDING_INDEPENDENT_REVIEW"}
    write_json(output / "scientific_results.json", scientific)
    write_json(output / "coverage_summary.json", {
        label: {delta: {mode: estimates[mode]["coverage"] for mode in ESTIMANDS}
                for delta, estimates in scientific[label]["by_conditional_kl_nats"].items()}
        for label in ("V0", "V1")
    })
    write_json(output / "verifier_sensitivity.json", paired_verifiers(config, primary, v1, data))
    scales = [g for g in SCALES if g <= config["generation"]["rollouts_per_batch"]]
    nested = {label: nested_analysis(config, prefixes, list(verifier_view(data, label)), scales=scales)
              for label in ("V0", "V1")}
    write_json(output / "nested_sampling_summary.json", nested)
    write_json(output / "kl_drift_summary.json", {label: kl_summary(result) for label, result in nested.items()})
    allocation = read_json(allocation_path)
    write_json(output / "environment.json", {k: v for k, v in identity.items() if k != "gpu_uuid"} |
               {"authorization": {k: allocation[k] for k in ("task", "mode", "valid_from", "valid_until",
                                "device_index", "preload_used_mib", "preload_free_mib", "total_mib")}})
    write_json(output / "performance.json", {k: v for k, v in completed.items() if k != "sha256"} |
               {"budget": budgets, "request_ledger": read_json(raw / "request_performance.json"),
                "invocations": [read_json(path) for path in sorted((raw / "invocations").glob("*.json"))]})
    write_json(output / "raw_data_index.json", {"status": "EXECUTED_PENDING_REVIEW",
               "actual_run_commit": identity["git_commit"], "config_sha256": identity["config_sha256"],
               "protocol_sha256": identity["protocol_sha256"], "source": "$VPR_ROOT/results/E001",
               "run_id": identity["run_id"], "completion_sha256": sha256(raw / "completion.json"), "files": indexed})
    print(f"Archived {len(data)} E001 paths from {len(prefixes)} planned prefixes and both verifier analyses.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "allocation", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.raw.resolve()):
        parser.error("Export results separately from the immutable source.")
    export(args.raw, args.allocation, args.output)
