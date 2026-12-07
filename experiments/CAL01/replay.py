"""Replay PRE01 on CPU from immutable audited files; publish summaries without response text."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import math
from pathlib import Path
from statistics import mean

from experiments.CAL01.annotations import review_packet, summarize
from experiments.CAL01.design import resource_scenarios
from experiments.CAL01.frontier import BUDGETS, diagnose, moments
from experiments.CAL01.provenance import read_json, verify_archive, verify_question_sources
from experiments.CAL01.verifier import VERSION, verify_candidate
from experiments.E001.calibrate_verifier import draw_calibration_sample
from experiments.E001.verify_answers import verify_rollouts
from vpr.io import _new_file, rows, seed_for, sha256, write_json, write_rows


ROOT = Path(__file__).resolve().parents[2]
PRE01 = ROOT / "validation/RQ01_PRE01"
PREFIX = ("dataset", "question_id", "prefix_id")
COLUMNS = (*PREFIX, "batch_id", "rollout_id")
CASE = ("gsm8k", "gsm8k:train:main:2791", "P2")
TOLERANCES = {"conditional_kl": 1e-10, "frozen_u": 1e-9, "gain": 1e-7,
              "relative_gain": 1e-9, "ess": 1e-7, "saturation_kl": 1e-10}


def key(row, fields=COLUMNS):
    return tuple(row[field] for field in fields)


def group_stats(group, version, cutoff=None):
    successes = [r["generated_tokens"] for r in group if r[f"{version}_correct"]]
    failures = [r["generated_tokens"] for r in group if not r[f"{version}_correct"]]
    low = sum(c <= cutoff for c in successes) if cutoff is not None else None
    status_counts = Counter(r[f"{version}_status"] for r in group)
    return {"n": len(group), "success_probability": len(successes) / len(group) if group else None,
            "success": moments(successes), "failure": moments(failures),
            "low_cost_success_count": low,
            "low_cost_success_conditional_mass": low / len(successes) if low is not None and successes else None,
            "low_cost_success_full_mass": low / len(group) if low is not None and group else None,
            "status_counts": dict(status_counts),
            "status_fractions": {status: n / len(group) for status, n in status_counts.items()}}


def aggregate(group_points):
    answer = {}
    for i, delta in enumerate(BUDGETS):
        points = [row["points"][i] for row in group_points]
        estimable = [p for p in points if p["B_fixed"] is not None]
        answer[str(delta)] = {
            "dual_batch_estimable": len(estimable), "planned": len(points),
            "mean_gain_tokens": {field: mean(p[field]["gain"] for p in estimable) if estimable else None
                                 for field in ("fit_A", "fit_B", "B_fixed")},
            "mean_relative_gain": {field: mean(p[field]["relative_gain"] for p in estimable) if estimable else None
                                   for field in ("fit_A", "fit_B", "B_fixed")},
            "mean_fixed_B_actual_kl": mean(p["B_fixed"]["kl"] for p in estimable) if estimable else None,
            "local_classification_counts": dict(Counter(p["classification"] for p in points)),
            "within_10pct_observed": sum(p.get("within_10pct_observed", False) for p in points),
        }
    return answer


def frontier_by_prefix(table, prefixes, version):
    groups = defaultdict(list)
    for row in table:
        if row[f"{version}_correct"]:
            groups[key(row, PREFIX) + (row["batch_id"],)].append(row["generated_tokens"])
    answer = []
    for identity in sorted(prefixes):
        a, b = groups[identity + ("A",)], groups[identity + ("B",)]
        answer.append(dict(zip(PREFIX, identity)) | {
            "A_success_costs": a, "B_success_costs": b, "A": moments(a), "B": moments(b),
            "points": [diagnose(a, b, d) for d in BUDGETS],
        })
    return answer


def paired_deltas(v0, v1):
    result = {}
    for i, delta in enumerate(BUDGETS):
        summary = {}
        for label in ("fit_A", "fit_B", "B_fixed"):
            matched = []
            counts = Counter()
            for old, new in zip(v0, v1, strict=True):
                first, second = old["points"][i][label], new["points"][i][label]
                counts[f"V0_estimable:{first is not None}/V1_estimable:{second is not None}"] += 1
                if first is not None and second is not None:
                    matched.append(dict(zip(PREFIX, key(old, PREFIX))) | {
                        "V0_gain_tokens": first["gain"], "V1_gain_tokens": second["gain"],
                        "delta_gain_tokens": second["gain"] - first["gain"],
                        "delta_relative_gain": second["relative_gain"] - first["relative_gain"],
                    })
            summary[label] = {
                "support_counts": dict(counts), "common_estimable": len(matched), "pairs": matched,
                "mean_delta_gain_tokens": mean(p["delta_gain_tokens"] for p in matched) if matched else None,
                "mean_delta_relative_gain": mean(p["delta_relative_gain"] for p in matched) if matched else None,
            }
        result[str(delta)] = summary
    return result


def compare_prior(ours, prior):
    original = {key(p, PREFIX): p for q in prior["by_question"] for p in q["prefixes"]}
    if set(original) != {key(p, PREFIX) for p in ours}:
        raise ValueError("Archived frontier has a different prefix inventory.")
    residual, comparisons, structural = Counter(), Counter(), 0
    for recalculated in ours:
        expected = original[key(recalculated, PREFIX)]
        for batch in ("A", "B"):
            if recalculated[batch]["n"] != expected[batch]["correct_count"]:
                raise ValueError("Recalculated support disagrees with archived V0 successes.")
        for new, saved in zip(recalculated["points"], expected["frontier"], strict=True):
            if new["target"] != saved["target_conditional_kl_nats"]:
                raise ValueError("Archived budget order differs.")
            for label, old_label, u_name, kl_name in (
                ("fit_A", "fit_A", "frozen_u", "conditional_kl"),
                ("fit_B", "independent_frontier_B", "finite_tilt_u_B", "conditional_kl"),
                ("B_fixed", "fixed_tilt_B", "frozen_u_A", "actual_conditional_kl_B"),
            ):
                current, old = new[label], saved[old_label]
                if (current is None) != (old is None):
                    raise ValueError("Archived estimability disagrees with raw-data replay.")
                structural += 1
                if old is None:
                    continue
                fields = {"conditional_kl": (current["kl"], old[kl_name]),
                          "frozen_u": (current.get("finite_proxy_u", current["u"]), old[u_name])}
                fields.update({name: (current[name], old[name]) for name in ("gain", "relative_gain", "ess", "saturation_kl")
                               if name in old})
                for name, (first, second) in fields.items():
                    if first is None or second is None:
                        if first != second:
                            raise ValueError("Undefined frontier result differs from archive.")
                        continue
                    comparisons[name] += 1
                    residual[name] = max(residual[name], abs(first - second))
    failures = {name: value for name, value in residual.items() if value > TOLERANCES[name]}
    if failures:
        raise ValueError(f"Archived frontier exceeded replay tolerances: {failures}")
    return {"status": "PASS", "structural_cells_checked": structural,
            "numeric_comparisons": dict(comparisons), "max_absolute_residual": dict(residual),
            "absolute_tolerances": TOLERANCES}


def truncation(table, version):
    slices = defaultdict(list)
    for row in table:
        dataset, qid, pid = key(row, PREFIX)
        for group in ("all", "dataset/" + dataset, "question/" + qid, "prefix_type/" + pid,
                      "root" if pid == "P0" else "non_root", "prefix/" + qid + "/" + pid):
            slices[group].append(row)
    result = {}
    for label, group in sorted(slices.items()):
        limited = [r for r in group if r["finish_reason"] == "length"]
        eos = [r for r in group if r["finish_reason"] == "eos"]
        result[label] = {"observed": group_stats(group, version), "EOS_only": group_stats(eos, version),
                         "length_only": group_stats(limited, version), "length_count": len(limited),
                         "length_fraction": len(limited) / len(group)}
    return result


def validate_inventory(records, questions, prefixes, identity, config):
    lookup = {key(p, PREFIX): p for p in prefixes}
    expected = {key(q, PREFIX[:2]) + (p,) for q in questions for p in ("P0", "P1", "P2")}
    if expected != set(lookup) or len(lookup) != len(prefixes):
        raise ValueError("Invalid planned prefix inventory.")
    batch_size = config["generation"]["rollouts_per_batch"]
    cap = config["generation"]["max_new_tokens"]
    inventory = {p + (b, i) for p in expected for b, i in product(("A", "B"), range(batch_size))
                 if lookup[p]["prefix_token_ids"] is not None}
    if len(inventory) != len(records) or inventory != {key(r) for r in records}:
        raise ValueError("Invalid PRE01 rollout inventory.")
    for row in records:
        dataset, qid, pid, batch, i = key(row)
        prefix = lookup[dataset, qid, pid]
        context = row["assistant_context"]
        tokens = row["generated_token_ids"]
        finish = "eos" if tokens and tokens[-1] in config["model"]["eos_token_ids"] else "length"
        if (row["run_id"] != identity["run_id"] or row["experiment_id"] != config["experiment_id"]
                or row["dataset_revision"] != identity["dataset_revisions"][dataset]
                or row["model_revision"] != identity["model_revision"]
                or row["seed"] != seed_for(config["base_seed"], "rollout", qid, pid, batch, i)
                or row["prefix_token_ids"] != prefix["prefix_token_ids"]
                or row["ground_truth"] != prefix["ground_truth"]
                or len(tokens) != row["generated_tokens"] or not 0 < len(tokens) <= cap
                or row["finish_reason"] != finish or (finish == "length" and len(tokens) != cap)
                or row["response_text"] != context["assistant_suffix_text"]
                or len(tokens) != context["assistant_suffix_tokens"]
                or row["prefix_tokens"] != context["chat_prompt_tokens"] + context["assistant_prefix_tokens"]):
            raise ValueError("Invalid raw record lineage, seed, token count, termination or context.")
    if len({r["seed"] for r in records}) != len(records):
        raise ValueError("Repeated RNG seed.")
    return lookup


def verify_review_sample(raw, config, questions, records, table, reviewer, restricted):
    queue, linkage = draw_calibration_sample(config, questions, records)
    if (queue != list(rows(raw / "calibration/blinded/review_queue.jsonl"))
            or linkage != list(rows(raw / "calibration/restricted/review_linkage.jsonl"))):
        raise ValueError("Deterministic blind draw or context differs from PRE01 archive.")
    annotated = summarize(linkage)
    predictions = {key(row): row["V1_correct"] for row in table}
    review_packet(queue, reviewer)
    write_rows(restricted / "review_linkage.jsonl", linkage)
    write_rows(restricted / "v1_predictions.jsonl", (
        {"review_id": r["review_id"], "V1_correct": predictions[tuple(r["rollout_key"][1:])]} for r in linkage
    ))
    return annotated, {"draw": "PASS", "item_count": len(queue), "sampling_frame": len(records),
                       "nonempty_strata": annotated["strata"], "weighted_population": annotated["weighted_population"],
                       "unique_review_ids": len({r["review_id"] for r in queue}),
                       "min_inclusion_probability": min(r["inclusion_probability"] for r in linkage),
                       "max_sampling_weight": max(r["sampling_weight"] for r in linkage),
                       "packet_files": {name: sha256(reviewer / name) for name in
                                        ("review.html", "annotations_template.csv")},
                       "packet_and_linkage_separated": True, "annotations": "PENDING"}


def replay(raw, dataset_source, output, reviewer, restricted):
    identity, config, baseline = verify_archive(raw, PRE01)
    previous_assets = read_json(PRE01 / "asset_preparation.json")["data"]
    design = verify_question_sources(raw, previous_assets, baseline, dataset_source)
    questions = list(rows(raw / "questions.jsonl"))
    records = sorted(rows(raw / "rollouts.jsonl"), key=key)
    prefixes = validate_inventory(records, questions, list(rows(raw / "prefixes.jsonl")), identity, config)
    table, label_changes, fresh_v0_differences = [], Counter(), Counter()
    for raw_row, rechecked in zip(records, verify_rollouts(records), strict=True):
        v0 = raw_row["verification_status"], raw_row["correct"]
        current = rechecked["verification_status"], rechecked["correct"]
        if v0 != current or raw_row["extracted_answer"] != rechecked["extracted_answer"]:
            fresh_v0_differences[v0[0] + " -> " + current[0]] += 1
        v1 = verify_candidate(raw_row["dataset"], raw_row["assistant_context"]["assistant_full_text"],
                              raw_row["ground_truth"])
        label_changes[v0[0] + " -> " + v1.verification_status] += 1
        identifier = hashlib.sha256(("CAL01-audit-v1/" + repr(key(raw_row))).encode()).hexdigest()[:24]
        table.append(dict(zip(COLUMNS, key(raw_row))) | {
            "anonymous_rollout_id": identifier, "generated_tokens": raw_row["generated_tokens"],
            "finish_reason": raw_row["finish_reason"], "V0_status": v0[0], "V0_correct": v0[1],
            "V1_status": v1.verification_status, "V1_correct": v1.correct,
        })
    if len({r["anonymous_rollout_id"] for r in table}) != len(table):
        raise ValueError("Audit ID collision.")
    cutoff = .8 * group_stats(table, "V0")["success"]["mean"]
    versions = {version: frontier_by_prefix(table, prefixes, version) for version in ("V0", "V1")}
    residuals = compare_prior(versions["V0"], read_json(PRE01 / "frontier_summary.json"))
    status, calibration = verify_review_sample(raw, config, questions, records, table, reviewer, restricted)
    values = {v: group_stats(table, v, cutoff) for v in versions}
    performance = read_json(raw / "performance.json")
    old = read_json(raw / "analysis.json")
    v0 = values["V0"]
    length = sum(r["finish_reason"] == "length" for r in table)
    archived_coverage = read_json(PRE01 / "coverage_summary.json")
    estimated = aggregate(versions["V0"])
    if (old["generated_rollouts"] != v0["n"] or old["correct_rollouts"] != v0["success"]["n"]
            or old["verification_status_counts"] != v0["status_counts"]
            or not math.isclose(v0["success"]["mean"], old["costs"]["correct"]["mean_generated_tokens"])
            or not math.isclose(v0["failure"]["mean"], old["costs"]["incorrect"]["mean_generated_tokens"])
            or performance["stages"]["rollout"]["generated_tokens"] != sum(r["generated_tokens"] for r in table)
            or performance["stages"]["rollout"]["prefill_tokens"] != sum(r["prefix_tokens"] for r in records)):
        raise ValueError("Recomputed PRE01 costs, counts or prefill do not match archived aggregates.")
    for budget, summary in estimated.items():
        for name in ("fixed_tilt", "independent_frontier"):
            if (summary["planned"] - summary["dual_batch_estimable"]
                    != archived_coverage["by_conditional_kl"][budget][name]["unestimable_of_all_planned"]["count"]):
                raise ValueError("Recomputed PRE01 estimability does not match archived coverage.")
    with _new_file(output / "pre01_rollouts_audit.csv") as file:
        writer = csv.DictWriter(file, fieldnames=("anonymous_rollout_id", *COLUMNS, "generated_tokens",
                                "finish_reason", "V0_status", "V0_correct", "V1_status", "V1_correct"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_json(output / "raw_data_index.json", identity)
    write_json(output / "annotation_status.json", status | {"E001_primary_verifier_approval": "BLOCKED",
                                                           "released_human_judgments": 0})
    write_json(output / "calibration_summary.json", calibration)
    write_json(output / "verification_comparison.json", {
        "candidate_version": VERSION, "human_comparison": "PENDING", "n": len(table),
        "unchanged_historical_v0": True, "fresh_V0_disagreements": dict(fresh_v0_differences),
        "counts_by_transition": dict(label_changes), "V0": values["V0"], "V1": values["V1"],
        "shared_low_cost_cutoff_tokens": cutoff,
        "paired_frontier_differences": paired_deltas(versions["V0"], versions["V1"]),
        "fit_A_and_fit_B": "Analysis B within-batch same budget; B_fixed is Analysis A with re-fitted A.",
    })
    write_json(output / "truncation_summary.json", {
        "observed_cap": config["generation"]["max_new_tokens"], "other_caps": "NOT_RUN",
        "V0": truncation(table, "V0"), "V1": truncation(table, "V1"),
        "EOS_only_interpretation": "Selection on observed ending; no causal identification at other caps.",
    })
    write_json(output / "kl_drift_diagnostics.json", {
        "overall": estimated, "per_prefix": versions["V0"], "V1_per_prefix": versions["V1"],
        "focus_case": next(row for row in versions["V0"] if key(row, PREFIX) == CASE),
    })
    write_json(output / "sampling_design.json", design | {
        "E001": "NOT_RUN", "preferred_G": 128, "nested_G": [16, 32, 64, 128],
        "nested_independent_replicates": False, "G128_is_empirical": True,
        "PRE01_G": config["generation"]["rollouts_per_batch"], "planned_prefixes": 3 * design["E001_question_count"],
    })
    write_json(output / "resource_estimates.json", resource_scenarios(baseline, performance,
               identity["logical_bytes"], length, len(table)))
    write_json(output / "numerical_results.json", residuals | {
        "planned_prefixes": len(prefixes), "present_prefixes": sum(p["prefix_token_ids"] is not None for p in prefixes.values()),
        "length_finishes": length, "historical_V0": v0, "BUDGETS": estimated,
        "independent_solver": "centered exponential tilt with SciPy brentq and exact saturation limit",
    })


def main():
    from pathlib import Path
    import os
    import platform

    parser = ArgumentParser(description=__doc__)
    for name in ("raw", "dataset-source", "output", "reviewer", "restricted"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if platform.system() == "Windows" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Replay requires a POSIX verifier and explicitly hidden GPUs.")
    paths = {name: value.resolve() for name, value in vars(args).items()}
    exclusive = (paths["output"], paths["reviewer"], paths["restricted"])
    if (any(path.is_relative_to(ROOT) or path.is_relative_to(paths["raw"]) for path in exclusive)
            or any(left.is_relative_to(right) for left in exclusive for right in exclusive if left != right)
            or len(set(exclusive)) != 3 or any(path.exists() for path in exclusive)):
        parser.error("Use new, mutually isolated output/reviewer/restricted paths outside the repo and raw run.")
    for path in exclusive:
        path.mkdir(parents=True, mode=0o700)
    replay(**paths)
    print("CAL01 CPU replay PASS. Human calibration PENDING. E001 NOT_RUN.")


if __name__ == "__main__":
    main()
