"""Verify an R1 archive offline and emit text-free, independently replayable evidence."""

from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from experiments.CAL01.design import request_budget
from experiments.CAL01.provenance import read_json
from experiments.E001.verify_dual import verify_with_context
from experiments.LEN01.analyze import AUDIT_FIELDS, analyze, observed_pairs, public_rows
from experiments.LEN01.prepare import BASELINE, PAIR_FIELDS, ROOT
from experiments.LEN01.resources import success_count_scenario
from experiments.LEN01.run import check_pair, completion_index
from experiments.LEN01_R1.design import CAPS, CONFIG, HISTORY, decoding_config, native_end
from vpr.io import _new_file, read_config, rows, seed_for, sha256, write_json
from vpr.statistics import clustered_summary


def verify_parents(raw, old, pre, model, manifest, plan):
    prefix_records = list(rows(pre / "prefixes.jsonl"))
    prefix_map = {tuple(p[k] for k in PAIR_FIELDS): p for p in prefix_records}
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    caps = list(CAPS)
    baseline = read_config(BASELINE)
    eos = baseline["model"]["eos_token_ids"]
    old_index = read_json(HISTORY)["files"]
    real = []
    absent = {}
    for parent in plan:
        seed = parent["pair_seed"]
        ledger_path = raw / "request_ledger" / str(seed)
        fresh = parent["parent_source"] == "new_T1024"
        checkpoint = raw / "pairs" / (parent["pair_id"] + ".json")
        if not checkpoint.exists():
            if Path(str(ledger_path)+".result.json").exists():
                reason = "GENERATED_NO_VERIFIED_SECTIONS"
            elif Path(str(ledger_path)+".request.json").exists():
                reason = "RESERVED_OUTCOME_UNKNOWN"
            else:
                reason = "NOT_STARTED"
            absent.update({(parent["pair_id"], cap): reason for cap in caps})
            continue
        record = read_json(checkpoint)
        t512, t1024 = record["rollouts"]
        if (record["pair"] != parent or [t512["cap"], t1024["cap"]] != caps
                or check_pair(t512, t1024) != record["pairing"] or not record["pairing"]["coupled"]):
            raise ValueError("R1 section checkpoint differs from the shared-parent plan.")
        prefix = prefix_map[tuple(parent[k] for k in PAIR_FIELDS)]
        for section in record["rollouts"]:
            if (any(section[k] != value for k, value in parent.items())
                    or section["prefix_token_ids"] != prefix["prefix_token_ids"]
                    or section["dataset_revision"] != prefix["dataset_revision"]
                    or section["ground_truth"] != prefix["ground_truth"]
                    or section["model_revision"] != manifest["PRE01"]["model_revision"]
                    or native_end(section["generated_token_ids"], eos, section["cap"]) != section["finish_reason"]):
                raise ValueError("R1 token, parent or source identity mismatch.")
        if fresh:
            request = read_json(Path(str(ledger_path)+".request.json"))
            outcome = read_json(Path(str(ledger_path)+".result.json"))
            if request["identity"] != {"phase": "rollout", "seed": seed, "prefix": prefix["prefix_token_ids"],
                                        "decoding": decoding_config(baseline, CAPS[1])}:
                raise ValueError("R1 ledger reservation differs from parent identity.")
            expected = outcome["result"]
        else:
            name = record["historical_source_path"]
            if sha256(old / name) != old_index[name]["sha256"]:
                raise ValueError("An archived reused parent no longer matches LEN01's raw index.")
            historical = read_json(old / name)
            [expected] = [r for r in historical["rollouts"] if r["cap"] == 1024]
            if Path(str(ledger_path)+".request.json").exists():
                raise ValueError("A reused parent was unexpectedly resampled.")
        for field in ("generated_token_ids", "response_text", "finish_reason", "elapsed_seconds"):
            if t1024[field] != expected[field]:
                raise ValueError("R1 T1024 section differs from its audited parent source.")
        for saved, audited in zip(record["rollouts"],
                                  verify_with_context(record["rollouts"], prefix_records, tokenizer), strict=True):
            if any(saved[k] != audited[k] for k in ("assistant_context", "extracted_answer", "verification_status",
                                                    "correct", "verifiers")):
                raise ValueError("CPU replay disagrees with the saved section context or verifier outputs.")
        real.append(record)
    return real, absent


def make_table(plan, verified, missing, status):
    parents = {p["pair_id"]: p for p in plan}
    fields = ("parent_id", "parent_source")
    return [row | {key: parents[row["pair_id"]][key] for key in fields}
            for row in public_rows(plan, verified, list(CAPS), status, missing)]


def clustered_evidence(table, *, repetitions=5000, seed=2026120713):
    groups = {"all": observed_pairs(table)}
    for field in ("dataset", "prefix_id"):
        ordered = sorted(groups["all"], key=lambda pair: pair[0][field])
        for value, pairs in groupby(ordered, key=lambda pair: pair[0][field]):
            groups[field + "/" + value] = list(pairs)
    output = {"replicates": repetitions, "seed": seed, "unit": "question, stratified by dataset",
              "same_parent_coupled": True, "groups": {}}
    for name, pairs in groups.items():
        same = [(lo, hi) for lo, hi in pairs if lo["coupled"] and hi["coupled"]]
        # Restart the named RNG for each metric so the same question draws are shared.
        def summary(metric):
            import numpy as np
            return clustered_summary([(lo["dataset"], lo["question_id"], metric(lo, hi)) for lo, hi in same],
                                     repetitions, .95, np.random.default_rng(seed_for(seed, name)))

        group = {"n_pairs": len(same),
                 "extra_tokens_T1024": summary(lambda lo, hi: hi["generated_tokens"] - lo["generated_tokens"]),
                 "length_fraction_delta": summary(lambda lo, hi: (hi["finish_reason"] == "length") - (lo["finish_reason"] == "length"))}
        for label in ("V0", "V1"):
            flag = f"{label}_correct"
            recovered = sum(lo["finish_reason"] == "length" and not lo[flag] and hi[flag] for lo, hi in same)
            lost = sum(lo[flag] and not hi[flag] for lo, hi in same)
            group[label] = {"delta_automatic_p": summary(lambda lo, hi: hi[flag] - lo[flag]),
                            "delta_missing_fraction": summary(lambda lo, hi: (hi[f"{label}_status"] == "answer_missing")
                                                              - (lo[f"{label}_status"] == "answer_missing")),
                            "correct_recovered_after_T512_cutoff": recovered,
                            "correct_to_not_correct": lost,
                            "correct_to_explicit_incorrect": sum(lo[flag] and hi[f"{label}_status"] == "incorrect"
                                                                for lo, hi in same)}
        output["groups"][name] = group
    return output


def resource_estimates(table, perf, archive_bytes):
    base = read_config(BASELINE)
    references = read_json(ROOT / "validation/RQ01_PRE01/performance.json")["stages"]["reference"]
    n = sum(d["count"] for d in base["datasets"].values())
    prefix = base["prefixes"]
    actual = perf["new_GPU_requests"]
    ref_count = n * prefix["reference_count"]
    refs_sec = references["seconds"] * ref_count / references["requests"]
    rate = actual["tokens_per_second"]
    plans = []
    for cap in CAPS:
        observed = [r for r in table if r["cap"] == cap and r["record_status"] == "OBSERVED"]
        count = len(observed)
        for g in (32, 64, 128):
            limit = request_budget(g, cap, n, n*3, prefix["reference_count"], prefix["reference_max_new_tokens"])
            calls = limit["rollout_requests"]
            new_tokens = round(calls * mean(r["generated_tokens"] for r in observed)) if count else None
            plans.append({"G": g, "cap": cap, "planned_questions": n, "planned_prefixes": n*3, **limit,
                          "calibration_observed_paths": count, "generated_tokens_mix_with_reference":
                              new_tokens + limit["reference_new_token_cap"] if new_tokens is not None else None,
                          "projected_prefill_tokens": round(calls * mean(r["prefill_tokens"] for r in observed)) +
                              round(references["prefill_tokens"] * ref_count / references["requests"]) if count else None,
                          "gpu_hours_serial_mix": (new_tokens / rate + refs_sec)/3600 if rate and new_tokens is not None else None,
                          "gpu_hours_token_cap": (limit["rollout_new_token_cap"] / rate + refs_sec)/3600 if rate else None,
                          "source_style_storage_bytes": round(archive_bytes / count * calls) if count else None,
                          "success_count_coverage": success_count_scenario(observed, g, base["analysis"]["min_success_per_batch"])})
    return {"E001": "NOT_RUN", "rows": plans,
            "timing_model": "New R1 1024 requests provide the observed token rate for both estimates. "
            "T512 duration is extrapolated from retained tokens; no separate T512 generation was timed.",
            "storage_model": "R1 raw bytes per parent (two sections and single request ledger), linearly scaled."}


def export(raw, old, pre, model, authorization, output):
    manifest = read_json(raw / "run_manifest.json")
    plan = read_json(raw / "plan.json")["parents"]
    completions = raw / "completion.json"
    actual_index = completion_index(raw)
    status = "EXECUTED_PENDING_REVIEW" if completions.exists() else "EXECUTED_INCOMPLETE"
    if completions.exists() and actual_index != read_json(completions)["files"]:
        raise ValueError("R1 raw hashes differ from the completed inventory.")
    if manifest["config_sha256"] != sha256(CONFIG):
        raise ValueError("The archive exporter uses a different R1 configuration.")
    verified, missing = verify_parents(raw, old, pre, model, manifest, plan)
    table = make_table(plan, verified, missing, status)
    output.mkdir(mode=0o700)
    with _new_file(output / "paired_rollouts_audit.csv") as file:
        writer = csv.DictWriter(file, ("parent_id", "parent_source", *AUDIT_FIELDS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    values = analyze(table, read_config(CONFIG)["conditional_kl_nats"], status)
    for name, value in values.items():
        # The reuse and section labels remain separate from the original LEN01 raw data.
        write_json(output / (name + ".json"), value | {"experiment_id": "VPR-LEN01-R1"})
    write_json(output / "question_clustered.json", clustered_evidence(table))
    perf = read_json(raw / "performance.json")
    invocations = [read_json(path) for path in sorted((raw / "invocations").glob("*.json"))]
    measured = {"invocations": [{k: v for k, v in entry.items() if k not in {"device", "allocation_sha256"}} |
                                 {"device_name": entry["device"]["model"],
                                  "preload_memory_used_mib": entry["device"]["preload_used_mib"]}
                                 for entry in invocations], **perf}
    write_json(output / "performance.json", measured)
    real_new = sum(row["cap"] == 1024 and row["record_status"] == "OBSERVED" and row["parent_source"] == "new_T1024"
                   for row in table)
    if perf["new_GPU_requests"]["completed"] != real_new or len(verified) != len(plan):
        raise ValueError("Complete R1 sections do not reconcile to the new GPU ledger.")
    write_json(output / "resource_estimates.json", resource_estimates(table, perf, sum(x["bytes"] for x in actual_index.values())))
    write_json(output / "raw_data_index.json", {"R1": status, "actual_run_commit": manifest["commit"],
               "config_sha256": manifest["config_sha256"], "run_id": manifest["run_id"], "source": "$VPR_ROOT/results/LEN01_R1",
               "completion_sha256": sha256(completions) if completions.exists() else None,
               "files": actual_index, "historical_Len01_raw_index_sha256": manifest["historical_index_sha256"]})
    auth = read_json(authorization)
    write_json(output / "environment.json", {k: v for k, v in manifest.items() if k != "gpu_uuid"} | {
        "observed_parent_sources": dict(Counter(x["pair"]["parent_source"] for x in verified)),
        "CPU_verifier_and_token_replay_paths": 2 * len(verified), "CPU_CUDA_VISIBLE_DEVICES": "",
        "authorization_window": {k: auth[k] for k in ("task", "mode", "valid_from", "valid_until", "preflight")},
    })
    write_json(output / "sampling_audit.json", read_json(raw / "sampling_audit.json"))
    print(f"R1 replay verified {len(verified)} parents, {2*len(verified)} contexts and both verifier labels.",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("raw", "old", "pre", "model", "authorization", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or output.exists()
            or any(output.is_relative_to(getattr(args, key).resolve()) for key in ("raw", "old", "pre", "model"))):
        parser.error("Use CPU-only mode and a new folder outside all raw data and model directories.")
    export(args.raw, args.old, args.pre, args.model, args.authorization, output)
